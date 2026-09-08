import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass


@dataclass
class HyWavFourFormerConfig:
    in_channels: int = 200
    img_size: int = 15
    num_classes: int = 16
    patch_size: int = 5
    wavelet_levels: int = 1
    embed_dim: int = 64          # 建议 64 或 128
    depth: int = 1
    num_heads: int = 4
    dropout: float = 0.1
    lambda_wavelet: float = 0.01
    lambda_sparse: float = 0.01
    # 主模块开关
    use_wavelet: bool = True
    use_spatial_conv: bool = True       # 空间卷积分支
    use_fourier_branch: bool = True     # 真正的傅里叶分支
    use_ddrm: bool = True
    use_sssa: bool = True
    use_transformer: bool = True
    use_spaa: bool = True
    fusion_mode: str = 'late'  # 'early', 'middle', 'late'


class LearnableWaveletTransform(nn.Module):
    """
    Learnable 1-D spectral wavelet filter bank.

    The input tensor is interpreted as [B, C, H, W], where C is the
    spectral dimension. For every spatial pixel, a pair of learnable
    low/high-pass filters is applied along C with stride 2. Spatial
    coordinates are therefore preserved; only the spectral axis is
    downsampled.
    """
    def __init__(self, in_channels, wavelet_levels=1):
        super().__init__()
        self.low_pass = nn.ModuleList()
        self.high_pass = nn.ModuleList()
        self.coefficient_channels = []

        cur = in_channels
        for _ in range(wavelet_levels):
            if cur < 2:
                break

            # One learnable filter is applied independently to each spatial
            # location along the spectral axis. Haar initialization gives a
            # meaningful wavelet-like starting point while remaining learnable.
            low = nn.Conv1d(1, 1, kernel_size=2, stride=2, bias=False)
            high = nn.Conv1d(1, 1, kernel_size=2, stride=2, bias=False)
            haar_scale = 2.0 ** -0.5
            with torch.no_grad():
                low.weight.copy_(torch.tensor([[[haar_scale, haar_scale]]]))
                high.weight.copy_(torch.tensor([[[-haar_scale, haar_scale]]]))

            self.low_pass.append(low)
            self.high_pass.append(high)

            out = cur // 2
            self.coefficient_channels.append(out)
            cur = out

        # Final approximation (low-frequency) channel count.
        self.coefficient_channels.append(cur)

    def forward(self, x):
        if x.ndim == 5:
            x = x.squeeze(1)
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")

        B, C, H, W = x.shape
        # Move the spectral axis to the last dimension and process each
        # spatial pixel independently as a 1-D spectral signal.
        cur = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        coeffs = []

        for lvl, (low_filter, high_filter) in enumerate(zip(self.low_pass, self.high_pass)):
            cur_len = cur.shape[-1]
            if cur_len < 2:
                break

            # Conv1d with stride=2 acts ONLY along the spectral dimension.
            low = low_filter(cur)
            high = high_filter(cur)

            out_len = low.shape[-1]
            low = low.reshape(B, H, W, out_len).permute(0, 3, 1, 2).contiguous()
            high = high.reshape(B, H, W, out_len).permute(0, 3, 1, 2).contiguous()

            coeffs.append(high)

            # Continue decomposition only on the low-frequency branch.
            cur = low.permute(0, 2, 3, 1).reshape(B * H * W, 1, out_len)

        # Final low-frequency approximation.
        final_len = cur.shape[-1]
        cur = cur.reshape(B, H, W, final_len).permute(0, 3, 1, 2).contiguous()
        coeffs.append(cur)
        return coeffs

    def orthogonal_constraint_loss(self):
        """
        Encourage normalized and mutually orthogonal low/high spectral filters.
        """
        loss = torch.zeros((), device=next(self.parameters()).device)
        cnt = 0
        for lp, hp in zip(self.low_pass, self.high_pass):
            wl = lp.weight.reshape(-1)
            wh = hp.weight.reshape(-1)
            norm_l = (wl @ wl - 1.0).pow(2)
            norm_h = (wh @ wh - 1.0).pow(2)
            cross = (wl @ wh).pow(2)
            loss = loss + norm_l + norm_h + cross
            cnt += 1
        return loss / max(cnt, 1)


class ConvMixer(nn.Module):
    """普通空间卷积混合器，提取局部空间-光谱特征（不是傅里叶变换）"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.conv(x)


class SpectralPhaseAwareAttention(nn.Module):
    """
    Spectral Phase-Aware Attention (SPAA).

    FFT is explicitly applied along the spectral-band axis C. Spatial pixels
    are first averaged within each input patch, producing one spectral
    sequence per sample. Magnitude and phase are then used to modulate a
    multi-head self-attention block operating on spectral tokens.

    Output: a compact spectral descriptor of shape [B, dim].
    """
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.value_embed = nn.Linear(1, dim)
        self.norm = nn.LayerNorm(dim)

        self.amp_proj = nn.Linear(dim, dim)
        self.phase_proj = nn.Linear(dim, dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.ndim == 5:
            x = x.squeeze(1)
        if x.ndim != 4:
            raise ValueError(f"SPAA expects [B,C,H,W], got {tuple(x.shape)}")

        B, C, H, W = x.shape

        # [B,C,H,W] -> one spectral sequence [B,C] per patch.
        spectral_signal = x.mean(dim=(2, 3))
        spectral_tokens = self.value_embed(spectral_signal.unsqueeze(-1))  # [B,C,D]
        spectral_tokens = self.norm(spectral_tokens)

        # TRUE spectral FFT: transform along spectral-band dimension C.
        x_fft = torch.fft.fft(spectral_tokens, dim=1)
        amp = x_fft.abs()
        phase = x_fft.angle()

        amp_feat = self.amp_proj(amp)
        phase_feat = self.phase_proj(phase)
        gate = self.gate(torch.cat([amp_feat, phase_feat], dim=-1))
        modulated = spectral_tokens * gate

        attn_out, _ = self.attn(modulated, modulated, modulated, need_weights=False)
        out = spectral_tokens + self.dropout(self.out_proj(attn_out))

        # Pool over spectral bands to obtain a spectral descriptor for the
        # current HSI patch.
        return out.mean(dim=1)


# class DualDomainMixer(nn.Module):
#     """简单的双域门控融合（无重构分支）"""
#     def __init__(self, channels):
#         super().__init__()
#         self.gate = nn.Parameter(torch.tensor(0.5))
#         self.fuse = nn.Sequential(
#             nn.Conv2d(channels, channels, 3, padding=1),
#             nn.BatchNorm2d(channels),
#             nn.ReLU(),
#             nn.Conv2d(channels, channels, 3, padding=1),
#             nn.BatchNorm2d(channels)
#         )
#
#     def forward(self, w, f):
#         g = torch.sigmoid(self.gate)
#         fused = g * w + (1 - g) * f
#         return self.fuse(fused)
class DualDomainReversibleMixer(nn.Module):
    """
    Truly reversible dual-domain additive coupling.

    The channel gate is a learnable, input-independent channel scaling. This
    is intentional: an input-dependent gate would discard the gate value and
    break exact invertibility. The additive coupling itself is invertible, and
    the inverse() method reconstructs the original W and F (up to floating-
    point error).
    """
    def __init__(self, channels, eps=1e-4):
        super().__init__()
        self.eps = eps

        # Learnable channel-wise gate, initialized at 0.5.
        self.gate_logits = nn.Parameter(torch.zeros(channels))

        # Additive coupling transforms.
        self.g = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.h = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def _gate(self, W):
        g = torch.sigmoid(self.gate_logits).to(dtype=W.dtype, device=W.device)
        g = self.eps + (1.0 - 2.0 * self.eps) * g
        return g.view(1, -1, 1, 1)

    def forward(self, W, F):
        if W.shape != F.shape:
            raise ValueError(
                "DDRM requires identical tensor shapes for exact reversibility; "
                f"got W={tuple(W.shape)}, F={tuple(F.shape)}"
            )

        gate = self._gate(W)
        W_gated = W * gate
        F_gated = F * (1.0 - gate)

        U = W_gated + self.g(F_gated)
        Z = F_gated + self.h(U)

        # IMPORTANT: return the full reversible pair. Do not collapse U and Z
        # into U+Z inside the reversible module.
        return U, Z

    def inverse(self, U, Z):
        gate = self._gate(U)

        F_gated = Z - self.h(U)
        W_gated = U - self.g(F_gated)

        W = W_gated / gate
        F = F_gated / (1.0 - gate)
        return W, F


class SelectiveStateSpaceLayer(nn.Module):
    """
    Lightweight input-selective diagonal state-space layer.

    This is a Mamba-inspired SSM implementation rather than a GRU: the decay,
    input projection, and output projection are conditioned on the current
    input, while the hidden state is updated recurrently in linear time.
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.delta_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_model)
        self.C_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Positive decay rates are parameterized through exp(log_decay).
        self.log_decay = nn.Parameter(torch.zeros(d_model))
        self.D = nn.Parameter(torch.ones(d_model))

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, L, D]
        u = self.norm(x)
        value, gate = self.in_proj(u).chunk(2, dim=-1)
        gate = torch.sigmoid(gate)

        decay = torch.exp(self.log_decay).view(1, -1)
        state = torch.zeros_like(value[:, 0])
        outputs = []

        for t in range(value.shape[1]):
            xt = value[:, t]
            delta = F.softplus(self.delta_proj(xt))
            A_bar = torch.exp(-delta * decay)
            B_t = self.B_proj(xt)
            C_t = self.C_proj(xt)

            state = A_bar * state + delta * B_t * xt
            yt = C_t * state + self.D * xt
            outputs.append(yt * gate[:, t])

        y = torch.stack(outputs, dim=1)
        return x + self.dropout(self.out_proj(y))


class StateSpaceSpectralAggregator(nn.Module):
    """
    Spectral State-Space Aggregator (SSSA).

    Spatial dimensions are pooled first, leaving a sequence whose length is
    exactly the number of spectral bands C. The selective SSM then models
    long-range spectral dependencies in O(C) recurrent steps.
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.value_embed = nn.Linear(1, d_model)
        self.ssm = SelectiveStateSpaceLayer(d_model, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        if x.ndim == 5:
            x = x.squeeze(1)
        if x.ndim != 4:
            raise ValueError(f"SSSA expects [B,C,H,W], got {tuple(x.shape)}")

        # [B,C,H,W] -> [B,C] spectral sequence.
        spectral_signal = x.mean(dim=(2, 3))
        seq = self.value_embed(spectral_signal.unsqueeze(-1))  # [B,C,D]
        seq = self.ssm(seq)
        return self.norm(seq.mean(dim=1))  # [B,D]


class FourierBranch(nn.Module):
    """真正的频域分支：2D FFT -> 频域卷积 -> 2D IFFT"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 实部和虚部拼接后做 1x1 卷积，相当于频域滤波
        self.freq_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * 2, out_channels * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * 2)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B, C, H, W]
        x_fft = torch.fft.fft2(x)                      # 复数
        x_fft = torch.cat([x_fft.real, x_fft.imag], dim=1)  # [B, 2C, H, W]
        x_fft = self.freq_conv(x_fft)
        real, imag = torch.chunk(x_fft, 2, dim=1)
        x_complex = torch.complex(real, imag)
        x_ifft = torch.fft.ifft2(x_complex).real       # 只取实部
        return self.act(x_ifft)


class HyWavFourFormer(nn.Module):
    def __init__(self, config: HyWavFourFormerConfig):
        super().__init__()
        self.config = config

        # 小波模块
        self.wavelet_transform = LearnableWaveletTransform(config.in_channels, config.wavelet_levels)
        self.wavelet_projections = nn.ModuleList([
            nn.Conv2d(ch, config.embed_dim, 1) for ch in self.wavelet_transform.coefficient_channels
        ])
        self.input_proj = nn.Conv2d(config.in_channels, config.embed_dim, 1)

        # 空间卷积分支
        self.spatial_conv = ConvMixer(config.in_channels, config.embed_dim)

        # 真正的傅里叶分支（可选）
        if config.use_fourier_branch:
            self.fourier_branch = FourierBranch(config.in_channels, config.embed_dim)
        else:
            self.fourier_branch = None

        # 双域可逆混合器
        self.ddm = DualDomainReversibleMixer(config.embed_dim)
        # Non-invertible readout AFTER the reversible pair has been produced.
        # The DDRM itself remains exactly invertible.
        self.ddrm_readout = nn.Sequential(
            nn.Conv2d(config.embed_dim * 2, config.embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(config.embed_dim),
            nn.ReLU(inplace=True)
        )

        # 真正的谱状态空间聚合器
        self.sssa = StateSpaceSpectralAggregator(config.embed_dim, config.dropout)

        # Transformer 支路
        self.patch_embed = nn.Conv2d(config.in_channels, config.embed_dim,
                                     kernel_size=config.patch_size, stride=config.patch_size)
        max_patches = max((config.img_size // config.patch_size) ** 2, 1)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches, config.embed_dim))
        self.token_norm = nn.LayerNorm(config.embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim, nhead=config.num_heads,
            dim_feedforward=config.embed_dim * 4, dropout=config.dropout,
            activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.depth)

        # SPAA：直接作用于原始 spectral dimension
        if config.use_spaa:
            self.spaa = SpectralPhaseAwareAttention(config.embed_dim, config.num_heads, config.dropout)
        else:
            self.spaa = None
        self.spaa_token_norm = nn.LayerNorm(config.embed_dim)

        # ========== 新增：融合相关层 ==========
        # 用于 early / middle 融合的拼接投影层
        if config.fusion_mode in ['early', 'middle']:
            self.fusion_proj = nn.Linear(config.embed_dim * 2, config.embed_dim)
        else:
            self.fusion_proj = None

        # 用于 late 融合的并行门控权重（SPAA 与 Transformer 并行）
        if config.fusion_mode == 'late' and config.use_spaa and config.use_transformer:
            self.fusion_weight = nn.Parameter(torch.tensor(0.0))
        else:
            self.fusion_weight = None

        # 最终特征融合层（用于 late 模式的拼接融合）
        self.final_fusion = nn.Sequential(
            nn.Linear(config.embed_dim * 2, config.embed_dim),
            nn.GELU()
        )
        # ==========================================

        # 分类器
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.embed_dim),
            nn.Linear(config.embed_dim, config.embed_dim // 2),
            nn.BatchNorm1d(config.embed_dim // 2),
            nn.GELU(),
            nn.Linear(config.embed_dim // 2, config.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _pos_enc(self, n):
        if n == self.pos_embed.shape[1]:
            return self.pos_embed
        return F.interpolate(self.pos_embed.transpose(1, 2), size=n,
                             mode='linear', align_corners=False).transpose(1, 2)

    def set_ablation(self, disable_wavelet_module=False, disable_spatial_conv=False,
                     disable_ddm=False, disable_transformer=False, disable_spaa=False,
                     disable_sssa=False):
        """
        消融设置：动态禁用模块
        - disable_wavelet_module : 关闭小波通路
        - disable_spatial_conv   : 关闭空间卷积分支
        - disable_ddm            : 关闭双域混合器
        - disable_transformer    : 关闭 Transformer 支路
        - disable_spaa           : 关闭 SPAA 模块
        - disable_sssa           : 关闭 GRU 聚合器
        """
        if disable_wavelet_module:
            self.config.use_wavelet = False
        if disable_spatial_conv:
            self.config.use_spatial_conv = False
        if disable_ddm:
            self.config.use_ddrm = False
        if disable_transformer:
            self.config.use_transformer = False
        if disable_spaa:
            self.config.use_spaa = False
        if disable_sssa:
            self.config.use_sssa = False

    def forward(self, x, return_feat=False):
        if x.ndim == 5:
            x = x.squeeze(1)
        B, C, H, W = x.shape

        # 1. 小波特征
        if self.config.use_wavelet:
            wavelet_coeffs = self.wavelet_transform(x)
            wavelet_maps = [proj(c) for proj, c in zip(self.wavelet_projections, wavelet_coeffs)]
            if wavelet_maps:
                target_size = wavelet_maps[0].shape[-2:]
                wavelet_maps_resized = [F.adaptive_avg_pool2d(wm, target_size) for wm in wavelet_maps]
                wavelet_map = torch.stack(wavelet_maps_resized, dim=0).mean(dim=0) if len(wavelet_maps_resized) > 1 else \
                wavelet_maps_resized[0]
            else:
                wavelet_map = self.input_proj(x)
        else:
            wavelet_map = self.input_proj(x)

        # 2. 空间卷积特征
        spatial_feat = self.spatial_conv(x) if self.config.use_spatial_conv else wavelet_map
        if self.config.use_spatial_conv and self.config.use_fourier_branch and self.fourier_branch is not None:
            spatial_feat = spatial_feat + self.fourier_branch(x)

        # 3. 先获取 patch 尺寸（用于后续池化和序列长度）
        patches = self.patch_embed(x)
        h_p, w_p = patches.shape[-2:]

        # 4. Truly reversible dual-domain coupling.
        w_pool = F.adaptive_avg_pool2d(wavelet_map, (h_p, w_p))
        s_pool = F.adaptive_avg_pool2d(spatial_feat, (h_p, w_p)) if self.config.use_spatial_conv else w_pool
        if self.config.use_ddrm:
            U, Z = self.ddm(w_pool, s_pool)
            # Readout is intentionally outside DDRM so the coupling pair remains invertible.
            ddm_out = self.ddrm_readout(torch.cat([U, Z], dim=1))
        else:
            ddm_out = (w_pool + s_pool) / 2
        ddm_seq = ddm_out.flatten(2).transpose(1, 2)  # [B, N, embed_dim]

        # 5. Spatial Transformer branch
        tokens = patches.flatten(2).transpose(1, 2) + self._pos_enc(h_p * w_p)

        # 6. Spectral SPAA branch: FFT is performed along the original spectral axis.
        if self.config.use_spaa:
            spectral_context = self.spaa(x)  # [B, embed_dim]
            spectral_tokens = spectral_context.unsqueeze(1).expand(-1, tokens.size(1), -1)
        else:
            spectral_tokens = torch.zeros_like(tokens)

        # 7. Fuse SPAA and Transformer according to the selected mode.
        if self.config.fusion_mode == 'early':
            tokens = self.fusion_proj(torch.cat([tokens, ddm_seq], dim=-1))
            if self.config.use_spaa:
                tokens = tokens + spectral_tokens
            if self.config.use_transformer:
                tokens = self.transformer(tokens)

        elif self.config.fusion_mode == 'middle':
            if self.config.use_spaa:
                tokens = tokens + spectral_tokens
            tokens = self.fusion_proj(torch.cat([tokens, ddm_seq], dim=-1))
            if self.config.use_transformer:
                tokens = self.transformer(tokens)

        elif self.config.fusion_mode == 'late':
            if self.config.use_spaa and self.config.use_transformer:
                spaa_tokens = tokens + spectral_tokens
                spaa_tokens = self.spaa_token_norm(spaa_tokens)
                trans_out = self.transformer(tokens)
                w = torch.sigmoid(self.fusion_weight)
                tokens = w * spaa_tokens + (1 - w) * trans_out
            elif self.config.use_spaa:
                tokens = self.spaa_token_norm(tokens + spectral_tokens)
            elif self.config.use_transformer:
                tokens = self.transformer(tokens)

        # 8. Spectral SSM branch. The sequence length is the number of bands C.
        if self.config.use_sssa:
            sssa_out = self.sssa(x)  # [B, embed_dim]
        else:
            sssa_out = ddm_seq.mean(dim=1)

        # 9. Final feature fusion. Keep the DDM spatial path in the classifier
        # while the SSSA independently summarizes the spectral sequence.
        pooled_ddm = ddm_seq.mean(dim=1)
        pooled_main = pooled_ddm + sssa_out
        pooled_trans = tokens.mean(dim=1)
        if self.config.fusion_mode == 'late':
            pooled = self.final_fusion(torch.cat([pooled_main, pooled_trans], dim=-1))
        else:
            pooled = pooled_main + pooled_trans

        out = self.classifier(pooled)
        if return_feat:
            return out, pooled
        return out

    def compute_regularization_losses(self):
        losses = {}
        if self.config.use_wavelet:
            losses['wavelet_orth'] = self.wavelet_transform.orthogonal_constraint_loss()
            losses['wavelet_sparse'] = torch.zeros((), device=next(self.parameters()).device)
        return losses


class HyWavFourFormerLoss(nn.Module):
    def __init__(self, lambda_wavelet=0.01, lambda_sparse=0.01, weight=None):
        super().__init__()
        self.lw = lambda_wavelet
        self.ls = lambda_sparse
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits, targets, model):
        loss_ce = self.ce(logits, targets)
        reg = model.compute_regularization_losses()
        total = loss_ce
        if 'wavelet_orth' in reg:
            total += self.lw * reg['wavelet_orth']
        if 'wavelet_sparse' in reg:
            total += self.ls * reg['wavelet_sparse']
        return total, {'ce': loss_ce, 'total': total, **reg}


class WrappedHyWavFourFormerLoss(nn.Module):
    def __init__(self, model, lambda_wavelet=0.01, lambda_sparse=0.01, weight=None):
        super().__init__()
        self.loss = HyWavFourFormerLoss(lambda_wavelet, lambda_sparse, weight)
        self.model = model

    def forward(self, logits, targets):
        total, _ = self.loss(logits, targets, self.model)
        return total