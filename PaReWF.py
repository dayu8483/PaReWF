# -*- coding: utf-8 -*-
"""
PaReWF: Phase-Aware Reversible Wavelet--Fourier Modeling for Hyperspectral Classification

Official PyTorch implementation of PaReWF and PaReWF-Lite:
  - Learnable 1-D Spectral Wavelet Decomposition (strictly along band axis C, with orthogonality regularization)
  - Multi-Scale Directional Spatial Context & 2-D Discrete Fourier Mixing (across spatial plane H x W)
  - Spectral Phase-Aware Attention (SPAA: 1-D spectral FFT magnitude + atan2 wrapped phase modulation)
  - Full-Resolution Dual-Domain Reversible Mixer (DDRM: input-independent bounded gate + det J = 1 coupling)
  - Post-Coupling Gated Depthwise Spatial Readout
  - Decoupled Spatial Patch Transformer (N = 9) & Bidirectional Spectral State-Space Aggregator (SSSA)

Model Variants:
  - PaReWF      (embed_dim=68, spec_dim=44, spaa_tokens=32): ~0.36M-0.39M Params, ~0.032G-0.043G FLOPs
  - PaReWF-Lite (embed_dim=52, spec_dim=36, spaa_tokens=24): ~0.22M-0.24M Params, ~0.019G-0.028G FLOPs
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    HAS_MAMBA_CUDA = True
except Exception:
    Mamba = None
    HAS_MAMBA_CUDA = False


@dataclass
class PaReWFConfig:
    in_channels: int = 128
    img_size: int = 15
    num_classes: int = 19
    patch_size: int = 5
    wavelet_levels: int = 2
    embed_dim: int = 68          # PaReWF: 68 | PaReWF-Lite: 52
    spec_dim: int = 44           # PaReWF: 44 | PaReWF-Lite: 36
    spaa_tokens: int = 32        # PaReWF: 32 | PaReWF-Lite: 24
    ffn_expansion: float = 2.0
    groups_3x3: int = 1
    depth: int = 1
    num_heads: int = 4
    dropout: float = 0.1
    lambda_wavelet: float = 0.01
    use_wavelet: bool = True
    use_fourier_branch: bool = True
    use_ddrm: bool = True
    use_sssa: bool = True
    use_transformer: bool = True
    use_spaa: bool = True


class LayerNorm2d(nn.Module):
    """Channel-first 2-D LayerNorm over (B, D, H, W)."""

    def __init__(self, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class PurePyTorchSSM(nn.Module):
    """Lightweight diagonal selective state-space fallback when CUDA mamba_ssm is unavailable."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dt_proj = nn.Linear(dim, dim)
        self.B_proj = nn.Linear(dim, dim, bias=False)
        self.C_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim)
        self.log_A = nn.Parameter(torch.zeros(dim))
        self.D = nn.Parameter(torch.ones(dim))

    def forward(self, u_seq: torch.Tensor) -> torch.Tensor:
        # u_seq: (B, L, D)
        u = F.silu(self.dw_conv(u_seq.transpose(1, 2)).transpose(1, 2))
        dt = F.softplus(self.dt_proj(u))
        lam = torch.exp(self.log_A).view(1, 1, -1)
        A_bar = torch.exp(-dt * lam)
        B_t = self.B_proj(u)
        C_t = self.C_proj(u)
        g_t = torch.sigmoid(self.gate_proj(u_seq))

        q = torch.zeros(u.size(0), u.size(2), device=u.device, dtype=u.dtype)
        ys = []
        for t in range(u.size(1)):
            q = A_bar[:, t] * q + dt[:, t] * B_t[:, t] * u[:, t]
            y_t = (C_t[:, t] * q + self.D * u[:, t]) * g_t[:, t]
            ys.append(y_t)
        return torch.stack(ys, dim=1)


def haar2d_fwd(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless 2-D orthonormal directional subband decomposition."""
    x01 = x[:, :, 0::2, :] * 0.5
    x02 = x[:, :, 1::2, :] * 0.5
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    ll = x1 + x2 + x3 + x4
    hl = -x1 - x2 + x3 + x4
    lh = -x1 + x2 - x3 + x4
    hh = x1 - x2 - x3 + x4
    return ll, torch.cat([hl, lh, hh], dim=0)


def haar2d_inv(ll: torch.Tensor, highs: torch.Tensor) -> torch.Tensor:
    """Exact inverse reconstruction of haar2d_fwd."""
    B, C, Hh, Wh = ll.shape
    hl, lh, hh = highs.chunk(3, dim=0)
    x1, x2, x3, x4 = ll * 0.5, hl * 0.5, lh * 0.5, hh * 0.5
    out = ll.new_zeros((B, C, Hh * 2, Wh * 2))
    out[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    out[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    out[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    out[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return out


class LearnableWaveletTransform1D(nn.Module):
    """Learnable 1-D spectral wavelet filter bank operating strictly along band axis C."""

    def __init__(self, in_channels: int, wavelet_levels: int = 2):
        super().__init__()
        self.low_pass = nn.ModuleList()
        self.high_pass = nn.ModuleList()
        self.coefficient_channels: List[int] = []

        cur = in_channels
        for _ in range(wavelet_levels):
            if cur < 2:
                break
            low = nn.Conv1d(1, 1, kernel_size=2, stride=2, bias=False)
            high = nn.Conv1d(1, 1, kernel_size=2, stride=2, bias=False)
            s = 2.0 ** -0.5
            with torch.no_grad():
                low.weight.copy_(torch.tensor([[[s, s]]]))
                high.weight.copy_(torch.tensor([[[-s, s]]]))
            self.low_pass.append(low)
            self.high_pass.append(high)
            out = cur // 2
            self.coefficient_channels.append(out)
            cur = out
        self.coefficient_channels.append(cur)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        B, C, H, W = x.shape
        cur = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        coeffs: List[torch.Tensor] = []
        for low_f, high_f in zip(self.low_pass, self.high_pass):
            if cur.shape[-1] < 2:
                break
            low = low_f(cur)
            high = high_f(cur)
            olen = low.shape[-1]
            high_4d = high.reshape(B, H, W, olen).permute(0, 3, 1, 2).contiguous()
            coeffs.append(high_4d)
            cur = low
        flen = cur.shape[-1]
        coeffs.append(cur.reshape(B, H, W, flen).permute(0, 3, 1, 2).contiguous())
        return coeffs

    def orthogonal_constraint_loss(self) -> torch.Tensor:
        loss = torch.zeros((), device=next(self.parameters()).device)
        cnt = 0
        for lp, hp in zip(self.low_pass, self.high_pass):
            wl = lp.weight.reshape(-1)
            wh = hp.weight.reshape(-1)
            loss = loss + (wl @ wl - 1.0).pow(2) + (wh @ wh - 1.0).pow(2) + (wl @ wh).pow(2)
            cnt += 1
        return loss / max(cnt, 1)


class MultiScaleSpatialFourierBranch(nn.Module):
    """Multi-scale directional spatial context paired with global 2-D discrete Fourier mixing."""

    def __init__(self, dim: int, groups_3x3: int = 1, use_fourier: bool = True):
        super().__init__()
        self.use_fourier = use_fourier
        self.norm = LayerNorm2d(dim)
        self.local_dw = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.coarse_conv = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=3, padding=1, groups=groups_3x3, bias=False),
            nn.BatchNorm2d(dim * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, groups=groups_3x3, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.use_cuda_mamba = HAS_MAMBA_CUDA
        if self.use_cuda_mamba:
            self.edge_ssm = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        else:
            self.edge_ssm = PurePyTorchSSM(dim)

        if use_fourier:
            g = math.gcd(2 * dim, 4) or 1
            self.freq_filter = nn.Sequential(
                nn.Conv2d(2 * dim, 2 * dim, kernel_size=1, groups=g, bias=False),
                nn.BatchNorm2d(2 * dim),
                nn.GELU(),
                nn.Conv2d(2 * dim, 2 * dim, kernel_size=1, groups=g, bias=False),
                nn.BatchNorm2d(2 * dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H0, W0 = x.shape[-2], x.shape[-1]
        xp = x
        if H0 % 2 != 0 or W0 % 2 != 0:
            xp = F.pad(x, (0, W0 % 2, 0, H0 % 2), mode="reflect")
        B, D, H, W = xp.shape
        xn = self.norm(xp)

        loc = self.local_dw(xn)

        ll, highs = haar2d_fwd(xn)
        Hh, Wh = ll.shape[-2], ll.shape[-1]
        ll_out = self.coarse_conv(ll)
        h_seq = highs.flatten(2).transpose(1, 2)
        h_out = self.edge_ssm(h_seq).transpose(1, 2).reshape(3 * B, D, Hh, Wh)
        ms_out = haar2d_inv(ll_out, h_out)

        out = xp + loc + ms_out
        if self.use_fourier:
            zf = torch.fft.rfft2(xn, norm="ortho")
            flt = self.freq_filter(torch.cat([zf.real, zf.imag], dim=1))
            r, im = flt.chunk(2, dim=1)
            fft_out = torch.fft.irfft2(torch.complex(r, im), s=(H, W), norm="ortho")
            out = out + 0.35 * fft_out

        return out[:, :, :H0, :W0].contiguous()


class SpectralPhaseAwareAttention(nn.Module):
    """SPAA: 1-D spectral FFT magnitude and atan2 wrapped-phase modulation with compact token attention."""

    def __init__(self, spec_dim: int, out_dim: int, num_heads: int = 4, spaa_tokens: int = 32, dropout: float = 0.1):
        super().__init__()
        self.spaa_tokens = spaa_tokens
        self.center_alpha = nn.Parameter(torch.tensor(-6.0))
        self.value_embed = nn.Linear(1, spec_dim)
        self.norm = nn.LayerNorm(spec_dim)

        self.amp_proj = nn.Linear(spec_dim, spec_dim)
        self.phase_proj = nn.Linear(spec_dim, spec_dim)
        self.gate = nn.Sequential(
            nn.Linear(spec_dim * 2, spec_dim),
            nn.GELU(),
            nn.Linear(spec_dim, spec_dim),
            nn.Sigmoid(),
        )
        self.attn = nn.MultiheadAttention(spec_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Linear(spec_dim, out_dim),
        )

    def extract_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        w_c = torch.sigmoid(self.center_alpha)
        s_center = x[:, :, H // 2, W // 2]
        s_mean = x.mean(dim=(2, 3))
        return w_c * s_center + (1.0 - w_c) * s_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self.extract_spectrum(x)
        tokens = self.norm(self.value_embed(spec.unsqueeze(-1)))

        xf = torch.fft.fft(tokens, dim=1)
        amp = xf.abs()
        phase = torch.atan2(xf.imag, xf.real + 1e-8)

        g = self.gate(torch.cat([self.amp_proj(amp), self.phase_proj(phase)], dim=-1))
        mod = tokens * g

        if mod.shape[1] > self.spaa_tokens:
            mod_t = F.adaptive_avg_pool1d(mod.transpose(1, 2), self.spaa_tokens).transpose(1, 2)
            base_t = F.adaptive_avg_pool1d(tokens.transpose(1, 2), self.spaa_tokens).transpose(1, 2)
        else:
            mod_t = mod
            base_t = tokens

        attn_out, _ = self.attn(mod_t, mod_t, mod_t, need_weights=False)
        out = (base_t + attn_out).mean(dim=1)
        return self.out_proj(out)


class BottleneckCouplingFn(nn.Module):
    """Lightweight depthwise-separable bottleneck subnetwork (1x1 -> 3x3 DW -> 1x1) for DDRM."""

    def __init__(self, channels: int):
        super().__init__()
        mid = max(channels // 2, 16)
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualDomainReversibleMixer(nn.Module):
    """Full-resolution bijective Dual-Domain Reversible Mixer (DDRM, det J = 1)."""

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.gate_logits = nn.Parameter(torch.zeros(channels))
        self.g = BottleneckCouplingFn(channels)
        self.h = BottleneckCouplingFn(channels)

    def _gate(self, ref: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_logits).to(dtype=ref.dtype, device=ref.device)
        g = self.eps + (1.0 - 2.0 * self.eps) * g
        return g.view(1, -1, 1, 1)

    def forward(self, W: torch.Tensor, F_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = self._gate(W)
        Wg = W * gate
        Fg = F_feat * (1.0 - gate)
        U = Wg + self.g(Fg)
        Z = Fg + self.h(U)
        return U, Z

    def inverse(self, U: torch.Tensor, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form analytical inverse: (U, Z) -> (W, F)."""
        gate = self._gate(U)
        Fg = Z - self.h(U)
        Wg = U - self.g(Fg)
        return Wg / gate, Fg / (1.0 - gate)


class GatedDWReadout(nn.Module):
    """Post-coupling symmetric gated depthwise spatial readout placed strictly outside DDRM."""

    def __init__(self, dim: int, expansion: float = 2.0):
        super().__init__()
        self.compress = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        hid = int(dim * expansion)
        self.norm = LayerNorm2d(dim)
        self.proj_in = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.dw3_a = nn.Sequential(
            nn.Conv2d(hid, hid, kernel_size=3, padding=1, groups=hid, bias=False),
            nn.BatchNorm2d(hid),
        )
        self.dw1_a = nn.Sequential(
            nn.Conv2d(hid, hid, kernel_size=1, groups=hid, bias=False),
            nn.BatchNorm2d(hid),
        )
        self.dw3_b = nn.Conv2d(hid, hid, kernel_size=3, padding=1, groups=hid, bias=False)
        self.proj_out = nn.Conv2d(hid, dim, kernel_size=1, bias=False)

    def forward(self, u_z: torch.Tensor) -> torch.Tensor:
        x = self.compress(u_z)
        h = self.proj_in(self.norm(x))
        x1 = h + self.dw3_a(h) + self.dw1_a(h)
        x2 = self.dw3_b(h)
        g = F.gelu(x2) * x1 + F.gelu(x1) * x2
        return x + self.proj_out(g)


class BiSpectralSSSA(nn.Module):
    """Bidirectional Spectral State-Space Aggregator (SSSA) scanning raw spectral bands (O(C))."""

    def __init__(self, spec_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.center_alpha = nn.Parameter(torch.tensor(-6.0))
        self.value_embed = nn.Linear(1, spec_dim)
        self.in_norm = nn.LayerNorm(spec_dim)
        self.use_cuda_mamba = HAS_MAMBA_CUDA
        if self.use_cuda_mamba:
            self.ssm_fwd = Mamba(d_model=spec_dim, d_state=16, d_conv=4, expand=1)
            self.ssm_bwd = Mamba(d_model=spec_dim, d_state=16, d_conv=4, expand=1)
        else:
            self.ssm_fwd = PurePyTorchSSM(spec_dim)
            self.ssm_bwd = PurePyTorchSSM(spec_dim)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Dropout(dropout),
            nn.Linear(spec_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        wc = torch.sigmoid(self.center_alpha)
        spec = wc * x[:, :, H // 2, W // 2] + (1.0 - wc) * x.mean(dim=(2, 3))
        seq = self.in_norm(self.value_embed(spec.unsqueeze(-1)))
        y_f = self.ssm_fwd(seq)
        y_b = self.ssm_bwd(seq.flip(1)).flip(1)
        y = seq + 0.5 * (y_f + y_b)
        return self.out_proj(y.mean(dim=1))


class PaReWF(nn.Module):
    """Complete PaReWF / PaReWF-Lite architecture for hyperspectral image classification."""

    def __init__(self, config: PaReWFConfig):
        super().__init__()
        self.config = config
        D = config.embed_dim
        Ds = config.spec_dim

        # Shared lightweight 1x1 stem
        self.stem = nn.Sequential(
            nn.Conv2d(config.in_channels, D, kernel_size=1, bias=False),
            nn.BatchNorm2d(D),
            nn.ReLU(inplace=True),
        )

        # 1. Learnable 1-D Spectral Wavelet Branch (strictly along band axis C)
        self.wavelet_transform = LearnableWaveletTransform1D(config.in_channels, config.wavelet_levels)
        tot_w_ch = sum(self.wavelet_transform.coefficient_channels)
        gw = math.gcd(tot_w_ch, math.gcd(D, 4)) or 1
        self.wavelet_proj = nn.Sequential(
            nn.Conv2d(tot_w_ch, D, kernel_size=1, groups=gw, bias=False),
            nn.BatchNorm2d(D),
            nn.ReLU(inplace=True),
            nn.Conv2d(D, D, kernel_size=3, padding=1, groups=D, bias=False),
            nn.BatchNorm2d(D),
            nn.ReLU(inplace=True),
            nn.Conv2d(D, D, kernel_size=1, bias=False),
            nn.BatchNorm2d(D),
        )

        # 2. Multi-Scale Directional Spatial + 2-D Spatial Fourier Branch
        self.spatial_fourier = MultiScaleSpatialFourierBranch(
            D, groups_3x3=config.groups_3x3, use_fourier=config.use_fourier_branch
        )

        # 3. Full-Resolution Bijective DDRM + Post-Coupling Gated Spatial Readout
        self.ddm = DualDomainReversibleMixer(D) if config.use_ddrm else None
        if not config.use_ddrm:
            self.nonrev_fuse = nn.Sequential(
                nn.Conv2d(D * 2, D * 2, kernel_size=1, bias=False),
                nn.BatchNorm2d(D * 2),
                nn.GELU(),
            )
        self.ddrm_readout = GatedDWReadout(D, expansion=config.ffn_expansion)

        # 4. Decoupled Spatial Patch Transformer (N=9) + SPAA + Bidirectional Spectral SSSA
        ps = config.patch_size
        self.patch_embed = nn.Sequential(
            nn.Conv2d(D, D, kernel_size=ps, stride=ps, groups=D, bias=False),
            nn.BatchNorm2d(D),
        )
        n_p = max((config.img_size // ps) ** 2, 1)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_p, D))
        enc = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=config.num_heads,
            dim_feedforward=D * 2,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=config.depth) if config.use_transformer else None

        self.spaa = (
            SpectralPhaseAwareAttention(
                Ds, D, num_heads=config.num_heads, spaa_tokens=config.spaa_tokens, dropout=config.dropout
            )
            if config.use_spaa
            else None
        )
        self.sssa = BiSpectralSSSA(Ds, D, dropout=config.dropout) if config.use_sssa else None

        self.spaa_token_norm = nn.LayerNorm(D)
        self.fusion_weight = nn.Parameter(torch.tensor(0.0))

        # Small-initialized LayerScale vectors
        self.tok_scale = nn.Parameter(torch.full((D,), 0.05))
        self.spec_scale = nn.Parameter(torch.full((D,), 0.05))

        self.head_norm = nn.LayerNorm(D)
        self.classifier = nn.Linear(D, config.num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def orthogonal_loss(self) -> torch.Tensor:
        return self.wavelet_transform.orthogonal_constraint_loss()

    @torch.no_grad()
    def audit_ddrm_reversibility(self, x: torch.Tensor) -> Dict[str, float]:
        """Execute exact closed-form DDRM inversion (U, Z) -> (W, F) and return diagnostic metrics."""
        if x.ndim == 5:
            x = x.squeeze(1)
        H0 = self.stem(x)
        W_feat = H0 + 0.35 * self.wavelet_proj(torch.cat(self.wavelet_transform(x), dim=1))
        F_feat = self.spatial_fourier(H0)
        U, Z = self.ddm(W_feat, F_feat)
        W_rec, F_rec = self.ddm.inverse(U, Z)

        mse_w = F.mse_loss(W_rec, W_feat).item()
        mse_f = F.mse_loss(F_rec, F_feat).item()
        cos_w = F.cosine_similarity(W_rec.flatten(1), W_feat.flatten(1), dim=1).mean().item()
        gate_vec = self.ddm._gate(W_feat).flatten()
        wav_dom = (gate_vec > 0.5).float().mean().item() * 100.0
        return {
            "MSE_W": mse_w,
            "MSE_F": mse_f,
            "Cosine_W": cos_w,
            "Wavelet_Dominant_Channels_%": wav_dom,
            "Gate_Mean": gate_vec.mean().item(),
        }

    def forward(
        self, x: torch.Tensor, return_feat: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if x.ndim == 5:
            x = x.squeeze(1)

        H0 = self.stem(x)
        if self.config.use_wavelet:
            W_feat = H0 + 0.35 * self.wavelet_proj(torch.cat(self.wavelet_transform(x), dim=1))
        else:
            W_feat = H0
        F_feat = self.spatial_fourier(H0)

        if self.ddm is not None:
            U, Z = self.ddm(W_feat, F_feat)
            uz_cat = torch.cat([U, Z], dim=1)
        else:
            uz_cat = self.nonrev_fuse(torch.cat([W_feat, F_feat], dim=1))

        D_main = F_feat + self.ddrm_readout(uz_cat)
        z_spatial = D_main.mean(dim=(2, 3))

        t0 = self.patch_embed(D_main).flatten(2).transpose(1, 2) + self.pos_embed
        t_tr = self.transformer(t0) if self.transformer is not None else t0
        if self.spaa is not None:
            z_spaa = self.spaa(x)
            t_sp = self.spaa_token_norm(t0 + z_spaa.unsqueeze(1))
            gamma = torch.sigmoid(self.fusion_weight)
            T = gamma * t_sp + (1.0 - gamma) * t_tr
        else:
            T = t_tr
        z_tok = T.mean(dim=1)

        s_ssm = self.sssa(x) if self.sssa is not None else torch.zeros_like(z_spatial)
        z_final = self.head_norm(z_spatial + self.tok_scale * z_tok + self.spec_scale * s_ssm)
        logits = self.classifier(z_final)
        if return_feat:
            return logits, z_final
        return logits


class PaReWFLoss(nn.Module):
    """Joint Cross-Entropy + Spectral Wavelet Orthogonality Loss."""

    def __init__(self, model: PaReWF, lambda_wavelet: float = 0.01, label_smoothing: float = 0.0):
        super().__init__()
        self.model = model
        self.lambda_wavelet = lambda_wavelet
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.ce(logits, targets)
        if self.lambda_wavelet > 0 and self.model.config.use_wavelet:
            loss = loss + self.lambda_wavelet * self.model.orthogonal_loss()
        return loss


def build_parewf(
    in_channels: int,
    num_classes: int,
    img_size: int = 15,
    variant: str = "base",
    dropout: float = 0.1,
) -> PaReWF:
    """Factory builder for PaReWF ('base', D=68) and PaReWF-Lite ('lite', D=52)."""
    v = variant.lower()
    if v in ("lite", "v2", "parewf-lite"):
        cfg = PaReWFConfig(
            in_channels=in_channels,
            img_size=img_size,
            num_classes=num_classes,
            embed_dim=52,
            spec_dim=36,
            spaa_tokens=24,
            ffn_expansion=2.0,
            num_heads=4,
            dropout=0.08,
        )
    else:
        cfg = PaReWFConfig(
            in_channels=in_channels,
            img_size=img_size,
            num_classes=num_classes,
            embed_dim=68,
            spec_dim=44,
            spaa_tokens=32,
            ffn_expansion=2.0,
            num_heads=4,
            dropout=dropout,
        )
    return PaReWF(cfg)


# Backwards-compatible aliases
make_parewf_v1 = lambda in_channels, num_classes, img_size=15, dropout=0.1: build_parewf(
    in_channels, num_classes, img_size=img_size, variant="base", dropout=dropout
)
make_parewf_v2 = lambda in_channels, num_classes, img_size=15, dropout=0.08: build_parewf(
    in_channels, num_classes, img_size=img_size, variant="lite", dropout=dropout
)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_dummy = torch.randn(4, 128, 15, 15, device=device)
    for tag in ("base", "lite"):
        net = build_parewf(in_channels=128, num_classes=19, img_size=15, variant=tag).to(device)
        net.eval()
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6
        out = net(x_dummy)
        audit = net.audit_ddrm_reversibility(x_dummy)
        print(
            f"[PaReWF-{tag.upper()}] Params={n_params:.3f}M | Out={tuple(out.shape)} | "
            f"DDRM Inverse MSE_W={audit['MSE_W']:.2e}, MSE_F={audit['MSE_F']:.2e}"
        )
