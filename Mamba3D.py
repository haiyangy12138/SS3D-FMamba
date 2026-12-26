# Copyright (c) 2023, Tri Dao, Albert Gu.
# Adapted for v2 spectral attention, v6 spatial scans and v10 H8 fusion.
import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import (
    mamba_inner_fn_no_out_proj,
    selective_scan_fn,
)

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None


@lru_cache(maxsize=4)
def _hilbert_base_order(shape):
    """Order valid CHW voxels by Hilbert distance in the enclosing cube."""
    c, h, w = shape
    n = c * h * w
    p = max(1, (max(shape) - 1).bit_length())
    flat = np.arange(n, dtype=np.int32)
    point = np.stack((flat // (h * w), flat // w % h, flat % w), axis=1)
    q = 1 << p - 1
    while q > 1:
        for d in range(3):
            mask = point[:, d] & q != 0
            point[mask, 0] ^= q - 1
            inverse = ~mask
            swap = (point[inverse, 0] ^ point[inverse, d]) & q - 1
            point[inverse, 0] ^= swap
            point[inverse, d] ^= swap
        q >>= 1
    point[:, 1] ^= point[:, 0]
    point[:, 2] ^= point[:, 1]
    correction = np.zeros(n, dtype=np.int32)
    q = 1 << p - 1
    while q > 1:
        correction ^= np.where(point[:, 2] & q != 0, q - 1, 0).astype(np.int32)
        q >>= 1
    point ^= correction[:, None]
    keys = np.zeros(n, dtype=np.int64)
    for bit in range(p - 1, -1, -1):
        for d in range(3):
            keys = keys << 1 | point[:, d] >> bit & 1
    return torch.from_numpy(np.argsort(keys, kind="stable"))


@lru_cache(maxsize=4)
def _v10_scan_permutations(c, h, w, device, strict=True, scan_curve="h8"):
    """Four in-plane rotations followed by their reversals, with exact inverse maps."""
    if min(c, h, w) < 1:
        raise ValueError(f"Invalid scan grid {(c, h, w)}")
    if not strict or scan_curve != "h8":
        raise ValueError("Only strict H8 is supported")
    base_order = _hilbert_base_order
    with torch.inference_mode(False):
        positions = torch.arange(c * h * w, dtype=torch.long, device="cpu")
        grid = positions.reshape(c, h, w)
        forward, backward = ([], [])
        for turns in range(4):
            rotated = torch.rot90(grid, turns, dims=(-2, -1))
            order = rotated.reshape(-1).index_select(0, base_order(tuple(rotated.shape)))
            inverse = torch.empty_like(order)
            inverse[order] = positions
            forward.append((order.to(device), inverse.to(device)))
            backward.append((order.flip((0,)).to(device), (order.numel() - 1 - inverse).to(device)))
        return tuple(forward + backward)


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=0.0001,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        bimamba_type="v2",
        input_h=64,
        input_w=64,
        input_c=8,
        strict_v10_restore=True,
        v10_scan_curve="h8",
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.input_h = input_h
        self.input_w = input_w
        self.input_c = input_c
        self.strict_v10_restore = strict_v10_restore
        self.v10_scan_curve = v10_scan_curve
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.bimamba_type = bimamba_type
        if bimamba_type == "v10":
            self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
            self.in_proj_b = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        else:
            self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        self.activation = "silu"
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank ** (-0.5) * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True
        A_b = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_b_log = torch.log(A_b)
        self.A_b_log = nn.Parameter(A_b_log)
        self.A_b_log._no_weight_decay = True
        self.conv1d_b = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        self.x_proj_b = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D_b._no_weight_decay = True
        if bimamba_type == "v6":
            A_c = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_c_log = torch.log(A_c)
            self.A_c_log = nn.Parameter(A_c_log)
            self.A_c_log._no_weight_decay = True
            A_d = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_d_log = torch.log(A_d)
            self.A_d_log = nn.Parameter(A_d_log)
            self.A_d_log._no_weight_decay = True
        if bimamba_type == "v6":
            self.conv1d_c = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_c = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_d = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.dt_proj_c = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_d = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.D_c = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_d = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_c._no_weight_decay = True
            self.D_d._no_weight_decay = True
        if bimamba_type == "v10":
            self.conv1d_c = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_e = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_f = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_g = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.conv1d_h = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_c = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_d = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_e = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_f = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_g = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.x_proj_h = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
            )
            self.dt_proj_c = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_d = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_e = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_f = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_g = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.dt_proj_h = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.D_c = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_d = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_e = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_f = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_g = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_h = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_c._no_weight_decay = True
            self.D_d._no_weight_decay = True
            self.D_e._no_weight_decay = True
            self.D_f._no_weight_decay = True
            self.D_g._no_weight_decay = True
            self.D_h._no_weight_decay = True
            A_c = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_c_log = torch.log(A_c)
            self.A_c_log = nn.Parameter(A_c_log)
            self.A_c_log._no_weight_decay = True
            A_d = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_d_log = torch.log(A_d)
            self.A_d_log = nn.Parameter(A_d_log)
            self.A_d_log._no_weight_decay = True
            A_e = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_e_log = torch.log(A_e)
            self.A_e_log = nn.Parameter(A_e_log)
            self.A_e_log._no_weight_decay = True
            A_f = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_f_log = torch.log(A_f)
            self.A_f_log = nn.Parameter(A_f_log)
            self.A_f_log._no_weight_decay = True
            A_g = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_g_log = torch.log(A_g)
            self.A_g_log = nn.Parameter(A_g_log)
            self.A_g_log._no_weight_decay = True
            A_h = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            A_h_log = torch.log(A_h)
            self.A_h_log = nn.Parameter(A_h_log)
            self.A_h_log._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.norm = nn.LayerNorm(self.d_inner)

    def _scan_v10_direction(self, xz, extra_emb, indices, suffix, A):
        order, restore = indices
        x, z = xz.index_select(-1, order).chunk(2, dim=1)
        condition = extra_emb.index_select(-1, order)
        seqlen = xz.shape[-1]
        conv = getattr(self, "conv1d" + suffix)
        x_proj = getattr(self, "x_proj" + suffix)
        dt_proj = getattr(self, "dt_proj" + suffix)
        D = getattr(self, "D" + suffix)
        if causal_conv1d_fn is None:
            x = self.act(conv(x)[..., :seqlen])
        else:
            assert self.activation in ["silu", "swish"]
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(conv.weight, "d 1 w -> d w"),
                bias=conv.bias,
                activation=self.activation,
            )
        coeffs = x_proj(rearrange(condition, "b d l -> (b l) d"))
        dt, B, C = torch.split(coeffs, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(dt_proj.weight @ dt.t(), "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        assert self.activation in ["silu", "swish"]
        scanned = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            D.float(),
            z=z,
            delta_bias=dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=False,
        )
        return scanned.index_select(-1, restore)

    def forward(self, hidden_states, extra_emb=None):
        batch, seqlen, dim = hidden_states.shape
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
        if extra_emb is not None:
            extra_emb = rearrange(
                self.in_proj_b.weight @ rearrange(extra_emb, "b l d -> d (b l)"),
                "d (b l) -> b d l",
                l=seqlen,
            )
            if self.in_proj_b.bias is not None:
                extra_emb = extra_emb + rearrange(
                    self.in_proj_b.bias.to(dtype=xz.dtype), "d -> d 1"
                )
        A = -torch.exp(self.A_log.float())
        if self.bimamba_type == "v2":
            A_b = -torch.exp(self.A_b_log.float())
            out = mamba_inner_fn_no_out_proj(
                xz,
                self.conv1d.weight,
                self.conv1d.bias,
                self.x_proj.weight,
                self.dt_proj.weight,
                A,
                None,
                None,
                self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
            out_b = mamba_inner_fn_no_out_proj(
                xz.flip([-1]),
                self.conv1d_b.weight,
                self.conv1d_b.bias,
                self.x_proj_b.weight,
                self.dt_proj_b.weight,
                A_b,
                None,
                None,
                self.D_b.float(),
                delta_bias=self.dt_proj_b.bias.float(),
                delta_softplus=True,
            )
            out = F.linear(
                self.norm(rearrange(out + out_b.flip([-1]), "b d l -> b l d") / 2),
                self.out_proj.weight,
                self.out_proj.bias,
            )
        elif self.bimamba_type == "v6":
            xz_b = rearrange(xz, "b d (h w) -> b d h w", h=self.input_h, w=self.input_w)
            xz_b = rearrange(
                xz_b.transpose(-2, -1).contiguous(),
                "b d w h -> b d (w h)",
                w=self.input_w,
                h=self.input_h,
            )
            A_b = -torch.exp(self.A_b_log.float())
            A_c = -torch.exp(self.A_c_log.float())
            A_d = -torch.exp(self.A_d_log.float())
            out = mamba_inner_fn_no_out_proj(
                xz,
                self.conv1d.weight,
                self.conv1d.bias,
                self.x_proj.weight,
                self.dt_proj.weight,
                A,
                None,
                None,
                self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
            out_b = mamba_inner_fn_no_out_proj(
                xz.flip([-1]),
                self.conv1d_b.weight,
                self.conv1d_b.bias,
                self.x_proj_b.weight,
                self.dt_proj_b.weight,
                A_b,
                None,
                None,
                self.D_b.float(),
                delta_bias=self.dt_proj_b.bias.float(),
                delta_softplus=True,
            )
            out_c = mamba_inner_fn_no_out_proj(
                xz_b,
                self.conv1d_c.weight,
                self.conv1d_c.bias,
                self.x_proj_c.weight,
                self.dt_proj_c.weight,
                A_c,
                None,
                None,
                self.D_c.float(),
                delta_bias=self.dt_proj_c.bias.float(),
                delta_softplus=True,
            )
            out_d = mamba_inner_fn_no_out_proj(
                xz_b.flip([-1]),
                self.conv1d_d.weight,
                self.conv1d_d.bias,
                self.x_proj_d.weight,
                self.dt_proj_d.weight,
                A_d,
                None,
                None,
                self.D_d.float(),
                delta_bias=self.dt_proj_d.bias.float(),
                delta_softplus=True,
            )
            out_c = rearrange(out_c, "b d (w h) -> b d w h", w=self.input_w, h=self.input_h)
            out_c = rearrange(
                out_c.transpose(-2, -1).contiguous(),
                "b d h w -> b d (h w)",
                h=self.input_h,
                w=self.input_w,
            )
            out_d = rearrange(
                out_d.flip([-1]), "b d (w h) -> b d w h", w=self.input_w, h=self.input_h
            )
            out_d = rearrange(
                out_d.transpose(-2, -1).contiguous(),
                "b d h w -> b d (h w)",
                h=self.input_h,
                w=self.input_w,
            )
            out = F.linear(
                self.norm(rearrange(out + out_b.flip([-1]) + out_c + out_d, "b d l -> b l d") / 4),
                self.out_proj.weight,
                self.out_proj.bias,
            )
        elif self.bimamba_type == "v10":
            if extra_emb is None or seqlen != self.input_c * self.input_h * self.input_w:
                raise ValueError("v10 requires a condition and one token per (band, row, column)")
            permutations = _v10_scan_permutations(
                self.input_c,
                self.input_h,
                self.input_w,
                xz.device,
                self.strict_v10_restore,
                self.v10_scan_curve,
            )
            suffixes = ("", "_b", "_c", "_d", "_e", "_f", "_g", "_h")
            accumulated = None
            for suffix, indices in zip(suffixes, permutations):
                direction_A = A
                if suffix:
                    direction_A = -torch.exp(getattr(self, "A" + suffix + "_log").float())
                restored = self._scan_v10_direction(xz, extra_emb, indices, suffix, direction_A)
                accumulated = restored if accumulated is None else accumulated + restored
                del restored
            tokens = rearrange(accumulated, "b d l -> b l d")
            tokens = tokens / 8
            tokens = self.norm(tokens)
            out = F.linear(tokens, self.out_proj.weight, self.out_proj.bias)
        else:
            raise ValueError("Expected v2, v6 or v10")
        return out
