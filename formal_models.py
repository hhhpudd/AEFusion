"""Unified zero-dead-parameter model suite for AEFusion_v2 formal experiments.

Supported modes (all sharing the identical ResNet-34 + VMamba-Tiny dual encoder & gated decoder):
  - aefusion_v2   : Full 5-DoF Elliptical Polar-to-Cartesian Attention (EC2P -> Polar MHSA+CircularConv -> EP2C)
  - cafnet_ring   : Fixed origin-centered Circular Ring Attention (CAFNet same-backbone control)
  - v0_concat     : Direct dual-branch concatenation + 1x1 compression (w/o MSC, w/o Consensus, w/o DAPA, w/o RES)
  - v1_no_dapa    : MSC + Cross-branch Consensus + Residual bottleneck (w/o DAPA)
  - v3_dapa_circle: 3-DoF Adaptive Circle Polar-to-Cartesian Attention (forces a == b, phi == 0)
"""

import math
import numpy as np
import cv2
import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34
from timm.models.layers import trunc_normal_


# ============================================================================
# 1. Shared Building Blocks
# ============================================================================

class Conv(nn.Module):
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding=(kernel_size - 1) // 2, bias=bias)
        self.bn = nn.BatchNorm2d(out_dim) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ConvPro(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_1 = nn.Conv2d(in_channels, out_channels // 4, 3, padding=1, groups=1, bias=True)
        self.conv_2 = nn.Conv2d(in_channels, out_channels // 4, 5, padding=2, groups=4, bias=True)
        self.conv_3 = nn.Conv2d(in_channels, out_channels // 4, 7, padding=3, groups=8, bias=True)
        self.conv_4 = nn.Conv2d(in_channels, out_channels // 4, 9, padding=4, groups=16, bias=True)

    def forward(self, x):
        return torch.cat((self.conv_1(x), self.conv_2(x), self.conv_3(x), self.conv_4(x)), dim=1)


class Residual(nn.Module):
    def __init__(self, inp_dim, out_dim):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(inp_dim)
        self.conv1 = Conv(inp_dim, out_dim // 2, 1, relu=False)
        self.bn2 = nn.BatchNorm2d(out_dim // 2)
        self.conv2 = Conv(out_dim // 2, out_dim // 2, 3, relu=False)
        self.bn3 = nn.BatchNorm2d(out_dim // 2)
        self.conv3 = Conv(out_dim // 2, out_dim, 1, relu=False)
        self.need_skip = (inp_dim != out_dim)
        self.skip_layer = Conv(inp_dim, out_dim, 1, relu=False) if self.need_skip else None

    def forward(self, x):
        residual = self.skip_layer(x) if self.need_skip else x
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out))) + out
        out = self.conv3(self.relu(self.bn3(out)))
        return out + residual


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels),
            nn.BatchNorm2d(out_channels),
        )
        self.identity = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.double_conv(x) + self.identity(x))


class Up(nn.Module):
    def __init__(self, in_ch1, out_ch, in_ch2=0, attn=False):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch1 + in_ch2, out_ch)
        self.attn_block = AttentionBlock(in_ch1, in_ch2, out_ch) if attn else None

    def forward(self, x1, x2=None):
        x1 = self.up(x1)
        if x2 is not None:
            diffY = x2.size(2) - x1.size(2)
            diffX = x2.size(3) - x1.size(3)
            if diffX != 0 or diffY != 0:
                x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
            if self.attn_block is not None:
                x2 = self.attn_block(x1, x2)
            x1 = torch.cat([x2, x1], dim=1)
        return self.conv(x1)


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        if m.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
            bound = 1.0 / math.sqrt(max(fan_in, 1))
            nn.init.uniform_(m.bias, -bound, bound)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


# ============================================================================
# 2. CAFNet Circular Ring Attention (Same-Backbone Control)
# ============================================================================

def _build_cart_to_polar_maps(center, max_radius):
    w = max_radius
    h = int(np.round(max_radius * np.pi))
    mapx = np.zeros((h, w), dtype=np.float32)
    mapy = np.zeros((h, w), dtype=np.float32)
    Kangle = (2 * np.pi) / h
    rhos = np.arange(w, dtype=np.float32) * (max_radius / w)
    for phi in range(h):
        ang = Kangle * phi
        cp, sp = np.cos(ang), np.sin(ang)
        mapx[phi, :] = rhos * cp + center[1]
        mapy[phi, :] = rhos * sp + center[0]
    return torch.from_numpy(mapx).unsqueeze(0), torch.from_numpy(mapy).unsqueeze(0)


def _build_polar_to_cart_maps(dsize, max_radius, center, src_size):
    h, w = dsize
    angle_border = 1
    ssize_w = src_size[1]
    ssize_h = src_size[0] - 2 * angle_border
    mapx = np.zeros((h, w), dtype=np.float32)
    mapy = np.zeros((h, w), dtype=np.float32)
    Kangle = 2 * np.pi / ssize_h
    Kmag = max_radius / ssize_w
    bufx = np.arange(w, dtype=np.float32) - center[1]
    for y in range(h):
        bufy = np.full(w, y - center[0], dtype=np.float32)
        bufp, bufa = cv2.cartToPolar(bufx, bufy, angleInDegrees=False)
        mapx[y, :] = bufp.reshape(-1) / Kmag
        mapy[y, :] = (bufa.reshape(-1) / Kangle) + angle_border
    return torch.from_numpy(mapx).unsqueeze(0), torch.from_numpy(mapy).unsqueeze(0)


class RingAttentionClean(nn.Module):
    def __init__(self, in_planes, imgsize, radius, ring_width, num_heads=2):
        super().__init__()
        self.ring_width = ring_width
        c2p_x, c2p_y = _build_cart_to_polar_maps((imgsize // 2, imgsize // 2), radius)
        p2c_x, p2c_y = _build_polar_to_cart_maps(
            (imgsize, imgsize), radius, (imgsize // 2, imgsize // 2), (round(radius * 3.14), radius)
        )
        self.register_buffer("c2p_x", c2p_x)
        self.register_buffer("c2p_y", c2p_y)
        self.register_buffer("p2c_x", p2c_x)
        self.register_buffer("p2c_y", p2c_y)

        token_dim = int(round(radius * np.pi)) * ring_width
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, token_dim))
        trunc_normal_(self.pos_embed, std=0.02)
        self.mhsa = nn.MultiheadAttention(token_dim, num_heads, batch_first=True)

    def forward(self, x):
        polar = kornia.geometry.transform.remap(x, self.c2p_x, self.c2p_y)
        b, c, h, _ = polar.shape
        x_slice = polar[:, :, :, -self.ring_width:].reshape(b, c, -1) + self.pos_embed
        out = self.mhsa(x_slice, x_slice, x_slice, need_weights=False)[0]
        out_slice = out.reshape(b, c, h, self.ring_width)
        if polar.shape[-1] > self.ring_width:
            pad = torch.zeros(b, c, h, polar.shape[-1] - self.ring_width, device=x.device, dtype=x.dtype)
            full_polar = torch.cat([pad, out_slice], dim=-1)
        else:
            full_polar = out_slice
        return kornia.geometry.transform.remap(full_polar, self.p2c_x, self.p2c_y)


# ============================================================================
# 3. SpatialMomentPool & Predictors (5-DoF Ellipse vs 3-DoF Circle)
# ============================================================================

class SpatialMomentPool(nn.Module):
    def forward(self, x):
        batch, channels, height, width = x.shape
        values = x.clamp_min(0.0)
        xs = torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype)
        ys = torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype)
        sum_x = values.sum(dim=2)
        sum_y = values.sum(dim=3)
        total = sum_x.sum(dim=-1).clamp_min(1e-6)
        mass = values.mean(dim=(2, 3))
        mx = (sum_x * xs).sum(dim=-1) / total
        my = (sum_y * ys).sum(dim=-1) / total
        vx = ((sum_x * xs.square()).sum(dim=-1) / total - mx.square()).clamp_min(0.0)
        vy = ((sum_y * ys.square()).sum(dim=-1) / total - my.square()).clamp_min(0.0)
        exy = torch.einsum("bchw,h,w->bc", values, ys, xs) / total
        cov = exy - mx * my
        return torch.cat((mass, mx, my, vx, vy, cov), dim=1)


class DAPAPredictorV2(nn.Module):
    """5-DoF Ellipse (circle_only=False) or 3-DoF Adaptive Circle (circle_only=True)."""
    def __init__(self, in_channels, has_cond=True, circle_only=False):
        super().__init__()
        self.has_cond = has_cond
        self.circle_only = circle_only
        in_ch = in_channels + (1 if has_cond else 0)
        mid_ch = min(in_channels, 128)
        hidden = max(mid_ch // 2, 64)
        self.conv_local = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.pool = SpatialMomentPool()
        out_dim = 3 if circle_only else 6
        self.mlp = nn.Sequential(
            nn.Linear(mid_ch * 6, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, out_dim),
        )
        self.last_c2_s2 = None
        self.reset_mlp()

    def reset_mlp(self):
        for idx in (0, 2):
            nn.init.kaiming_normal_(self.mlp[idx].weight, a=0.01, nonlinearity="leaky_relu")
            nn.init.zeros_(self.mlp[idx].bias)
        with torch.no_grad():
            if self.circle_only:
                self.mlp[4].weight.normal_(0.0, 0.005)
                self.mlp[4].bias.copy_(torch.tensor([0.0, 0.0, -0.4]))
            else:
                self.mlp[4].weight[:4].normal_(0.0, 0.005)
                self.mlp[4].weight[4:].normal_(0.0, 0.02)
                self.mlp[4].bias.copy_(torch.tensor([0.0, 0.0, -0.4, -1.2, 0.15, 0.0]))

    def forward(self, f_pro, d_prev=None, center_prev=None):
        b, _, h, w = f_pro.shape
        if self.has_cond:
            if d_prev is None:
                d_prev = torch.zeros(b, 1, h, w, device=f_pro.device, dtype=f_pro.dtype)
            elif d_prev.shape[2:] != (h, w):
                d_prev = F.interpolate(d_prev, size=(h, w), mode="bilinear", align_corners=True)
            x = torch.cat([f_pro, d_prev], dim=1)
        else:
            x = f_pro

        raw = self.mlp(self.pool(self.conv_local(x)))

        if center_prev is None:
            cx = 0.85 * torch.tanh(raw[:, 0:1])
            cy = 0.85 * torch.tanh(raw[:, 1:2])
        else:
            cx = (center_prev[:, 0:1] + 0.30 * torch.tanh(raw[:, 0:1])).clamp(-0.85, 0.85)
            cy = (center_prev[:, 1:2] + 0.30 * torch.tanh(raw[:, 1:2])).clamp(-0.85, 0.85)

        if self.circle_only:
            r = (0.06 + 0.65 * torch.sigmoid(raw[:, 2:3])).clamp(0.05, 0.95)
            phi = torch.zeros_like(r)
            self.last_c2_s2 = torch.cat([torch.ones_like(r), torch.zeros_like(r)], dim=1)
            return torch.cat([cx, cy, r, r, phi], dim=1)

        s = 0.06 + 0.65 * torch.sigmoid(raw[:, 2:3])
        log_ar = 0.04 + 1.16 * torch.sigmoid(raw[:, 3:4])
        a = (s * torch.exp(0.5 * log_ar)).clamp(0.05, 0.95)
        b_ax = (s * torch.exp(-0.5 * log_ar)).clamp(0.05, 0.95)

        u2, v2 = raw[:, 4:5], raw[:, 5:6]
        norm2 = torch.sqrt(u2.square() + v2.square() + 1e-4)
        c2, s2 = u2 / norm2, v2 / norm2
        self.last_c2_s2 = torch.cat([c2, s2], dim=1)
        phi = 0.5 * torch.atan2(s2, c2)
        return torch.cat([cx, cy, a, b_ax, phi], dim=1)


class DAPAv2(nn.Module):
    """Differentiable Elliptical/Circular Polar-to-Cartesian 2D Attention."""
    def __init__(self, in_planes, imgsize, has_cond=True, num_radii=8, num_angles=32,
                 num_heads=4, rho_max=1.50, circle_only=False):
        super().__init__()
        self.in_planes = in_planes
        self.imgsize = imgsize
        self.num_radii = num_radii
        self.num_angles = num_angles
        self.num_points = num_radii * num_angles
        self.num_heads = num_heads
        self.head_dim = in_planes // num_heads
        self.scale = self.head_dim ** -0.5
        self.rho_max = float(rho_max)
        self.circle_only = circle_only

        self.predictor = DAPAPredictorV2(in_planes, has_cond=has_cond, circle_only=circle_only)

        radii = torch.linspace(0.0, self.rho_max, num_radii)
        angles = torch.linspace(-math.pi, math.pi, num_angles + 1)[:-1]
        rr, aa = torch.meshgrid(radii, angles, indexing="ij")
        self.register_buffer("ux", rr * torch.cos(aa))
        self.register_buffer("uy", rr * torch.sin(aa))
        self.register_buffer("rho_rel", ((rr - 1.0) / self.rho_max).unsqueeze(0).unsqueeze(0))

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, imgsize),
            torch.linspace(-1.0, 1.0, imgsize),
            indexing="ij",
        )
        self.register_buffer("cart_xx", xx)
        self.register_buffer("cart_yy", yy)

        self.pos_embed = nn.Parameter(torch.zeros(1, in_planes, self.num_points))
        self.norm1 = nn.LayerNorm(in_planes)
        self.W_q = nn.Conv1d(in_planes, in_planes, 1, bias=False)
        self.W_k = nn.Conv1d(in_planes, in_planes, 1, bias=False)
        self.W_v = nn.Conv1d(in_planes, in_planes, 1, bias=False)
        self.W_o = nn.Conv1d(in_planes, in_planes, 1, bias=False)
        self.drop_attn = nn.Dropout(0.1)

        self.norm2 = nn.LayerNorm(in_planes)
        self.polar_dwconv = nn.Conv2d(in_planes, in_planes, 3, padding=0, groups=in_planes, bias=False)
        self.polar_gn = nn.GroupNorm(num_groups=min(8, in_planes), num_channels=in_planes)
        self.polar_pwconv = nn.Conv2d(in_planes + 1, in_planes, 1, bias=True)
        self.gamma_scale = nn.Parameter(torch.ones(1, in_planes, 1, 1))

        self._params_raw = None
        self.current_params = None
        self.reset_parameters()

    def reset_parameters(self):
        self.predictor.reset_mlp()
        trunc_normal_(self.pos_embed, std=0.02)
        for m in (self.W_q, self.W_k, self.W_v):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
        nn.init.normal_(self.W_o.weight, mean=0.0, std=0.02)
        nn.init.kaiming_normal_(self.polar_dwconv.weight, mode="fan_in", nonlinearity="relu")
        nn.init.normal_(self.polar_pwconv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.polar_pwconv.bias)
        nn.init.ones_(self.gamma_scale)

    def _cart_to_polar(self, x, theta):
        cx, cy, a, b_ax, phi = [theta[:, i].view(-1, 1, 1) for i in range(5)]
        cos_p, sin_p = torch.cos(phi), torch.sin(phi)
        ux, uy = self.ux.unsqueeze(0), self.uy.unsqueeze(0)
        gx = a * cos_p * ux - b_ax * sin_p * uy + cx
        gy = a * sin_p * ux + b_ax * cos_p * uy + cy
        grid = torch.stack([gx, gy], dim=-1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def _circular_polar_conv(self, p_norm2):
        b = p_norm2.shape[0]
        p_pad = F.pad(p_norm2, (1, 1, 0, 0), mode="circular")
        p_pad = F.pad(p_pad, (0, 0, 1, 1), mode="replicate")
        dw = F.gelu(self.polar_gn(self.polar_dwconv(p_pad)))
        rho_feat = self.rho_rel.expand(b, -1, -1, -1)
        return self.polar_pwconv(torch.cat([dw, rho_feat], dim=1))

    def _polar_to_cart(self, delta_polar, theta, h, w):
        p_closed = torch.cat([delta_polar, delta_polar[:, :, :, :1]], dim=-1)
        if (h, w) == (self.imgsize, self.imgsize):
            xx, yy = self.cart_xx, self.cart_yy
        else:
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=theta.device, dtype=theta.dtype),
                torch.linspace(-1.0, 1.0, w, device=theta.device, dtype=theta.dtype),
                indexing="ij",
            )
        cx, cy, a, b_ax, phi = [theta[:, i].view(-1, 1, 1) for i in range(5)]
        dx = xx.unsqueeze(0) - cx
        dy = yy.unsqueeze(0) - cy
        cos_p, sin_p = torch.cos(phi), torch.sin(phi)
        u = (dx * cos_p + dy * sin_p) / a.clamp_min(0.03)
        v = (-dx * sin_p + dy * cos_p) / b_ax.clamp_min(0.03)
        rho = torch.sqrt(u.square() + v.square() + 1e-6)
        alpha = torch.atan2(v, u)
        gx = alpha / math.pi
        gy = 2.0 * (rho / self.rho_max) - 1.0
        inv_grid = torch.stack([gx, gy], dim=-1)
        cart = F.grid_sample(p_closed, inv_grid, mode="bilinear", padding_mode="border", align_corners=True)
        window = torch.sigmoid(6.0 * (self.rho_max - rho)).unsqueeze(1)
        return self.gamma_scale * cart * window

    def forward(self, x, d_prev=None, center_prev=None):
        b, c, h, w = x.shape
        theta = self.predictor(x.detach(), d_prev=d_prev, center_prev=center_prev)
        self._params_raw = theta
        self.current_params = theta.detach()

        polar = self._cart_to_polar(x, theta)
        nr, nt, n_tok = self.num_radii, self.num_angles, self.num_points
        p_norm = self.norm1(polar.flatten(2).transpose(1, 2)).transpose(1, 2)
        p_pe = p_norm + self.pos_embed
        q = self.W_q(p_pe).view(b, self.num_heads, self.head_dim, n_tok)
        k = self.W_k(p_pe).view(b, self.num_heads, self.head_dim, n_tok)
        v = self.W_v(p_norm).view(b, self.num_heads, self.head_dim, n_tok)
        attn = self.drop_attn(torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) * self.scale, dim=-1))
        attn_out = self.W_o(torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(b, c, n_tok)).view(b, c, nr, nt)

        p_mid = polar + attn_out
        p_norm2 = self.norm2(p_mid.flatten(2).transpose(1, 2)).transpose(1, 2).view(b, c, nr, nt)
        delta_polar = attn_out + self._circular_polar_conv(p_norm2)
        return self._polar_to_cart(delta_polar, theta, h, w)


# ============================================================================
# 4. Stage Fusion & Dual-Branch Network (All 5 Modes, Zero Dead Params)
# ============================================================================

class FormalStageFusion(nn.Module):
    def __init__(self, channels, imgsize, mode="aefusion_v2", is_top_stage=False, is_terminal_stage=False,
                 ring_radius=12, ring_width=2, polar_nr=8, polar_nt=32, drop_rate=0.1):
        super().__init__()
        self.mode = mode
        self.dropout = nn.Dropout2d(drop_rate)
        self.dapa = None
        self.ring_attn = None
        self.cond_head = None

        if mode == "v0_concat":
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            return

        self.convpro = ConvPro(channels * 2, channels * 2)
        self.conv_down1 = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

        self.W_g = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=True), nn.BatchNorm2d(channels))
        self.W_t = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=True), nn.BatchNorm2d(channels))
        self.W = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=True), nn.BatchNorm2d(channels), nn.Sigmoid())

        if mode in ("aefusion_v2", "v3_dapa_circle"):
            self.dapa = DAPAv2(
                channels, imgsize=imgsize, has_cond=(not is_top_stage),
                num_radii=polar_nr, num_angles=polar_nt,
                circle_only=(mode == "v3_dapa_circle"),
            )
            mid_cond = min(channels // 2, 64)
            self.cond_head = None if is_terminal_stage else nn.Sequential(
                nn.Conv2d(channels, mid_cond, 3, padding=1),
                nn.BatchNorm2d(mid_cond),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_cond, 1, 1),
                nn.Tanh(),
            )
        elif mode == "cafnet_ring":
            self.ring_attn = RingAttentionClean(channels, imgsize=imgsize, radius=ring_radius, ring_width=ring_width)
        elif mode == "v1_no_dapa":
            pass
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.conv_down = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.residual = Residual(channels * 2, channels)

    def forward(self, g, m, d_prev=None, center_prev=None):
        if self.mode == "v0_concat":
            return self.dropout(self.fuse_conv(torch.cat([g, m], dim=1))), None

        consensus = self.W(self.W_g(g) * self.W_t(m))
        l_feat = self.relu(self.bn1(self.conv_down1(self.convpro(torch.cat([g, m], dim=1)))))

        if self.mode in ("aefusion_v2", "v3_dapa_circle"):
            mod = self.dapa(l_feat, d_prev=d_prev, center_prev=center_prev)
            z_feat = self.conv_down(l_feat + mod) + l_feat
        elif self.mode == "cafnet_ring":
            mod = self.ring_attn(l_feat)
            z_feat = self.conv_down(l_feat + mod) + l_feat
        else:  # v1_no_dapa
            z_feat = self.conv_down(l_feat) + l_feat

        d_out = self.cond_head(z_feat.detach()) if self.cond_head is not None else None
        j_feat = self.dropout(self.residual(torch.cat([consensus, z_feat], dim=1)))
        return j_feat, d_out


class FormalDualBranchNet(nn.Module):
    def __init__(self, Backbone_VSSM, mode="aefusion_v2", input_size=352,
                 resnet_ckpt=None, vmamba_ckpt=None, drop_rate=0.2):
        super().__init__()
        assert input_size % 32 == 0
        self.input_size = input_size
        self.mode = mode

        cnn = resnet34()
        if resnet_ckpt is not None:
            cnn.load_state_dict(torch.load(str(resnet_ckpt), map_location="cpu"))
        self.conv1 = cnn.conv1
        self.bn1 = cnn.bn1
        self.relu = cnn.relu
        self.maxpool = cnn.maxpool
        self.layer1 = cnn.layer1
        self.layer2 = cnn.layer2
        self.layer3 = cnn.layer3
        self.layer4 = cnn.layer4

        self.vmamba = Backbone_VSSM(
            out_indices=(0, 1, 2, 3), depths=[2, 2, 9, 2], dims=96,
            drop_path_rate=0.2, patch_size=4, in_chans=3,
            ssm_d_state=16, ssm_ratio=2.0, ssm_dt_rank="auto",
            ssm_init="v0", forward_type="v0", mlp_ratio=0.0,
            patch_norm=True, norm_layer="ln", downsample_version="v1",
            patchembed_version="v1", posembed=False,
        )
        if vmamba_ckpt is not None:
            saved = torch.load(str(vmamba_ckpt), map_location="cpu")
            state = saved.get("model", saved)
            if state and all(k.startswith("module.") for k in state):
                state = {k[7:]: v for k, v in state.items()}
            mismatch = self.vmamba.load_state_dict(state, strict=False)
            missing = [k for k in mismatch.missing_keys if not k.startswith("outnorm")]
            if missing:
                raise RuntimeError("Missing VMamba pretrained keys: " + str(missing[:10]))

        self.native_adapters = nn.ModuleList([
            nn.Conv2d(src, dst, 1, bias=False)
            for src, dst in zip((96, 192, 384, 768), (64, 128, 256, 512))
        ])
        self.drop = nn.Dropout2d(drop_rate)

        s = input_size // 32
        r4 = (s + 1) // 2  # 6 at 352, 4 at 256
        self.fuse4 = FormalStageFusion(512, s, mode=mode, is_top_stage=True, is_terminal_stage=False,
                                       ring_radius=r4, ring_width=2, polar_nr=6, polar_nt=24)
        self.fuse3 = FormalStageFusion(256, s * 2, mode=mode, is_top_stage=False, is_terminal_stage=False,
                                       ring_radius=r4 * 2, ring_width=2, polar_nr=8, polar_nt=32)
        self.fuse2 = FormalStageFusion(128, s * 4, mode=mode, is_top_stage=False, is_terminal_stage=False,
                                       ring_radius=r4 * 4, ring_width=4, polar_nr=12, polar_nt=48)
        self.fuse1 = FormalStageFusion(64, s * 8, mode=mode, is_top_stage=False, is_terminal_stage=True,
                                       ring_radius=r4 * 8, ring_width=8, polar_nr=16, polar_nt=64)

        self.dec3 = Up(512, 256, 256, attn=True)
        self.dec2 = Up(256, 128, 128, attn=True)
        self.dec1 = Up(128, 64, 64, attn=True)

        self.final_x1 = Conv(64, 64, 1, bn=True, relu=True)
        self.final_1 = nn.Sequential(Conv(64, 64, 3, bn=True, relu=True), Conv(64, 1, 3, bn=False, relu=False))
        self.convv = Conv(64, 1, 1, bn=False, relu=False)

        for mod in (self.native_adapters, self.fuse4, self.fuse3, self.fuse2, self.fuse1,
                    self.dec3, self.dec2, self.dec1, self.final_x1, self.final_1, self.convv):
            mod.apply(init_weights)
        if mode in ("aefusion_v2", "v3_dapa_circle"):
            for fblock in (self.fuse4, self.fuse3, self.fuse2, self.fuse1):
                fblock.dapa.reset_parameters()

    def get_dapa_stages(self):
        if self.mode not in ("aefusion_v2", "v3_dapa_circle"):
            return []
        return [self.fuse4.dapa, self.fuse3.dapa, self.fuse2.dapa, self.fuse1.dapa]

    def forward(self, images):
        v_feats = self.vmamba(images)
        m1, m2, m3, m4 = [self.drop(proj(f)) for proj, f in zip(self.native_adapters, v_feats)]

        g0 = self.relu(self.bn1(self.conv1(images)))
        g1 = self.drop(self.layer1(self.maxpool(g0)))
        g2 = self.drop(self.layer2(g1))
        g3 = self.drop(self.layer3(g2))
        g4 = self.drop(self.layer4(g3))

        has_dapa = self.mode in ("aefusion_v2", "v3_dapa_circle")
        j4, d4 = self.fuse4(g4, m4, d_prev=None, center_prev=None)
        c4 = self.fuse4.dapa._params_raw[:, :2] if has_dapa else None

        j3, d3 = self.fuse3(g3, m3, d_prev=d4, center_prev=c4)
        f3 = self.dec3(j4, j3)
        c3 = self.fuse3.dapa._params_raw[:, :2] if has_dapa else None

        j2, d2 = self.fuse2(g2, m2, d_prev=d3, center_prev=c3)
        f2 = self.dec2(f3, j2)
        c2 = self.fuse2.dapa._params_raw[:, :2] if has_dapa else None

        j1, _ = self.fuse1(g1, m1, d_prev=d2, center_prev=c2)
        f1 = self.dec1(f2, j1)

        z_x = self.final_x1(f1)
        z_x = F.relu(F.interpolate(z_x + g1, scale_factor=2, mode="bilinear", align_corners=False))
        z_x = F.relu(F.interpolate(z_x + g0, scale_factor=2, mode="bilinear", align_corners=False))
        z_x = self.convv(z_x)

        z_m = F.interpolate(self.final_1(m1), scale_factor=4, mode="bilinear", align_corners=False)

        z_o = F.relu(F.interpolate(f1 + g1, scale_factor=2, mode="bilinear", align_corners=False))
        z_o = F.relu(F.interpolate(z_o + g0, scale_factor=2, mode="bilinear", align_corners=False))
        z_o = self.convv(z_o)

        return z_x, z_m, z_o


# ============================================================================
# 5. Losses & Common Utilities
# ============================================================================

def structure_loss(pred, mask):
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred_sig = torch.sigmoid(pred)
    inter = ((pred_sig * mask) * weit).sum(dim=(2, 3))
    union = ((pred_sig + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def compute_clean_shape_reg(dapa_stages):
    params = [m._params_raw for m in dapa_stages]
    terms = []
    for p in params:
        linf = torch.maximum(p[:, 0].abs(), p[:, 1].abs())
        terms.append(F.relu(linf - 0.80).square().mean())
        ratio = (p[:, 2] / p[:, 3].clamp_min(1e-6)).clamp(max=20.0)
        terms.append(F.relu(ratio - 5.0).mean())
    for i in range(len(params) - 1):
        terms.append((params[i][:, :4] - params[i + 1][:, :4]).abs().mean())
    return torch.stack(terms).mean()


def _soft_ellipse_mask(theta, grid, temp=8.0):
    cx, cy, a, b_ax, phi = [theta[:, i].unsqueeze(-1).unsqueeze(-1) for i in range(5)]
    dx = grid[0].unsqueeze(0) - cx
    dy = grid[1].unsqueeze(0) - cy
    cos_p, sin_p = torch.cos(phi), torch.sin(phi)
    u = cos_p * dx + sin_p * dy
    v = -sin_p * dx + cos_p * dy
    r2 = (u / a.clamp_min(0.02)).square() + (v / b_ax.clamp_min(0.02)).square()
    return torch.sigmoid((1.0 - r2) * temp)


def compute_v2_ellipse_loss(dapa_stages, eparams, econf, param_w=0.25, temp=8.0, circle_only=False):
    b = eparams.shape[0]
    conf = econf.to(device=eparams.device, dtype=eparams.dtype).reshape(b).clamp(0.0, 1.0)
    anisotropy = (1.0 - eparams[:, 3].clamp_min(1e-6) / eparams[:, 2].clamp_min(1e-6)).clamp(0.0, 1.0)
    c2_gt = torch.cos(2.0 * eparams[:, 4])
    s2_gt = torch.sin(2.0 * eparams[:, 4])
    r_gt = torch.sqrt((eparams[:, 2] * eparams[:, 3]).clamp_min(1e-6))

    stage_losses = []
    for m in dapa_stages:
        p = m._params_raw
        s = max(int(m.imgsize), 32)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, s, device=p.device, dtype=p.dtype),
            torch.linspace(-1.0, 1.0, s, device=p.device, dtype=p.dtype),
            indexing="ij",
        )
        grid = torch.stack([xx, yy], dim=0)
        pm = _soft_ellipse_mask(p, grid, temp=temp)
        gm = _soft_ellipse_mask(eparams, grid, temp=temp)
        inter = (pm * gm).sum(dim=(1, 2))
        union = (pm + gm - pm * gm).sum(dim=(1, 2))
        mask_err = 1.0 - (inter + 1e-6) / (union + 1e-6)

        l_center = (p[:, :2] - eparams[:, :2]).square().sum(dim=1)
        if circle_only:
            l_axes = (p[:, 2] - r_gt).square()
            l_in = mask_err + param_w * (l_center + l_axes)
        else:
            l_axes = (p[:, 2:4] - eparams[:, 2:4]).square().sum(dim=1)
            c2_pr = m.predictor.last_c2_s2[:, 0]
            s2_pr = m.predictor.last_c2_s2[:, 1]
            l_angle = anisotropy * (1.0 - (c2_pr * c2_gt + s2_pr * s2_gt))
            l_in = mask_err + param_w * (l_center + l_axes + 0.5 * l_angle)

        stage_losses.append((conf * l_in).mean())
    return torch.stack(stage_losses).mean()
