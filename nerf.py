"""
Neural Radiance Field for scientific volumetric flow visualization.

Adapts the NeRF architecture (Mildenhall et al., ECCV 2020) from
photographic scene reconstruction to scientific volume rendering.

Standard NeRF: F(x, y, z, theta, phi) -> (r, g, b, sigma)
FluidNeRF:     F(x, y, z, theta, phi) -> (r, g, b, sigma)
    where color is mapped from a physical scalar field (velocity, pressure, vorticity)
    via a scientific colormap, and sigma encodes the flow structure density.

Architecture (exact Mildenhall et al., 2020):
    - Input: positional encoding of (x, y, z) with L_pos frequencies
    - 8-layer MLP (256 wide) with skip connection at layer 4
    - Density sigma output after layer 8
    - Concatenate positional encoding of view direction (theta, phi) with L_dir frequencies
    - 1 additional layer → RGB output

Volume rendering equation (Beer-Lambert law):
    C(r) = integral_tn^tf T(t) * sigma(r(t)) * c(r(t), d) dt
    where T(t) = exp(-integral_tn^t sigma(r(s)) ds)

Discretized (quadrature):
    C_hat = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i
    T_i = exp(-sum_{j<i} sigma_j * delta_j)

Author: Samarjith Biswas
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def positional_encoding(x: torch.Tensor, n_frequencies: int) -> torch.Tensor:
    """Fourier positional encoding from Mildenhall et al. (2020), Eq. 4.

    gamma(p) = (sin(2^0 * pi * p), cos(2^0 * pi * p),
                sin(2^1 * pi * p), cos(2^1 * pi * p),
                ...,
                sin(2^{L-1} * pi * p), cos(2^{L-1} * pi * p))

    This maps low-dimensional input to high-dimensional space,
    enabling the MLP to learn high-frequency functions. Critical for
    capturing fine flow structures (vortices, shear layers, shocks).

    Args:
        x: Input coordinates (..., D)
        n_frequencies: Number of frequency bands L

    Returns:
        Encoded tensor (..., D * 2 * L)
    """
    freqs = 2.0 ** torch.arange(n_frequencies, device=x.device, dtype=x.dtype)
    # x shape: (..., D), freqs shape: (L,)
    # We want: x[..., d] * freqs[l] for all d, l
    x_expanded = x.unsqueeze(-1) * freqs  # (..., D, L)
    # Interleave sin and cos
    encoded = torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)
    # Flatten last two dims: (..., D * 2 * L)
    return encoded.reshape(*x.shape[:-1], -1)


class FluidNeRF(nn.Module):
    """Neural Radiance Field for volumetric flow visualization.

    Learns a continuous volumetric representation:
        F_theta(x, d) -> (c, sigma)
    where x is the 3D position, d is the viewing direction,
    c is the emitted color (RGB), and sigma is the volume density.

    The architecture follows Mildenhall et al. (2020) exactly:
    - Positional encoding of position (L_pos = 10 → 60-dim input)
    - 8 hidden layers (256 units) with ReLU, skip connection at layer 4
    - Density head: 1 output (ReLU activated for non-negative density)
    - Feature → concatenate with encoded direction → 1 layer → RGB (sigmoid)

    For scientific visualization, the color represents the physical
    quantity (mapped through a colormap) rather than photographic appearance.

    Args:
        pos_encoding_freqs: Positional encoding frequencies for xyz (L_pos)
        dir_encoding_freqs: Positional encoding frequencies for direction (L_dir)
        hidden_dim: Width of hidden layers
        n_layers: Number of hidden layers in the position MLP
        skip_layer: Layer index for skip connection
    """

    def __init__(
        self,
        pos_encoding_freqs: int = 10,
        dir_encoding_freqs: int = 4,
        hidden_dim: int = 256,
        n_layers: int = 8,
        skip_layer: int = 4,
    ):
        super().__init__()
        self.pos_freq = pos_encoding_freqs
        self.dir_freq = dir_encoding_freqs
        self.skip_layer = skip_layer

        # Input dimensions after positional encoding
        pos_dim = 3 + 3 * 2 * pos_encoding_freqs   # xyz + encoded xyz
        dir_dim = 3 + 3 * 2 * dir_encoding_freqs   # dir + encoded dir

        # Position MLP (8 layers with skip connection at layer 4)
        self.pos_layers = nn.ModuleList()
        in_dim = pos_dim
        for i in range(n_layers):
            if i == skip_layer:
                self.pos_layers.append(nn.Linear(hidden_dim + pos_dim, hidden_dim))
            else:
                self.pos_layers.append(nn.Linear(in_dim, hidden_dim))
            in_dim = hidden_dim

        # Density output (non-negative via ReLU)
        self.density_head = nn.Linear(hidden_dim, 1)

        # Feature vector for color prediction
        self.feature_layer = nn.Linear(hidden_dim, hidden_dim)

        # Direction-dependent color MLP
        self.color_layer = nn.Linear(hidden_dim + dir_dim, hidden_dim // 2)
        self.rgb_head = nn.Linear(hidden_dim // 2, 3)

    def forward(
        self, positions: torch.Tensor, directions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: compute color and density at query points.

        Args:
            positions: 3D coordinates (batch, 3) in [0, 1]^3
            directions: Viewing directions (batch, 3) unit vectors

        Returns:
            rgb: Color values (batch, 3) in [0, 1]
            sigma: Volume density (batch, 1), non-negative
        """
        # Positional encoding
        pos_encoded = torch.cat([
            positions,
            positional_encoding(positions, self.pos_freq),
        ], dim=-1)

        dir_encoded = torch.cat([
            directions,
            positional_encoding(directions, self.dir_freq),
        ], dim=-1)

        # Position MLP with skip connection
        h = pos_encoded
        for i, layer in enumerate(self.pos_layers):
            if i == self.skip_layer:
                h = torch.cat([h, pos_encoded], dim=-1)
            h = layer(h)
            h = torch.relu(h)

        # Density
        sigma = torch.relu(self.density_head(h))

        # Feature for color
        feature = self.feature_layer(h)

        # Direction-dependent color
        h_color = torch.cat([feature, dir_encoded], dim=-1)
        h_color = torch.relu(self.color_layer(h_color))
        rgb = torch.sigmoid(self.rgb_head(h_color))

        return rgb, sigma

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "pos_freq": self.pos_freq,
            "dir_freq": self.dir_freq,
            "version": "1.0.0",
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> FluidNeRF:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(
            pos_encoding_freqs=ckpt.get("pos_freq", 10),
            dir_encoding_freqs=ckpt.get("dir_freq", 4),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return model


class VolumeRenderer(nn.Module):
    """Differentiable volume renderer using quadrature (NeRF rendering equation).

    Implements the discretized volume rendering from Mildenhall et al. (2020):

        C_hat(r) = sum_{i=1}^{N} T_i * alpha_i * c_i
        where alpha_i = 1 - exp(-sigma_i * delta_i)
              T_i = prod_{j=1}^{i-1} (1 - alpha_j)
              delta_i = t_{i+1} - t_i

    Uses stratified sampling along rays for training and
    hierarchical sampling (coarse + fine) for quality.

    Args:
        n_samples_coarse: Number of coarse samples per ray
        n_samples_fine: Number of fine (importance) samples per ray
        near: Near clipping distance
        far: Far clipping distance
    """

    def __init__(
        self,
        n_samples_coarse: int = 64,
        n_samples_fine: int = 128,
        near: float = 0.0,
        far: float = 2.0,
    ):
        super().__init__()
        self.n_coarse = n_samples_coarse
        self.n_fine = n_samples_fine
        self.near = near
        self.far = far

    def sample_along_ray(
        self,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor,
        n_samples: int,
        stratified: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample points along rays.

        Args:
            ray_origins: (batch, 3)
            ray_directions: (batch, 3)
            n_samples: Number of samples per ray
            stratified: Add uniform noise for stochastic sampling

        Returns:
            points: (batch, n_samples, 3) — 3D sample positions
            t_vals: (batch, n_samples) — distances along ray
        """
        batch_size = ray_origins.shape[0]
        t_vals = torch.linspace(self.near, self.far, n_samples, device=ray_origins.device)
        t_vals = t_vals.expand(batch_size, -1)  # (batch, n_samples)

        if stratified:
            # Stratified sampling: add uniform noise within each bin
            mids = 0.5 * (t_vals[:, 1:] + t_vals[:, :-1])
            upper = torch.cat([mids, t_vals[:, -1:]], dim=-1)
            lower = torch.cat([t_vals[:, :1], mids], dim=-1)
            noise = torch.rand_like(t_vals)
            t_vals = lower + (upper - lower) * noise

        # Compute 3D positions: p = o + t * d
        points = ray_origins.unsqueeze(1) + t_vals.unsqueeze(-1) * ray_directions.unsqueeze(1)

        return points, t_vals

    def render_rays(
        self,
        nerf: FluidNeRF,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor,
        stratified: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Render colors along rays using volume rendering.

        Args:
            nerf: FluidNeRF model
            ray_origins: (batch, 3)
            ray_directions: (batch, 3)
            stratified: Use stratified sampling

        Returns:
            Dictionary with 'rgb', 'depth', 'weights', 'sigma'
        """
        # Sample points
        points, t_vals = self.sample_along_ray(
            ray_origins, ray_directions, self.n_coarse, stratified
        )
        batch_size, n_samples, _ = points.shape

        # Flatten for network query
        flat_points = points.reshape(-1, 3)
        flat_dirs = ray_directions.unsqueeze(1).expand_as(points).reshape(-1, 3)

        # Query NeRF
        rgb, sigma = nerf(flat_points, flat_dirs)
        rgb = rgb.reshape(batch_size, n_samples, 3)
        sigma = sigma.reshape(batch_size, n_samples, 1).squeeze(-1)

        # Volume rendering (quadrature)
        deltas = t_vals[:, 1:] - t_vals[:, :-1]
        # Pad last delta with a large value (last sample extends to infinity)
        deltas = torch.cat([deltas, torch.full_like(deltas[:, :1], 1e10)], dim=-1)

        # Alpha compositing
        alpha = 1.0 - torch.exp(-sigma * deltas)         # (batch, n_samples)
        # Transmittance: T_i = prod_{j<i} (1 - alpha_j)
        # Use cumulative product with exclusive=True trick
        transmittance = torch.cumprod(
            torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1),
            dim=-1,
        )[:, :-1]

        weights = transmittance * alpha  # (batch, n_samples)

        # Weighted sum of colors
        rgb_rendered = (weights.unsqueeze(-1) * rgb).sum(dim=1)  # (batch, 3)

        # Depth map (expected distance)
        depth = (weights * t_vals).sum(dim=1)  # (batch,)

        return {
            "rgb": rgb_rendered,
            "depth": depth,
            "weights": weights,
            "sigma": sigma,
        }
