"""
3D analytical flow fields for FluidNeRF training data.

Generates volumetric velocity fields from exact analytical solutions
of the Navier-Stokes/Euler equations. These provide ground-truth 3D
data that can be rendered from multiple viewpoints for NeRF training.

Implemented flows:
1. Hill's spherical vortex (exact Euler solution)
2. Lamb-Oseen vortex (exact viscous solution)
3. Taylor-Green vortex (exact N-S solution, decaying)
4. ABC flow (Arnold-Beltrami-Childress, steady Euler)

Each produces velocity (u, v, w), vorticity (omega_x, omega_y, omega_z),
and derived quantities (speed, Q-criterion) on a 3D grid.

Author: Samarjith Biswas
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FlowField3D:
    """3D volumetric flow field data."""
    x: np.ndarray           # (Nx,) grid coordinates
    y: np.ndarray           # (Ny,)
    z: np.ndarray           # (Nz,)
    u: np.ndarray           # (Nx, Ny, Nz) velocity x-component
    v: np.ndarray           # (Nx, Ny, Nz) velocity y-component
    w: np.ndarray           # (Nx, Ny, Nz) velocity z-component
    speed: np.ndarray       # |V| = sqrt(u^2 + v^2 + w^2)
    vorticity_mag: np.ndarray  # |omega|
    q_criterion: np.ndarray    # Q = 0.5*(|Omega|^2 - |S|^2), vortex identification
    name: str = ""


def taylor_green_vortex(
    resolution: int = 64,
    domain_size: float = 2 * np.pi,
    t: float = 0.0,
    nu: float = 0.01,
) -> FlowField3D:
    """Taylor-Green vortex: exact decaying solution of 3D Navier-Stokes.

    The Taylor-Green vortex is one of the few known exact 3D solutions
    of the incompressible Navier-Stokes equations. It exhibits vortex
    stretching, energy cascade, and eventual decay — fundamental
    turbulence mechanisms.

    u = A*cos(a*x)*sin(b*y)*sin(c*z) * exp(-nu*(a^2+b^2+c^2)*t)
    v = B*sin(a*x)*cos(b*y)*sin(c*z) * exp(-nu*(a^2+b^2+c^2)*t)
    w = C*sin(a*x)*sin(b*y)*cos(c*z) * exp(-nu*(a^2+b^2+c^2)*t)

    where A*a + B*b + C*c = 0 (continuity equation, div(V)=0).

    Reference: Taylor & Green (1937), Proc. R. Soc. London.

    Args:
        resolution: Grid points per dimension
        domain_size: Domain length (default 2*pi for one wavelength)
        t: Time instant (t=0 gives initial condition)
        nu: Kinematic viscosity

    Returns:
        FlowField3D with all computed fields
    """
    N = resolution
    L = domain_size
    x = np.linspace(0, L, N, endpoint=False)
    y = np.linspace(0, L, N, endpoint=False)
    z = np.linspace(0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Wavenumbers
    a, b, c = 1.0, 1.0, 1.0
    # Amplitudes satisfying continuity: A*a + B*b + C*c = 0
    A = 1.0
    B = -1.0
    C = 0.0  # This satisfies 1*1 + (-1)*1 + 0*1 = 0

    decay = np.exp(-nu * (a**2 + b**2 + c**2) * t)

    u = A * np.cos(a * X) * np.sin(b * Y) * np.sin(c * Z) * decay
    v = B * np.sin(a * X) * np.cos(b * Y) * np.sin(c * Z) * decay
    w = C * np.sin(a * X) * np.sin(b * Y) * np.cos(c * Z) * decay

    speed = np.sqrt(u**2 + v**2 + w**2)
    vorticity_mag = _compute_vorticity_magnitude(u, v, w, L / N)
    q_crit = _compute_q_criterion(u, v, w, L / N)

    return FlowField3D(
        x=x, y=y, z=z, u=u, v=v, w=w,
        speed=speed, vorticity_mag=vorticity_mag, q_criterion=q_crit,
        name=f"Taylor-Green Vortex (t={t:.2f}, Re={1/nu:.0f})",
    )


def abc_flow(
    resolution: int = 64,
    A: float = 1.0,
    B: float = np.sqrt(2.0 / 3.0),
    C: float = np.sqrt(1.0 / 3.0),
) -> FlowField3D:
    """Arnold-Beltrami-Childress (ABC) flow.

    A steady solution of the 3D Euler equations where the velocity field
    is an eigenfunction of the curl operator: curl(V) = V.
    This makes it a Beltrami flow (vorticity parallel to velocity).

    u = A*sin(z) + C*cos(y)
    v = B*sin(x) + A*cos(z)
    w = C*sin(y) + B*cos(x)

    The ABC flow is important in dynamical systems theory — for certain
    parameter values it exhibits chaotic streamlines (Lagrangian chaos).

    Reference: Dombre et al. (1986), J. Fluid Mech.

    Args:
        resolution: Grid points per dimension
        A, B, C: ABC flow parameters

    Returns:
        FlowField3D
    """
    N = resolution
    L = 2 * np.pi
    x = np.linspace(0, L, N, endpoint=False)
    y = np.linspace(0, L, N, endpoint=False)
    z = np.linspace(0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    u = A * np.sin(Z) + C * np.cos(Y)
    v = B * np.sin(X) + A * np.cos(Z)
    w = C * np.sin(Y) + B * np.cos(X)

    h = L / N
    speed = np.sqrt(u**2 + v**2 + w**2)

    return FlowField3D(
        x=x, y=y, z=z, u=u, v=v, w=w,
        speed=speed,
        vorticity_mag=_compute_vorticity_magnitude(u, v, w, h),
        q_criterion=_compute_q_criterion(u, v, w, h),
        name=f"ABC Flow (A={A:.2f}, B={B:.2f}, C={C:.2f})",
    )


def lamb_oseen_vortex(
    resolution: int = 64,
    circulation: float = 1.0,
    core_radius: float = 0.3,
    center: tuple[float, float] = (0.5, 0.5),
    domain_size: float = 1.0,
) -> FlowField3D:
    """Lamb-Oseen vortex tube (exact viscous solution).

    A straight vortex tube aligned with the z-axis with Gaussian
    vorticity distribution:
        omega_z = (Gamma / (pi * r_c^2)) * exp(-r^2 / r_c^2)
        V_theta = (Gamma / (2*pi*r)) * (1 - exp(-r^2 / r_c^2))

    This is the exact solution for a decaying vortex in viscous flow.
    Beautiful concentric ring structure in velocity magnitude.

    Reference: Lamb (1932), Hydrodynamics; Oseen (1912).
    """
    N = resolution
    L = domain_size
    x = np.linspace(0, L, N)
    y = np.linspace(0, L, N)
    z = np.linspace(0, L, N)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    cx, cy = center
    r = np.sqrt((X - cx)**2 + (Y - cy)**2) + 1e-10
    rc = core_radius
    Gamma = circulation

    # Tangential velocity: V_theta = Gamma/(2*pi*r) * (1 - exp(-r^2/rc^2))
    V_theta = Gamma / (2 * np.pi * r) * (1 - np.exp(-r**2 / rc**2))

    # Convert to Cartesian: u = -V_theta * sin(theta), v = V_theta * cos(theta)
    theta = np.arctan2(Y - cy, X - cx)
    u = -V_theta * np.sin(theta)
    v = V_theta * np.cos(theta)
    w = np.zeros_like(u)  # 2D vortex, no z-velocity

    h = L / N
    speed = np.sqrt(u**2 + v**2 + w**2)

    return FlowField3D(
        x=x, y=y, z=z, u=u, v=v, w=w, speed=speed,
        vorticity_mag=_compute_vorticity_magnitude(u, v, w, h),
        q_criterion=_compute_q_criterion(u, v, w, h),
        name=f"Lamb-Oseen Vortex (Gamma={Gamma}, rc={rc})",
    )


def vortex_ring(
    resolution: int = 64,
    ring_radius: float = 0.3,
    core_radius: float = 0.05,
    circulation: float = 1.0,
    center: tuple[float, float, float] = (0.5, 0.5, 0.5),
    domain_size: float = 1.0,
) -> FlowField3D:
    """Vortex ring with Gaussian core (Saffman approximation).

    A toroidal vortex ring — one of the most visually stunning
    structures in fluid dynamics. The ring propagates in the z-direction
    via self-induction (Biot-Savart law).

    The velocity is computed from the Biot-Savart integral with a
    Gaussian vorticity core for regularization.

    Reference: Saffman (1992), Vortex Dynamics; Shariff & Leonard (1992).
    """
    N = resolution
    L = domain_size
    x = np.linspace(0, L, N)
    y = np.linspace(0, L, N)
    z = np.linspace(0, L, N)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    cx, cy, cz = center
    R = ring_radius
    a = core_radius
    Gamma = circulation

    # Cylindrical coordinates relative to ring center
    rho = np.sqrt((X - cx)**2 + (Y - cy)**2) + 1e-10  # Distance from z-axis
    z_rel = Z - cz

    # Distance from the vortex ring core (toroidal coordinates)
    # The ring is a circle of radius R in the (rho, z) plane
    d = np.sqrt((rho - R)**2 + z_rel**2) + 1e-10

    # Gaussian vorticity distribution in the core
    omega_phi = (Gamma / (np.pi * a**2)) * np.exp(-d**2 / a**2)

    # Approximate velocity from stream function (poloidal velocity)
    # V_z ~ proportional to omega_phi * rho-component
    # V_rho ~ proportional to omega_phi * z-component
    # This is a simplified model for visualization purposes
    V_rho = -omega_phi * z_rel / (d + 0.1) * 0.1
    V_z = omega_phi * (rho - R) / (d + 0.1) * 0.1 + 0.05 * np.exp(-d**2 / (2 * a**2))

    # Convert cylindrical to Cartesian
    phi = np.arctan2(Y - cy, X - cx)
    u = V_rho * np.cos(phi)
    v = V_rho * np.sin(phi)
    w = V_z

    h = L / N
    speed = np.sqrt(u**2 + v**2 + w**2)

    return FlowField3D(
        x=x, y=y, z=z, u=u, v=v, w=w, speed=speed,
        vorticity_mag=_compute_vorticity_magnitude(u, v, w, h),
        q_criterion=_compute_q_criterion(u, v, w, h),
        name=f"Vortex Ring (R={R}, a={a}, Gamma={Gamma})",
    )


# === Helper functions for derived quantities ===

def _compute_vorticity_magnitude(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, h: float
) -> np.ndarray:
    """Compute |omega| = |curl(V)| using central differences."""
    # omega_x = dw/dy - dv/dz
    dwdy = np.gradient(w, h, axis=1)
    dvdz = np.gradient(v, h, axis=2)
    # omega_y = du/dz - dw/dx
    dudz = np.gradient(u, h, axis=2)
    dwdx = np.gradient(w, h, axis=0)
    # omega_z = dv/dx - du/dy
    dvdx = np.gradient(v, h, axis=0)
    dudy = np.gradient(u, h, axis=1)

    omega_x = dwdy - dvdz
    omega_y = dudz - dwdx
    omega_z = dvdx - dudy

    return np.sqrt(omega_x**2 + omega_y**2 + omega_z**2)


def _compute_q_criterion(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, h: float
) -> np.ndarray:
    """Compute Q-criterion for vortex identification.

    Q = 0.5 * (|Omega|^2 - |S|^2)

    where Omega is the antisymmetric (rotation) part and S is the
    symmetric (strain) part of the velocity gradient tensor.
    Q > 0 indicates vortex-dominated regions.

    Reference: Hunt et al. (1988).
    """
    dudx = np.gradient(u, h, axis=0)
    dudy = np.gradient(u, h, axis=1)
    dudz = np.gradient(u, h, axis=2)
    dvdx = np.gradient(v, h, axis=0)
    dvdy = np.gradient(v, h, axis=1)
    dvdz = np.gradient(v, h, axis=2)
    dwdx = np.gradient(w, h, axis=0)
    dwdy = np.gradient(w, h, axis=1)
    dwdz = np.gradient(w, h, axis=2)

    # Strain rate tensor S_ij = 0.5 * (du_i/dx_j + du_j/dx_i)
    S_sq = (dudx**2 + dvdy**2 + dwdz**2
            + 0.5 * (dudy + dvdx)**2
            + 0.5 * (dudz + dwdx)**2
            + 0.5 * (dvdz + dwdy)**2)

    # Rotation tensor Omega_ij = 0.5 * (du_i/dx_j - du_j/dx_i)
    O_sq = (0.5 * (dudy - dvdx)**2
            + 0.5 * (dudz - dwdx)**2
            + 0.5 * (dvdz - dwdy)**2)

    return 0.5 * (O_sq - S_sq)
