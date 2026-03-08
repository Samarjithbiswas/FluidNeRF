"""Tests for FluidNeRF. Author: Samarjith Biswas"""
import pytest, numpy as np
from fluidnerf.physics.flow_fields import taylor_green_vortex, abc_flow, lamb_oseen_vortex, vortex_ring

class TestTaylorGreen:
    def test_shape(self):
        f = taylor_green_vortex(resolution=32)
        assert f.u.shape == (32, 32, 32)

    def test_divergence_free(self):
        f = taylor_green_vortex(resolution=32)
        h = f.x[1] - f.x[0]
        div = np.gradient(f.u, h, axis=0) + np.gradient(f.v, h, axis=1) + np.gradient(f.w, h, axis=2)
        assert np.abs(div).max() < 0.5

    def test_decays(self):
        f0 = taylor_green_vortex(16, t=0, nu=0.1)
        f1 = taylor_green_vortex(16, t=5, nu=0.1)
        assert f1.speed.max() < f0.speed.max()

class TestABC:
    def test_shape(self):
        f = abc_flow(resolution=24)
        assert f.u.shape == (24, 24, 24)

    def test_beltrami(self):
        f = abc_flow(32, A=1.0, B=1.0, C=1.0)
        ratio = f.vorticity_mag / (f.speed + 1e-10)
        assert np.abs(ratio.mean() - 1.0) < 0.2

class TestLambOseen:
    def test_zero_axial(self):
        f = lamb_oseen_vortex(32)
        assert np.allclose(f.w, 0.0)

class TestVortexRing:
    def test_nonzero(self):
        f = vortex_ring(32)
        assert f.speed.max() > 0
