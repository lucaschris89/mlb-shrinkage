from sampler import draw_thetas, log_target, metropolis_step
import pytest
import numpy as np




def test_draw_thetas_1():
    rng = np.random.default_rng(42)
    AB = np.full(100000,10)
    H = np.full(100000,3)
    assert draw_thetas(2,5,AB,H,rng).mean() == pytest.approx(5/17, abs = .005)

def test_log_target_1():
    thetas = np.array([.2,.3,.4])
    assert log_target(2,5, thetas) == pytest.approx(-.4509, abs = 1e-4)

def test_metropolis_step_1():
    rng = np.random.default_rng(42)
    thetas = np.array([.2,.3,.4])
    assert metropolis_step(2,5,thetas,0,rng) == (pytest.approx(2), pytest.approx(5), True)