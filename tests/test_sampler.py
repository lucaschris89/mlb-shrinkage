from sampler import draw_thetas, log_target, metropolis_step, log_marginal_target, metropolis_step_marginal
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
    assert metropolis_step(2,5,thetas,0,0,rng) == (pytest.approx(2), pytest.approx(5), True)

def test_metropolis_step_2():
    rng = np.random.default_rng(42)
    thetas = np.array([.2,.3,.4])
    alpha = 2
    beta = 5
    counter = 0
    for i in range(50):
        alpha,beta,accepted = metropolis_step(alpha,beta,thetas,0,0.5,rng)
        counter += accepted
    assert counter > 0
    assert alpha/(alpha + beta) == pytest.approx(2/7)

def test_metropolis_step_3():
    rng = np.random.default_rng(42)
    thetas = np.array([.2, .3, .4])
    alpha_new, beta_new, accepted = metropolis_step(2, 5, thetas, .5, 0, rng)
    assert alpha_new +beta_new == pytest.approx(7)

def test_log_marginal_target_1():
    rng = np.random.default_rng(42)
    AB = np.array([10,20])
    H = np.array([3,5])
    assert log_marginal_target(2,5,AB,H) == pytest.approx(-21.0939, abs = 1e-4)

def test_metropolis_step_marginal_1():
    rng = np.random.default_rng(42)
    AB = np.array([10,20])
    H = np.array([3,5])
    assert metropolis_step_marginal(2,5,AB,H,0,0,rng) == (pytest.approx(2), pytest.approx(5), True)