from simulation import simulate_data
import numpy as np
import pytest

def test_simulate_data_1():
    rng = np.random.default_rng(42)
    AB = np.full(100000,100)
    thetas,h = simulate_data(2,5,AB,rng)
    assert h.sum() / AB.sum() == pytest.approx(2/7,abs=.005)