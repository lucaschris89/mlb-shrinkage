from diagnostics import r_hat
import numpy as np
import pytest

def test_r_hat():
    l_chain = [np.array([1,2,3]),np.array([2,3,4])]
    assert r_hat(l_chain) == pytest.approx(1.0801, abs=1e-4)

