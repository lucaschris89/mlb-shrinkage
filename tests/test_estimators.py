from estimators import mle_estimate, log_marginal_likelihood, eb_estimate
import numpy as np
import pytest


def test_mle_estimate_4_1():
    assert mle_estimate(4,1) == .25

def test_mle_estimate_1_0():
    assert mle_estimate(1,0) == 0

def test_lml_estimate_1():
    assert log_marginal_likelihood(2,5,np.array([10, 20]),np.array([3, 5])) == pytest.approx(-18.5317, abs = 1e-4)

def test_eb_estimate_1():
    assert eb_estimate(2,5,10,3) == pytest.approx(5/17)