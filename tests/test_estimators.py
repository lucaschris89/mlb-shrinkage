from estimators import mle_estimate

def test_mle_estimate_4_1():
    assert mle_estimate(4,1) == .25

def test_mle_estimate_1_0():
    assert mle_estimate(1,0) == 0