import numpy as np




def simulate_data(alpha,beta,AB,rng):
    thetas = rng.beta(alpha,beta,len(AB))
    h = rng.binomial(AB,thetas)
    return thetas,h

