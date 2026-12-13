from scipy.special import betaln
import numpy as np
from scipy.optimize import minimize


def mle_estimate(AB,H):
    return H/AB

#Binomial is dropped because it doesn't depend on alpha or beta
def log_marginal_likelihood(alpha,beta,AB,H):
    per_batter = betaln(alpha + H ,beta + (AB - H)) - betaln(alpha,beta)
    sum_batter = np.sum(per_batter)
    return sum_batter

def fit_empirical_bayes(AB,H):


    def objective(params):
        alpha = np.exp(params[0])
        beta = np.exp(params[1])
        return -1 * log_marginal_likelihood(alpha,beta,AB,H)

    result = minimize(objective, x0=[0.0,0.0])
    alpha = np.exp(result["x"][0])
    beta = np.exp(result["x"][1])
    return alpha,beta


def eb_estimate(alpha,beta,AB,H):
    return (alpha + H)/(alpha + beta + AB)