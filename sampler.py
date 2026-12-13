import numpy as np
from scipy.special import gammaln



def draw_thetas(alpha,beta,AB,H,rng):
    return rng.beta(alpha + H,beta + AB - H)


def log_target(alpha, beta, thetas):
    N = len(thetas)
    beta_density = N * (gammaln(alpha + beta) - gammaln(alpha) - gammaln(beta))
    skill_1 = (alpha - 1) * np.sum(np.log(thetas))
    skill_2 = (beta - 1) * np.sum(np.log(1 - thetas))
    prior = np.log(alpha) + np.log(beta) - ((5/2)* np.log(alpha + beta))
    total = beta_density + skill_1 + skill_2 + prior
    return total

def metropolis_step(alpha,beta,thetas,step_size,rng):
    proposed_log_a = np.log(alpha) + (step_size * rng.normal())
    proposed_log_b = np.log(beta)  + (step_size * rng.normal())
    alpha_new = np.exp(proposed_log_a)
    beta_new = np.exp(proposed_log_b)
    spread = log_target(alpha_new,beta_new,thetas) - log_target(alpha,beta,thetas)
    if np.log(rng.uniform()) < spread:
        return alpha_new, beta_new, True
    else:
        return alpha, beta, False

def run_sampler(AB,H,n_iter,step_size,rng):
    N = len(AB)
    alpha_draws = np.empty(n_iter)
    beta_draws = np.empty(n_iter)
    thetas_draws = np.empty((n_iter,N))
    alpha = 1
    beta = 1
    counter = 0

    for i in range(n_iter):
        thetas = draw_thetas(alpha,beta,AB,H,rng)
        alpha, beta, was_accepted = metropolis_step(alpha,beta,thetas,step_size,rng)
        counter += was_accepted
        thetas_draws[i] = thetas
        alpha_draws[i] = alpha
        beta_draws[i] = beta
    return alpha_draws, beta_draws, thetas_draws, (counter/n_iter) 

