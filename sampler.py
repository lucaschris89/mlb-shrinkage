import numpy as np
from scipy.special import gammaln,logit,expit
from estimators import log_marginal_likelihood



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

def log_marginal_target(alpha, beta,AB,H):
    likelihood = log_marginal_likelihood(alpha, beta, AB, H)
    prior = np.log(alpha) + np.log(beta) - ((5 / 2) * np.log(alpha + beta))
    return likelihood + prior


def metropolis_step(alpha,beta,thetas,step_mu,step_kappa,rng):
    mu = alpha/(alpha+beta)
    kappa = alpha + beta

    proposed_mu = logit(mu) + (step_mu * rng.normal())
    proposed_kappa = np.log(kappa)  + (step_kappa * rng.normal())
    mu_new = expit(proposed_mu)
    kappa_new = np.exp(proposed_kappa)
    alpha_new = mu_new * kappa_new
    beta_new = (1-mu_new) * kappa_new
    spread = log_target(alpha_new,beta_new,thetas) - log_target(alpha,beta,thetas)
    if np.log(rng.uniform()) < spread:
        return alpha_new, beta_new, True
    else:
        return alpha, beta, False

def metropolis_step_marginal(alpha, beta, AB,H, step_mu, step_kappa, rng):
    mu = alpha / (alpha + beta)
    kappa = alpha + beta

    proposed_mu = logit(mu) + (step_mu * rng.normal())
    proposed_kappa = np.log(kappa) + (step_kappa * rng.normal())
    mu_new = expit(proposed_mu)
    kappa_new = np.exp(proposed_kappa)
    alpha_new = mu_new * kappa_new
    beta_new = (1 - mu_new) * kappa_new
    spread = log_marginal_target(alpha_new, beta_new, AB,H) - log_marginal_target(alpha, beta, AB,H)
    if np.log(rng.uniform()) < spread:
        return alpha_new, beta_new, True
    else:
        return alpha, beta, False

def run_sampler(AB,H,n_iter,step_mu,step_kappa,rng):
    N = len(AB)
    alpha_draws = np.empty(n_iter)
    beta_draws = np.empty(n_iter)
    thetas_draws = np.empty((n_iter,N))
    alpha = 1
    beta = 1
    counter = 0

    for i in range(n_iter):
        thetas = draw_thetas(alpha,beta,AB,H,rng)
        alpha, beta, was_accepted = metropolis_step(alpha,beta,thetas,step_mu,step_kappa,rng)
        counter += was_accepted
        thetas_draws[i] = thetas
        alpha_draws[i] = alpha
        beta_draws[i] = beta
    return alpha_draws, beta_draws, thetas_draws, (counter/n_iter)

def run_marginal_sampler(AB,H,n_iter,step_mu,step_kappa,rng,alpha_start,beta_start):
    alpha_draws = np.empty(n_iter)
    beta_draws = np.empty(n_iter)
    alpha = alpha_start
    beta = beta_start
    counter = 0

    for i in range(n_iter):
        alpha, beta, was_accepted = metropolis_step_marginal(alpha, beta, AB, H, step_mu, step_kappa, rng)
        counter += was_accepted
        alpha_draws[i] = alpha
        beta_draws[i] = beta
    return alpha_draws, beta_draws, (counter / n_iter)