import numpy as np
import pandas as pd
from sampler import run_marginal_sampler
from simulation import simulate_data


data_read = pd.read_csv('data/processed/batting_2026_model.csv')

ab = data_read["AB_early"].to_numpy()


truths = [(233,708),(50,150)]
for truth in truths:

    alpha_true = truth[0]
    beta_true = truth[1]
    size_true = alpha_true + beta_true
    mean_true = alpha_true / (alpha_true + beta_true)

    n_rep = 50
    true_mean_count = 0
    true_size_count = 0
    for rep in range(n_rep):
        rng = np.random.default_rng(rep)
        thetas, h = simulate_data(alpha_true,beta_true,ab,rng)

        alpha_draws, beta_draws, accept_rate = run_marginal_sampler(ab,h,10000,.02,1,rng,1,1)

        alpha_trim = alpha_draws[2000:]
        beta_trim = beta_draws[2000:]

        size_array = alpha_trim + beta_trim
        mean_array = alpha_trim/(alpha_trim + beta_trim)

        low_size , high_size = np.quantile(size_array,[.05,.95])
        low_mean , high_mean = np.quantile(mean_array,[.05,.95])
        if size_true >= low_size and size_true <= high_size:
            true_size_count += 1
        if mean_true >= low_mean and mean_true <= high_mean:
            true_mean_count += 1


    print(f"True size count: {true_size_count}, iterations: {n_rep}, size: {size_true}")
    print(f"True mean count: {true_mean_count}, iterations: {n_rep}, size: {size_true}")
