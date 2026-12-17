from estimators import eb_estimate
from sampler import run_marginal_sampler
import numpy as np
import pandas as pd



data_read = pd.read_csv('data/processed/batting_2026_model.csv')

ab = data_read["AB_early"]
h = data_read["H_early"]



rng = np.random.default_rng(42)
alpha_draws, beta_draws, accept_rate = run_marginal_sampler(ab, h, n_iter = 50000, step_mu = 0.02,step_kappa=1.0 , rng = rng,alpha_start=1,beta_start=1 )

alpha_trim = alpha_draws[2000:]
beta_trim = beta_draws[2000:]

total = 0

for a_draw, b_draw in zip(alpha_trim, beta_trim):
    total += eb_estimate(a_draw, b_draw,ab,h)

full_estimate = total/len(alpha_trim)



avg_rest = (data_read["H_rest"] / data_read["AB_rest"])
mse = ((full_estimate - avg_rest) ** 2).mean()
print(f"MSE: {mse}")


keep_draw_size = alpha_trim + beta_trim


quantile_info = np.quantile(keep_draw_size, [0.05, 0.25, 0.5, 0.75, 0.95])
post_mean = (alpha_trim / keep_draw_size).mean()
skill_spread = np.sqrt((post_mean * (1 - post_mean)) / (quantile_info + 1))
weight = ab.mean() / (quantile_info + ab.mean())

print(f"Size quantiles: {quantile_info}")

print(f"Weight: {weight}")
print(f"skill spread: {skill_spread}")
print(f" post mean: {post_mean}")
