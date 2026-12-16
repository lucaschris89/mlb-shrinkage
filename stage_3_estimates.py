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
print(full_estimate[:5])


avg_rest = (data_read["H_rest"] / data_read["AB_rest"])
mse = ((full_estimate - avg_rest) ** 2).mean()
print(f"MSE: {mse}")


keep_draw_size = alpha_trim + beta_trim
print(f".05: {np.quantile(keep_draw_size, 0.05)}")
print(f".25: {np.quantile(keep_draw_size, 0.25)}")
print(f".50: {np.quantile(keep_draw_size, 0.5)}")
print(f".75: {np.quantile(keep_draw_size, 0.75)}")
print(f".95: {np.quantile(keep_draw_size, 0.95)}")