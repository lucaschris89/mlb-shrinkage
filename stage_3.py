import pandas as pd
import numpy as np
from sampler import run_sampler


data_read = pd.read_csv('data/processed/batting_2026_model.csv')

rng = np.random.default_rng(42)
alpha_draws, beta_draws, thetas_draws, accept_rate = run_sampler(data_read["AB_early"], data_read["H_early"], n_iter = 2000, step_size=.1, rng = rng )
print(f"accept_rate: {accept_rate}")
print(f"last alpha: {alpha_draws[-1]}")
print(f"last beta: {beta_draws[-1]}")
