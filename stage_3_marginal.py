import pandas as pd
import numpy as np
from sampler import run_marginal_sampler
import matplotlib.pyplot as plt


data_read = pd.read_csv('data/processed/batting_2026_model.csv')




rng = np.random.default_rng(42)
alpha_draws, beta_draws, accept_rate = run_marginal_sampler(data_read["AB_early"], data_read["H_early"], n_iter = 20000, step_mu = 0.02,step_kappa=1.0 , rng = rng,alpha_start=1,beta_start=1 )
print(f"accept_rate: {accept_rate}")
print(f"last alpha: {alpha_draws[-1]}")
print(f"last beta: {beta_draws[-1]}")

size = alpha_draws + beta_draws
average = alpha_draws/(alpha_draws + beta_draws)

plt.figure()
plt.xlabel("Iteration")
plt.ylabel("alpha + beta")
plt.plot(size)
plt.savefig("figures/trace_size_marginal.png")


plt.figure()
plt.xlabel("Iteration")
plt.ylabel("alpha/(alpha + beta)")
plt.plot(average)
plt.savefig('figures/trace_average_marginal.png')


log_size = np.log(size)

plt.figure()
plt.xlabel("Iteration")
plt.ylabel("log size")
plt.plot(log_size)
plt.savefig('figures/trace_log_size_marginal.png')
plt.show()