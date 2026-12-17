import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sampler import run_sampler, run_marginal_sampler
from estimators import eb_estimate


data_read = pd.read_csv('data/processed/batting_2026_model.csv')
ab = data_read["AB_early"].to_numpy()
h = data_read["H_early"].to_numpy()


rng = np.random.default_rng(42)
(alpha_gibbs ,
 beta_gibbs, theta_gibbs,
 accept_rate_gibbs) = run_sampler(ab,h,20000,.005,.1,rng)

size_gibbs = alpha_gibbs + beta_gibbs
average_gibbs = alpha_gibbs / (alpha_gibbs + beta_gibbs)
log_size_gibbs = np.log(size_gibbs)

rng_2 = np.random.default_rng(42)
(alpha_marginal,
 beta_marginal,
 accept_rate_marginal)\
    = run_marginal_sampler(ab,h,20000,.02,1,rng_2,1,1)

size_marginal = alpha_marginal + beta_marginal
average_marginal = alpha_marginal / (alpha_marginal + beta_marginal)
log_size_marginal = np.log(size_marginal)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
axes[0].plot(log_size_gibbs)
axes[0].set_title("Metropolis-Within-Gibbs")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("log(alpha + beta)")

axes[1].plot(log_size_marginal)
axes[1].set_title("Marginal-Metropolis")
axes[1].set_xlabel("Iteration")
fig.tight_layout()
fig.savefig("figures/sampler_comparison.png", dpi=200)


early_avg = h / ab
alpha_keep = alpha_marginal[2000:]
beta_keep = beta_marginal[2000:]
total = 0
for a_draw, b_draw in zip(alpha_keep, beta_keep):
    total += eb_estimate(a_draw, b_draw,ab,h)

full_estimate = total / len(alpha_keep)


plt.figure(figsize=(6, 6))
plt.scatter(early_avg, full_estimate, s=12)
plt.plot([0.1, 0.4], [0.1, 0.4], linestyle="--", color="gray")
plt.xlabel("Early-season average")
plt.ylabel("Full-model estimate")
plt.title("Shrinkage toward the league mean")
plt.savefig("figures/shrinkage.png", dpi=200)
plt.show()





