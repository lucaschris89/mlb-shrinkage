import pandas as pd
import numpy as np
from sampler import run_marginal_sampler
from diagnostics import r_hat
import matplotlib.pyplot as plt



data_read = pd.read_csv('data/processed/batting_2026_model.csv')

run_list = [(1,1,1),(2,5,45),(3,300,700),(4,2000,8000)]
log_size = []
mean = []


for i in range(4):
    rng = np.random.default_rng(run_list[i][0])
    alpha_draws,beta_draws, accept_rate = run_marginal_sampler(data_read["AB_early"],data_read["H_early"],20000,.02,1.0,rng,run_list[i][1],run_list[i][2])
    size = alpha_draws + beta_draws
    average = alpha_draws / (alpha_draws + beta_draws)
    l_size = np.log(size)[2000:]
    log_size.append(l_size)
    mean.append(average[2000:])
    print(run_list[i][0],accept_rate)

print(f"r_hat-logsize: {r_hat(log_size)}")
print(f"r_hat-mean: {r_hat(mean)}")


plt.figure()
for chain in log_size:
    plt.plot(chain, alpha=0.6)
plt.xlabel("Iteration after warm-up")
plt.ylabel("log size")
plt.savefig("figures/chains_log_size.png")

plt.figure()
for chain in mean:
    plt.plot(chain, alpha=0.6)
plt.xlabel("Iteration after warm-up")
plt.ylabel("alpha/(alpha + beta)")
plt.savefig("figures/chains_mean.png")

plt.show()

