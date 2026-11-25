import pandas as pd
import matplotlib.pyplot as plt

data_read = pd.read_csv('data/processed/batting_2026_model.csv')

def mle_estimate(AB,H):
    return H/AB


data_read["avg_early"] = mle_estimate(data_read["AB_early"],data_read["H_early"])
data_read["avg_rest"] = mle_estimate(data_read["AB_rest"],data_read["H_rest"])

print(data_read.head())
print(data_read["avg_early"].describe())
print(data_read["avg_rest"].describe())

mse = ((data_read["avg_early"] - data_read["avg_rest"]) ** 2).mean()
print(mse)


plt.scatter(data_read["AB_early"], data_read["avg_early"])
plt.xlabel("At-Bat early season")
plt.ylabel("Average early season")
plt.title("Early season AB vs Average")
plt.savefig("figures/early_ab_vs_average.png")