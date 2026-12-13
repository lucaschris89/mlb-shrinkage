import pandas as pd
import matplotlib.pyplot as plt
from estimators import mle_estimate, fit_empirical_bayes, eb_estimate


data_read = pd.read_csv('data/processed/batting_2026_model.csv')

data_read["avg_early"] = mle_estimate(data_read["AB_early"],data_read["H_early"])
data_read["avg_rest"] = mle_estimate(data_read["AB_rest"],data_read["H_rest"])


mse_mle = ((data_read["avg_early"] - data_read["avg_rest"]) ** 2).mean()
print(f"mse_mle: {mse_mle}")


alpha, beta = fit_empirical_bayes(data_read["AB_early"],data_read["H_early"])
print(f"alpha: {alpha}")
print(f"beta: {beta}")
print(f"league avg: {alpha/(alpha+beta)}")
print(f"prior sample size (alpha + beta): {alpha+beta}")


data_read["avg_eb"] = eb_estimate(alpha,beta,data_read["AB_early"],data_read["H_early"])
mse_eb = ((data_read["avg_eb"] - data_read["avg_rest"]) ** 2).mean()
print(f"mse_eb: {mse_eb}")

mse_league = (((alpha/(alpha+beta)) - data_read["avg_rest"]) ** 2).mean()
print(f"mse_league: {mse_league}")