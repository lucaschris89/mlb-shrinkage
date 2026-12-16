import pandas as pd
from estimators import log_marginal_likelihood



data_read = pd.read_csv('data/processed/batting_2026_model.csv')
mean = .248
for size in [941,5000,50000,1000000]:
    alpha = (mean * size)
    beta = (1-mean) * size
    print(size)
    print(log_marginal_likelihood(alpha,beta,data_read["AB_early"],data_read["H_early"]))