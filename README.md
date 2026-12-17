# mlb-shrinkage

Hierarchical Bayesian model of MLB batting averages

## What this is

This project is about how much you can trust an MLB batter's early-season average. I used a beta-binomial hierarchical model, which treats each batter's true skill as a draw from a league-wide distribution. The data is 344 hitters from the 2026 season with about 81 early at-bats each on average, and I used those early at-bats to predict each batter's average over the rest of the season.

## Result

The table shows four ways of predicting each batter's rest-of-season average from his early at-bats, each scored by mean squared error (MSE).

| Method | MSE |
|---|---|
| Raw early average | 0.0036973 |
| League average | 0.0011644 |
| Empirical Bayes | 0.0011419 |
| Full Bayesian model | 0.0011432 |

The three shrinkage methods are pretty much the same, and each one reduces error by about 69% compared with the raw early average. I think they all come so close because early-season at-bats are noisy and don't give reliable information about where a batter will finish, so both models pull every batter most of the way to the league average. At the posterior median of the size parameter, true skill only varies by about .013 across batters, and a batter's first 81 at-bats get about 7% of the weight in his estimate. So the estimates rely on the league average a lot more than on the individual batter, which is why the error drops so much.

## Figures

![Shrinkage toward the league mean](figures/shrinkage.png)

Each point is a batter, with his early-season average on the x-axis and the model's estimate on the y-axis. The points turn into a flat band because the model weighs the league average so heavily that it pulls every batter toward the mean, which is about .248. The dashed line is where the points would be if the model took the early averages as is.

![Sampler comparison](figures/sampler_comparison.png)

The panels show the log of the size parameter at each iteration, with the first sampler on the left and the second on the right. The first one drifts slowly and the second one moves freely across the whole range.

## How the sampler was built

The first sampler was Metropolis-within-Gibbs. Each iteration draws every batter's skill and then takes one Metropolis step on alpha and beta, for 20,000 iterations. The problem was that the size parameter (alpha + beta) drifted slowly and never settled. I ran a step size experiment on 2,000 iterations, where a step of 0.10 gave 7.3% acceptance and ended at a size of 454, a step of 0.05 gave 15.9% and 397, and a step of 0.02 gave 49.3% and 201. So the answer depended on the step size, which wasn't going to work.

Next I tried proposing in mean and size coordinates (logit of the mean, log of the size), with the Jacobian worked out by hand. After that the size trace wandered as high as 160,000. To see whether that was a bug, I computed the log marginal likelihood at a fixed mean of .248 for different sizes. It only drops by 0.65 between a size of 941 and a size of 1,000,000, so the data says the size is large but it can't say how large.

The slow mixing was coming from the sampler itself. The batters' skills and the size parameter were constraining each other, so when they were updated in turns each one could only move a little at a time. The second sampler integrates the skills out and samples alpha and beta directly from the marginal posterior. It accepts about 47% of proposals and covers the whole range of sizes.

To check it, I ran four chains of 20,000 iterations from spread-out starting values, and R-hat was 1.002 for the log size and 1.001 for the mean. I also ran a simulation study with known alpha and beta, and the 90% intervals covered the truth in 88 to 96% of 50 simulated datasets.

## How to run it

```
pip install -r requirements.txt
python -m pytest
```

Run the tests with `python -m pytest` from the project folder so the modules are found.

The data is already in the repository, so the first two scripts can be skipped. Scripts, in order:

| Script | What it does |
|---|---|
| `data_download.py` | downloads 2026 batting data, split at April 30 (output already in `data/raw`) |
| `prepare_data.py` | merges early and rest of season, and keeps batters with 10+ early and 100+ later at-bats |
| `stage_1.py` | raw early averages, their MSE, and a plot of at-bats against average |
| `stage_2.py` | fits empirical Bayes and compares MSE for raw, empirical Bayes, and league average |
| `stage_3.py` | first sampler and its trace plots |
| `check_size_likelihood.py` | log marginal likelihood at four sizes |
| `stage_3_marginal.py` | second sampler, single chain |
| `stage_3_chains.py` | four chains and R-hat |
| `stage_3_estimates.py` | full-model estimates, MSE, size quantiles, spread and weights |
| `simulation_study.py` | coverage check on simulated data |
| `make_figures.py` | the two figures above |

## Files

| Module | What is in it |
|---|---|
| `estimators.py` | raw average, log marginal likelihood, the empirical Bayes fit, and the shrinkage estimate |
| `sampler.py` | both samplers and their target densities |
| `diagnostics.py` | R-hat |
| `simulation.py` | simulates hits from known alpha and beta |
| `tests/` | 13 tests, each checked against a value worked out separately |

## Notes

- The step size experiment on the original sampler is at commit `7c51721`, along with the code that made `trace_size_before.png` and `trace_average_before.png`.
- I wrote the code in this repository myself. The model and samplers follow Gelman et al., *Bayesian Data Analysis* (3rd edition), section 5.3 and chapter 11. I used Claude to help diagnose the slow mixing in the first sampler and come up with the marginal sampler, to review my code and help with plotting, and to typeset the derivations I worked through by hand.

## References

- Efron, B. and Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association*.
- Efron, B. and Morris, C. (1977). Stein's paradox in statistics. *Scientific American*.
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd edition. Chapters 5 and 11.
- Gelman, A. and Rubin, D. (1992). Inference from iterative simulation using multiple sequences. *Statistical Science*.
