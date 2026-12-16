import numpy as np



def r_hat(l_chain):
    chains = np.array(l_chain)
    m, n = chains.shape

    chain_mean = chains.mean(axis=1)
    chain_var = chains.var(axis=1,ddof=1)

    w = chain_var.mean()
    b = n * chain_mean.var(ddof=1)
    v = ((n-1)/n) * w + (b/n)
    return np.sqrt(v/w)
