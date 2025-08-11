import numpy as np
from scipy.stats import gamma,norm

def generate_data(n,d,b,sigma,Z_dist):
    V=np.hstack((np.ones((n,1)),np.random.uniform(-1,1,size=(n,d-1))))
    Z=Z_dist.rvs(size=n)
    x=V@b+sigma*Z
    return V,x

# Step 2: OLS estimation
def ols_estimate(V, x):
    b_hat = np.linalg.lstsq(V, x, rcond=None)[0]
    residuals = x - V @ b_hat
    sigma_hat = np.sqrt(np.sum(residuals ** 2) / (len(x) - V.shape[1]))
    return b_hat, sigma_hat









