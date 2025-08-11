import numpy as np
from scipy.stats import gamma,norm
import scipy.stats as st
# Step 1: Generate data
def generate_data(n, d, b, sigma, Z_dist):
    V = np.hstack((np.ones((n, 1)), np.random.uniform(-1, 1, size=(n, d - 1))))  # include intercept
    Z = Z_dist.rvs(size=n)
    x = V @ b + sigma * Z
    return V, x

# Step 2: OLS estimation
def ols_estimate(V, x):
    b_hat = np.linalg.lstsq(V, x, rcond=None)[0]
    residuals = x - V @ b_hat
    sigma_hat = np.sqrt(np.sum(residuals ** 2) / (len(x) - V.shape[1]))
    return b_hat, sigma_hat

# Step 3: Compute ODA solution
def q_ODA(v0, V, b_hat, sigma_hat, cu, co):
    alpha = cu / (cu + co)              # 正确的临界分位数
    n, d = V.shape
    df = n - d                          # 自由度
    lev = float(v0 @ np.linalg.inv(V.T @ V) @ v0)  # 杠杆值
    t_q = st.t.ppf(alpha, df)            # t 分布分位数
    return float(b_hat @ v0 + t_q * sigma_hat * np.sqrt(1 + lev))
#不需要反向映射回去，因为：在generate data里面设置的x就是需求d，如果是设置y=2*x+V@gamma这样的话，就要映射回去了
# Step 4: Cost function
def mismatch_cost(q, x, cu, co):
    return cu * np.maximum(x - q, 0) + co * np.maximum(q - x, 0)

# Demo: compare ES:OLS and ODA
if __name__ == "__main__":
    n, d = 30, 5
    b_true = np.array([30, 10, 5, 5, 0])
    sigma_true = 15
    cu, co = 1.8,0.2

    # Gamma(3, 0.58) has mean=1.74, variance ≈ 1
    Z_dist = norm(loc=0,scale=1)
    V, x = generate_data(n, d, b_true, sigma_true, Z_dist)

    # OLS estimation
    b_hat, sigma_hat = ols_estimate(V, x)
    v0 = np.ones(d)  # example covariate
    q_es = b_hat @ v0
    q_oda = q_ODA(v0,V, b_hat, sigma_hat, cu, co)

    # Simulate demand under v0 for evaluation
    Z_test = Z_dist.rvs(size=1000)
    D_v0 = b_true @ v0 + sigma_true * Z_test

    cost_es = np.mean(mismatch_cost(q_es, D_v0, cu, co))
    cost_oda = np.mean(mismatch_cost(q_oda, D_v0, cu, co))

    print(f"ES:OLS cost = {cost_es:.2f}, ODA cost = {cost_oda:.2f}")
