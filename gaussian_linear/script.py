import numpy as np
import openturns as ot
import sys
from tqdm import tqdm
import seaborn as sns

mypal = sns.color_palette("colorblind")
from func import *

# Function for the gaussian linear case


def gl_transform(arr_of_variables, beta):
    val = np.matmul(np.transpose(beta), arr_of_variables)
    return val


# Set mu, Sigma and t.
dim = 15

beta = np.ones(dim)
beta[3], beta[4], beta[13] = (3, 5, 6)
beta[1], beta[7], beta[10] = (0, 0, 0)
mean_f = np.zeros(dim)
cov_f = np.identity(dim)
cov_f[0, 1] = cov_f[1, 0] = 0.2
cov_f[1, 3] = cov_f[3, 1] = -0.15
cov_f[1, 4] = cov_f[4, 1] = 0.1
cov_f[2, 9] = cov_f[9, 2] = 0.7
cov_f[2, 4] = cov_f[4, 2] = -0.85
cov_f[2, 5] = cov_f[5, 2] = cov_f[9, 11] = cov_f[11, 9] = -0.9
cov_f[3, 7] = cov_f[7, 3] = cov_f[12, 14] = cov_f[14, 12] = 0.3
cov_f[5, 13] = cov_f[13, 5] = -0.2
cov_f[6, 9] = cov_f[9, 6] = -0.1
cov_f[10, 11] = cov_f[11, 10] = 0.8
cov_f[11, 13] = cov_f[13, 11] = -0.7

cov_f = cov_f @ cov_f.T

t = 29

# Sample data and keep the failure ones.
np.random.seed(123)
whole_data = np.random.multivariate_normal(mean_f, cov_f, 2**22)
gl_transformed_data = np.apply_along_axis(gl_transform, 1, whole_data, beta)
fail_data = whole_data[gl_transformed_data > t]
fail_tensor = torch.from_numpy(fail_data).type(torch.float32)
print("data shape :", fail_tensor.shape)

failure_proba = len(fail_data) / len(whole_data)
print("failure probability :", failure_proba)

# if theoretical values have been stored, uncomment the following commands

with open("gaussian_linear/theo_closed_sobol_gl.pkl", "rb") as f:
    theo_closed_sobol = pickle.load(f)

theo_shapleys = np.loadtxt("gaussian_linear/theo_shapleys_gl.txt")

M = 300
list_perm_300p = []
rng = np.random.default_rng(seed=123)
for m in range(M):
    perm = rng.permutation(dim)
    list_perm_300p.append(perm)

M = 600
list_perm_600p = []
rng = np.random.default_rng(seed=123)
for m in range(M):
    perm = rng.permutation(dim)
    list_perm_600p.append(perm)

# save estimations
estim_shap_nf_gl_600p = estim_shapley_nf(
    failure_points=fail_tensor,
    failure_proba=failure_proba,
    case="gl",
    param_distr_input=[mean_f, cov_f],
    M=list_perm_600p,
    J=5,
    L=5,
    P=40,
)

np.save("data/estim_shap_nf_gl_600p", estim_shap_nf_gl_600p)
