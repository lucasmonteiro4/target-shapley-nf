import numpy as np
import openturns as ot
import sys
from tqdm import tqdm
import seaborn as sns

mypal = sns.color_palette("colorblind")
from func import *


def lb2kg(x):
    return 0.4535924 * x


def kg2lb(x):
    return 2.204622 * x


def ft2m(x):
    return 0.3047995 * x


def m2ft(x):
    return 3.28083 * x


dim = 10

distr_delta = ot.LogNormal(2.19, 0.517)
distr_sigma = ot.TruncatedDistribution(
    ot.LogNormal(3.31, 0.294), 3 / 0.6, ot.TruncatedDistribution.LOWER
)
distr_h = ot.LogNormal(8.48, 0.063)
distr_rho_p = ot.LogNormal(-0.592, 0.219)
distr_m_l = ot.TruncatedDistribution(
    ot.Normal(1.18, 0.377), 0, ot.TruncatedDistribution.LOWER
)
distr_m_d = ot.Normal(0.19, 0.047)
distr_S_t = ot.TruncatedDistribution(
    ot.Normal(0.049, 0.011), 0, ot.TruncatedDistribution.LOWER
)
distr_U = 6.9 * ot.LogNormal(1.0174, 0.5569)
distr_tan_phi = ot.TruncatedDistribution(
    ot.Normal(0.38, 0.186), 0, ot.TruncatedDistribution.LOWER
)
distr_P = ot.TruncatedDistribution(
    ot.LogNormal(-2.19, 0.64), 1, ot.TruncatedDistribution.UPPER
)

corr_matrix = ot.CorrelationMatrix(dim)
corr_matrix[5, 7] = -0.8

Copule_normale = ot.NormalCopula(corr_matrix)
input_distr = ot.ComposedDistribution(
    [
        distr_delta,
        distr_sigma,
        distr_h,
        distr_rho_p,
        distr_m_l,
        distr_m_d,
        distr_S_t,
        distr_U,
        distr_tan_phi,
        distr_P,
    ],
    Copule_normale,
)


def phi(x, input_distr=input_distr):
    if input_distr.computePDF(x) == 0:
        return 0

    delta, sigma, h, rho_p, m_l, m_d, S_t, U, tan_phi, P = x

    if delta <= 0:
        return 0
    if h <= 0:
        return 0
    if rho_p <= 0:
        return 0
    if S_t >= 1:
        return 0
    if U <= 0:
        return 0
    if P <= 0:
        return 0

    w_0 = 4.8 / 4.8824 * 1 / (1 + np.exp((15 - delta) / 3.5))
    w_0 = kg2lb(w_0) * 0.09290272

    delta = m2ft(delta / 100)
    sigma = 1 / m2ft(0.01 / sigma)
    rho_p = kg2lb(rho_p) * 28.3167
    h = 4184 * h / 1055.87 * 0.4235924
    U = m2ft(U * 10**3) / 60

    Gamma_max = sigma ** (3 / 2) / (495 + 0.0594 * sigma ** (3 / 2))
    beta_op = 3.348 * sigma ** (-0.8189)
    A = 133 * sigma ** (-0.7913)
    theta_star = (301.4 - 305.87 * (m_l - m_d) + 2260 * m_d) / m_l / 2260
    theta = min(1, max(theta_star, 0))
    mu_m = np.exp(-7.3 * P * m_d - (7.3 * theta + 2.13) * (1 - P) * m_l)
    mu_S = min(0.174 * S_t ** (-0.19), 1)
    C = 7.47 * np.exp(-0.133 * sigma ** (0.55))
    B = 0.02526 * sigma ** (0.54)
    E = 0.715 * np.exp(-3.59 * 10 ** (-4) * sigma)
    w_n = w_0 * (1 - S_t)
    rho_b = w_0 / delta
    epsilon = np.exp(-138 / sigma)
    Q_ig = 130.87 + 1054.43 * m_d
    beta = rho_b / rho_p
    Gamma = Gamma_max * (beta / beta_op) ** A * np.exp(A * (1 - beta / beta_op))

    in_exp = (0.792 + 0.681 * sigma ** (0.5)) * (beta + 0.1)
    in_exp = min(in_exp, 709.78)

    ksi = np.exp(in_exp) / (192 + 0.2595 * sigma)
    phi_W = C * U**B * (beta / beta_op) ** (-E)
    phi_S = 5.275 * beta ** (-0.3) * tan_phi**2
    I_R = Gamma * w_n * h * mu_m * mu_S

    return ft2m((I_R * ksi * (1 + phi_W + phi_S)) / (rho_b * epsilon * Q_ig)) * 100 / 60


phi_list = lambda x: [phi(x)]
ot_phi = ot.PythonFunction(dim, 1, phi_list)

t = 60


N_ce = 10**5
p = 0.25

Pr_SG, samples_SG, aux_distr_SG, N_tot_SG = CEIS_SG(N_ce, p, phi, t, input_distr)
print(f"Failure probability with CE-SG : {Pr_SG}")

fail_tensor = torch.from_numpy(
    np.loadtxt("fire_spread/fail_data_fire_spread.txt")
).type(torch.float32)
print("failing data shape :", fail_tensor.shape)
theo_shapleys = np.load("fire_spread/ref_values_fire_spread.npz")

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

estim_shap_nf_fs_300p = estim_shapley_nf(
    failure_points=fail_tensor,
    failure_proba=Pr_SG,
    case="fs",
    param_distr_input=[input_distr],
    M=list_perm_300p,
    J=5,
    L=5,
    P=40,
)

np.save("data/estim_shap_nf_fs_300p", estim_shap_nf_fs_300p)


estim_shap_nf_fs_600p = estim_shapley_nf(
    failure_points=fail_tensor,
    failure_proba=Pr_SG,
    case="fs",
    param_distr_input=[input_distr],
    M=list_perm_600p,
    J=5,
    L=5,
    P=40,
)

np.save("data/estim_shap_nf_fs_600p", estim_shap_nf_fs_600p)
