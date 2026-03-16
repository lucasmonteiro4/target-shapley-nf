# Author : Lucas Monteiro
# Description : Functions and estimators associated to the paper : link
# Remarks :

# ---------------------------------- Packages' importation ----------------------------------

import math
import scipy
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import torch
import normflows as nf
import itertools
from scipy.stats import multivariate_normal, median_abs_deviation, gaussian_kde, norm
from scipy import stats
from sklearn.preprocessing import normalize
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
import time
import random
import datetime
import pickle
from sklearn.neighbors import NearestNeighbors
import openturns as ot
from scipy.special import binom
import sys


# ---------------- Function to obtain powerset of a set {1,2,3} for instance ----------------------------------------------------------------------


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


# ---------------- Function to estimate the theoretical target Shapley effects ---------------------------------------------------------------------


def compute_theoretical_values(t, beta, mean_f, cov_f, N_sample=10**5, n_rep=10):
    """
    For the Gaussian Linear case
    """

    Phi = lambda x: norm.cdf(x)

    dim = len(beta)
    shap_theo = np.zeros((n_rep, dim))
    failure_prob = 1 - Phi((t - np.sum(mean_f * beta)) / np.sqrt(beta.T @ cov_f @ beta))
    var_tot = failure_prob * (1 - failure_prob)

    for n in range(n_rep):
        X = np.random.multivariate_normal(mean_f, cov_f, size=N_sample)

        closed_Sobol = {}
        subsets = powerset(range(dim))
        for u in subsets:
            if len(u) == 0:
                closed_Sobol[u] = 0
            elif len(u) == dim:
                closed_Sobol[u] = 1
                for i in range(len(u)):
                    shap_theo[n, u[i]] += 1 - closed_Sobol[tuple(np.delete(u, i))]
            else:
                u_arr = np.array(u)
                com_u = np.delete(np.arange(dim), u)

                if (beta[com_u] == 0).all() == True:
                    closed_Sobol[u] = 1
                else:
                    cov_matrix_u = cov_f[u_arr][:, u_arr]
                    inv_cov_matrix_u = np.linalg.inv(cov_matrix_u)
                    cov_matrix_com_u = cov_f[com_u][:, com_u]
                    cross_cov_matrix = cov_f[com_u][:, u_arr]

                    cond_cov_matrix = (
                        cov_matrix_com_u
                        - cross_cov_matrix @ inv_cov_matrix_u @ cross_cov_matrix.T
                    )
                    cond_mean = (
                        mean_f[com_u]
                        + (
                            cross_cov_matrix
                            @ inv_cov_matrix_u
                            @ ((X[:, u_arr] - mean_f[u_arr]).T)
                        ).T
                    )
                    Y = Phi(
                        (
                            t
                            - np.sum(beta[u_arr] * X[:, u_arr], axis=1)
                            - np.sum(beta[com_u] * cond_mean, axis=1)
                        )
                        / np.sqrt(beta[com_u].T @ cond_cov_matrix @ beta[com_u])
                    )

                    closed_Sobol[u] = np.var(Y) / var_tot

                if len(u) == 1:
                    shap_theo[n, u[0]] += closed_Sobol[u]

                else:
                    for i in range(len(u)):
                        shap_theo[n, u[i]] += (
                            1
                            / binom(dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                        )

    return (
        np.mean(shap_theo / dim, axis=0),
        np.std(shap_theo / dim, axis=0),
        closed_Sobol,
    )


# ---------------- Function to extract the appropriate density for group u, from multivariate normal ------------------------------------------------------


def marg_normal_u(u, mean, cov, dim):
    """
    To extract the appropriate density for group u, from multivariate normal
    We extract parameters of interest for u : mu, Sigma
    since all marginals of a multivariate gaussian are gaussian

    -> we construct B_u = [I_{dim u}  :  0_{dim u * (d - dim u)}]
    see https://stats.stackexchange.com/questions/485821/marginalizing-multivariate-gaussian-distribution
    """
    B_u = np.zeros((len(u), dim))
    for i in range(len(u)):
        B_u[i, u[i]] = 1

    mean_u = B_u @ mean
    cov_u = B_u @ cov @ B_u.T

    return mean_u, cov_u


# ---------------- Set-up and class for the early stopping ------------------------------------------------------------------------------------

patience = 15  # epochs to wait after no improvement
delta = 0.02  # minimum change in the monitored metric
best_val_loss = float("inf")  # best validation loss to compare against
no_improvement_count = 0  # count of epochs with no improvement


class EarlyStopping:
    def __init__(self, patience=5, delta=0, verbose=False):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.best_loss = None
        self.no_improvement_count = 0
        self.stop_training = False

    def check_early_stop(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1
            if self.no_improvement_count >= self.patience:
                self.stop_training = True
                if self.verbose:
                    print("Stopping early as no improvement has been observed.")


# ---------------- Function to estimate the closed target Sobol index for group u with Normalizing Flows --------------------------------------------------


def estim_sobol_nf(
    set_variables,
    flow_sample,
    sob_sample,
    failure_proba,
    num_layers,
    max_iter,
    case,
    param_distr_input,
    early_stopping=True,
    provide_generator=False,
):
    """
    Estimate closed target Sobol indices with Normalizing Flows.
    Corresponds to Algorithm 1 in the paper.
    """

    dim = flow_sample.shape[1]

    early_stopping = EarlyStopping(patience=patience, delta=delta, verbose=False)
    u = set_variables

    u = list(u)
    u.sort()
    u = tuple(map(int, u))

    if len(u) == 0:
        sobol = 0
    elif len(u) == dim:
        sobol = 1
    else:
        dim_u = len(u)
        base_u = nf.distributions.base.DiagGaussian(dim_u)

        flows = []
        if dim_u == 1:
            for i in range(num_layers):
                flows.append(
                    nf.flows.MaskedAffineAutoregressive(features=1, hidden_features=32)
                )
        else:
            for i in range(num_layers):
                param_map = nf.nets.MLP([math.ceil(dim_u / 2), 32, 32, 1])
                flows.append(nf.flows.AffineCouplingBlock(param_map, scale=False))
                flows.append(nf.flows.Permute(1, mode="swap"))

        cond_u = nf.NormalizingFlow(base_u, flows)
        enable_cuda = True
        device = torch.device(
            "cuda" if torch.cuda.is_available() and enable_cuda else "cpu"
        )
        cond_u = cond_u.to(device)
        optimizer = torch.optim.Adam(cond_u.parameters())

        norm_data_u = (
            flow_sample[:, u] - torch.mean(flow_sample[:, u], 0)
        ) / torch.std(flow_sample[:, u], 0, False)
        x_train = norm_data_u.to(device)

        norm_data_u_test = (
            sob_sample[:, u] - torch.mean(flow_sample[:, u], 0)
        ) / torch.std(flow_sample[:, u], 0, False)
        x_test = norm_data_u_test.to(device)

        for it in range(max_iter):
            optimizer.zero_grad()
            loss = cond_u.forward_kld(x_train)

            if ~(torch.isnan(loss) | torch.isinf(loss)):
                loss.backward()
                optimizer.step()

            if early_stopping:
                loss_test = cond_u.forward_kld(x_test)

                early_stopping.check_early_stop(loss_test)
                if early_stopping.stop_training:
                    break

        if (
            case == "gl"
        ):  # for GL case, need to provide 2 arguments : [mean vector, covariance matrix]
            mean_f, cov_f = param_distr_input[0], param_distr_input[1]
            mean_u, cov_u = marg_normal_u(u, mean_f, cov_f, dim)
            prob_f0_u = torch.from_numpy(
                multivariate_normal.pdf(
                    sob_sample[:, u].detach().numpy(), mean=mean_u, cov=cov_u
                )
            ).to(device)
        elif (
            case == "fs"
        ):  # for fire-spread case, need to provide 1 argument : [input distribution]
            input_distr = param_distr_input[0]
            marg_u = input_distr.getMarginal(u)
            prob_f0_u = torch.from_numpy(
                marg_u.computePDF(sob_sample[:, u].detach().numpy())
                .asDataFrame()
                .to_numpy()
            )
            prob_f0_u = torch.flatten(prob_f0_u).to(device)
        else:
            raise ValueError(
                "``case`` should be one of the known use-cases (Gaussian Linear ``case='gl'``, Fire-spread ``case='fs'``, or other specified)"
            )
        # to add a new use-case : insert a new condition ``elif``,
        # and put in ``param_distr_input`` the required object to evaluate the marginal input distribution for u
        # ``prob_f0_u`` has to be obtained with ``sob_sample`` at the end

        prob_cond_u_norm = torch.exp(cond_u.log_prob(x_test)) / (
            torch.prod(torch.std(flow_sample[:, u], 0, False))
        )

        ratio = torch.div(prob_cond_u_norm, prob_f0_u)

        sobol = (
            failure_proba
            / (1 - failure_proba)
            * (torch.mean(ratio[~torch.isnan(ratio)]) - 1).cpu().detach().numpy()
        )

    if provide_generator:
        return np.round(sobol, 5), cond_u
    else:
        return np.round(sobol, 5)


# ---------------- Function to estimate the closed target Sobol index for group u with Kernel Density Est. ---------------------------------------------


def estim_sobol_kde(
    set_variables, flow_sample, sob_sample, failure_proba, case, param_distr_input
):
    dim = flow_sample.shape[1]
    u = set_variables

    u = list(u)
    u.sort()
    u = tuple(map(int, u))

    if len(u) == 0:
        sobol = 0
    elif len(u) == dim:
        sobol = 1
    else:
        dim_u = len(u)

        norm_data_u = (
            flow_sample[:, u] - torch.mean(flow_sample[:, u], 0)
        ) / torch.std(flow_sample[:, u], 0, False)
        kde_train_u = norm_data_u.detach().numpy().transpose()

        norm_data_u_test = (
            sob_sample[:, u] - torch.mean(flow_sample[:, u], 0)
        ) / torch.std(flow_sample[:, u], 0, False)
        kde_test_u = norm_data_u_test.detach().numpy().transpose()

        kde_estim = gaussian_kde(kde_train_u)
        prob_cond_u_norm = torch.from_numpy(kde_estim.pdf(kde_test_u)) / (
            torch.prod(torch.std(flow_sample[:, u], 0, False))
        )

        if (
            case == "gl"
        ):  # for GL case, need to provide 2 arguments : [mean vector, covariance matrix]
            mean_f, cov_f = param_distr_input[0], param_distr_input[1]
            mean_u, cov_u = marg_normal_u(u, mean_f, cov_f, dim)
            prob_f0_u = torch.from_numpy(
                multivariate_normal.pdf(
                    sob_sample[:, u].detach().numpy(), mean=mean_u, cov=cov_u
                )
            )
        elif (
            case == "fs"
        ):  # for fire-spread case, need to provide 1 argument : [input distribution]
            input_distr = param_distr_input[0]
            marg_u = input_distr.getMarginal(u)
            prob_f0_u = torch.from_numpy(
                marg_u.computePDF(sob_sample[:, u].detach().numpy())
                .asDataFrame()
                .to_numpy()
            )
            prob_f0_u = torch.flatten(prob_f0_u)
        else:
            raise ValueError(
                "``case`` should be one of the known use-cases (Gaussian Linear ``case='gl'``, Fire-spread ``case='fs'``, or other specified)"
            )
        # to add a new use-case : insert a new condition ``elif``,
        # and put in ``param_distr_input`` the required object to evaluate the marginal input distribution for u
        # ``prob_f0_u`` has to be obtained with ``sob_sample`` at the end

        ratio = torch.div(prob_cond_u_norm, prob_f0_u)

        sobol = (
            failure_proba
            / (1 - failure_proba)
            * (torch.mean(ratio[~torch.isnan(ratio)]) - 1).detach().numpy()
        )

    return np.round(sobol, 5)


# ---------------- Function associated to Algorithm 2 in the paper : resample and repeat estimations  -------------------------------------------------


def estim_sobol_uq(
    failure_points,
    u,
    failure_proba,
    alpha,
    J,
    case,
    param_distr_input,
    early_stopping=True,
):
    """
    Split the failure data into to blocks : one to train the NF, one to estimate the expectation $E_u$.
    Repeat J times.
    Corresponds to Algorithm 2 in the paper.
    """

    u = list(u)
    u.sort()
    u = tuple(u)

    array_sobol_uq = []
    for k in range(J):
        N = failure_points.shape[0]
        shuffle_tensor = failure_points[
            torch.randperm(failure_points.size()[0])
        ]  # shuffle the rows
        split1, split2 = torch.split(
            shuffle_tensor, [int(alpha * N), N - int(alpha * N)]
        )
        sobol = estim_sobol_nf(
            set_variables=u,
            flow_sample=split1,
            sob_sample=split2,
            failure_proba=failure_proba,
            num_layers=10,
            max_iter=300,
            case=case,
            param_distr_input=param_distr_input,
            early_stopping=True,
            provide_generator=False,
        )
        array_sobol_uq.append(sobol)

    return array_sobol_uq


# ---------------- Function associated to Algorithm 3 and 4 in the paper : estimate target Shapley effects with error ----------------------------------------


def estim_shapley_nf(
    failure_points, failure_proba, case, param_distr_input, M=300, J=5, L=5, P=40
):
    """
    Corresponds to Algorithm 3 + 4 in the paper.
    The archiecture of the NF has been set in function ``estim_sobol_uq`` to num_layers=10 and max_iter=300
    """

    dim = failure_points.shape[1]

    if isinstance(M, int) and M > 0:  # if M is a number : sample a sample
        list_permutations = []
        rng = np.random.default_rng()
        for i in range(M):
            perm = rng.permutation(dim)
            list_permutations.append(perm)
        list_perm = np.array(list_permutations)
    elif isinstance(
        M, list
    ):  # if M is a list, use this list (useful for comparison with sample permutations)
        list_perm = np.array(M)
    else:
        raise ValueError(
            "M should be either a positive integer or a list of permutations"
        )

    # Start of Algorithm 3
    M = len(list_perm)
    estim_marg_contrib = np.zeros((M, dim, L))  # corresponds to C in the Algorithm 3

    rng = np.random.default_rng()
    for m in tqdm(range(M)):
        perm = list_perm[m]
        for i in range(dim):
            if len(perm[:i]) == 0:
                prev_sobol_array = np.zeros(J)
            else:
                prev_sobol_array = new_sobol_array
            u = list(perm[: i + 1])
            u.sort()
            u = tuple(u)
            new_sobol_array = estim_sobol_uq(
                failure_points=failure_points,
                u=perm[: i + 1],
                failure_proba=failure_proba,
                alpha=0.5,
                J=J,
                case=case,
                param_distr_input=param_distr_input,
                early_stopping=True,
            )

            for l in range(L):
                prev_sobol = prev_sobol_array[np.random.randint(J)]
                new_sobol = new_sobol_array[np.random.randint(J)]
                marg_contrib = new_sobol - prev_sobol
                estim_marg_contrib[m, perm[i], l] = marg_contrib

    # Start of Algorithm 4
    estim_shap = []
    for var in range(dim):
        x = np.linspace(-1, 1, 300)

        val_path = np.zeros(M)
        comp_mixture = []
        max_print = []
        for p in range(P):
            for m in range(M):
                idx = random.randint(0, L - 1)
                val_path[m] = estim_marg_contrib[m, var, idx]
            A = stats.Normal(
                mu=np.mean(val_path), sigma=(1 / np.sqrt(M - 1)) * np.std(val_path)
            )
            comp_mixture.append(A)

        mixture_beta = stats.Mixture(comp_mixture)  # Gaussian mixture
        estim_shap.append(mixture_beta.sample(100))

    return estim_shap


# ---------------- Function to estimate closed target Sobol index for group u with PF-IS (J. Demange-Chryst) ----------------------------------------


def compute_closed_sobol_PF_IS_gd(u, Nu, X, Y, w, init_distr, aux_distr, Z):
    """
    Author : Julien Demange-Chryst

    Estimation of the closed Sobol index associated to the subset u by Pick-Freeze with importance sampling.

    Parameters
    ----------
    u : ARRAY
        Subset associated to the index to estimate.
    Nu : INT
        Size of the Pick-Freeze loop.
    X : ARRAY
        Input data, size (N,d).
    Y : ARRAY
        Output data, size (N,).
    w : ARRAY
        Importance sampling weights corresponding to the data, size (N,).
    init_distr : OPENTURNS DISTRIBUTION
        Input distribution.
    aux_distr : OPENTURNS DISTRIBUTION
        Importance sampling auxiliary distribution.
    Z : ARRAY
        Input data for which the nearest neighbour algorithm is performed, size (N,d).

    Returns
    -------
    FLOAT
        Estimated closed Sobol index associated to subset u.

    """
    N_MC, dim = X.shape

    # Computation of the marginal importance sampling weights
    f_u = lambda x: init_distr.getMarginal(u.tolist()).computePDF(x)
    g_u = lambda x: aux_distr.getMarginal(u.tolist()).computePDF(x)

    w_u = np.array(f_u(X[:, u])) / np.array(g_u(X[:, u]))
    w_u = w_u.flatten()
    w_u[w_u == 0] = np.inf

    # Nearest neighbour procedure
    indices = np.random.choice(range(N_MC), replace=True, size=Nu)
    nbrs = NearestNeighbors(n_neighbors=2, algorithm="ball_tree").fit(Z[:, u])
    _, knn_indices = nbrs.kneighbors(Z[:, u][indices])

    # Estimation of the index
    Y_knn = Y[knn_indices]
    PF = np.prod(Y_knn, axis=1) * np.prod(w[knn_indices], axis=1) / w_u[indices]

    return np.mean(PF)


# ---------------- Function to estimate target Shapley effects with IS (J. Demange-Chryst) ------------------------------------------------


def rosa_shapley_effects_gd(
    X,
    Y,
    Nu=1,
    Ni=3,
    m=10**4,
    withIS=False,
    aggregation="spr",
    type_estimator="dMC",
    standardisation=False,
    **kwargs,
):
    """
    Author : Julien Demange-Chryst

    Estimation of the target Shapley effects in the given-data framework

    Parameters
    ----------
    X : ARRAY
        Input data, size (N,d).
    Y : ARRAY
        Output data, size (N,).
    Nu : INT, optional
        Size of the outer loop. The default is 1.
    Ni : INT, optional
        Size if the inner loop. The default is 3.
    m : INT, optional
        Number of random permutations picked. The default is 10**4.
    withIS : BOOLEAN, optional
        True to use importance sampling, else False. The default is False.
    aggregation : STRING, optional
        Aggregation procedure chosen: "subset" for subset procedure, "spr" for random permutation procedure. The default is "subset".
    type_estimator : STRING, optional
        Type of estimator to use: "dMC" dor double Monte Carlo, "PF" for Pick-Freeze. The default is "dMC".
    standardisation : BOOLEAN, optional
        True to standardise the data to perform the nearest neighbour procedure, else False. The default is False.
    **kwargs : init_distr : OPENTURNS DISTRIBUTION
        Input distribution.
               aux_distr : OPENTURNS DISTRIBUTION
        Importance sampling auxiliary distribution.

    Returns
    -------
    ARRAY
        Estimated target Shapley effects, size (d,).
    estimated_mean : FLOAT
        Estimated failure probaility.

    """

    N_MC, dim = X.shape

    init_distr = None

    if len(kwargs) == 1:
        init_distr = kwargs["init_distr"]

    elif len(kwargs) == 2:
        init_distr, aux_distr = kwargs["init_distr"], kwargs["aux_distr"]

    if withIS:
        f = lambda x: init_distr.computePDF(x)
        g = lambda x: aux_distr.computePDF(x)
        w = np.array(f(X)) / np.array(g(X))
        w = w.flatten()
        estimated_mean = np.mean(Y * w)
        E_2Y = estimated_mean**2 - (np.mean((Y * w) ** 2) - estimated_mean**2) / (
            N_MC - 1
        )
        estimated_var = estimated_mean - E_2Y

        if standardisation:
            marginal_esps = np.array(aux_distr.getMean())
            marginal_vars = np.diag(np.array(aux_distr.getCovariance()))
            marginal_stds = np.sqrt(marginal_vars)
            Z = (X - marginal_esps) / marginal_stds
        else:
            Z = X

        if type_estimator == "dMC":
            get_closed_sobol = lambda u: (
                estimated_mean
                - compute_closed_sobol_MC_IS_gd(
                    u, Nu, Ni, X, Y, w, init_distr, aux_distr, Z
                )
            )
        elif type_estimator == "PF":
            get_closed_sobol = lambda u: (
                compute_closed_sobol_PF_IS_gd(u, Nu, X, Y, w, init_distr, aux_distr, Z)
                - E_2Y
            )

    else:
        estimated_mean = np.mean(Y)
        estimated_var = np.sum((Y - estimated_mean) ** 2) / (N_MC - 1)
        if standardisation:
            if init_distr == None:
                marginal_esps = np.mean(X, axis=0)
                marginal_vars = np.var(X, axis=0)
            else:
                marginal_esps = np.array(init_distr.getMean())
                marginal_vars = np.diag(np.array(init_distr.getCovariance()))
            marginal_stds = np.sqrt(marginal_vars)
            Z = (X - marginal_esps) / marginal_stds
        else:
            Z = X

        if type_estimator == "dMC":
            get_closed_sobol = lambda u: compute_closed_sobol_MC_gd(u, Nu, Ni, Z, Y)
        elif type_estimator == "PF":
            get_closed_sobol = lambda u: (
                compute_closed_sobol_PF_gd(u, Nu, Z, Y) - estimated_mean**2
            )

    shapley = np.zeros(dim)

    if aggregation == "spr":
        if isinstance(m, int) and m > 0:
            list_permutations = []
            rng = np.random.default_rng()
            for i in range(m):
                perm = rng.permutation(dim)
                list_permutations.append(perm)
            permutations = np.array(list_permutations)
            # nb_perm = math.factorial(dim)
            # m = min(m, nb_perm)
            # all_permutations = np.array(list(itertools.permutations(range(dim))))
            # if m < nb_perm:
            #     indices = np.random.choice(nb_perm, replace=True, size=m)
            #     permutations = all_permutations[indices]
            # else:
            #     permutations = all_permutations
        elif isinstance(m, list):
            permutations = np.array(m)
        else:
            raise ValueError(
                "m should be either a positive integer or a list of permutations"
            )

        for perm in permutations:
            prev = 0
            for j in range(dim):
                if j == dim - 1:
                    mean_out = estimated_var
                else:
                    P_pi_j = np.array(
                        perm[: int(np.argwhere(perm == perm[j]).flatten().item()) + 1]
                    )

                    mean_out = get_closed_sobol(P_pi_j)

                delta_s = mean_out - prev
                shapley[perm[j]] += delta_s
                prev = mean_out

        return shapley / estimated_var / len(permutations), estimated_mean

    elif aggregation == "subset":
        closed_Sobol = {}
        subsets = powerset(range(dim))

        for u in subsets:
            if len(u) == 0:
                closed_Sobol[u] = 0
            elif len(u) == dim:
                closed_Sobol[u] = estimated_var
                for i in range(len(u)):
                    shapley[u[i]] += (
                        1
                        / binom(dim - 1, len(u) - 1)
                        * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                    )
            else:
                u_arr = np.array(u)

                closed_Sobol[u] = get_closed_sobol(u_arr)

                if len(u) == 1:
                    shapley[u[0]] += (
                        1
                        / binom(dim - 1, len(u) - 1)
                        * (closed_Sobol[u] - closed_Sobol[()])
                    )

                else:
                    for i in range(len(u)):
                        shapley[u[i]] += (
                            1
                            / binom(dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                        )

        return shapley / estimated_var / dim, estimated_mean


# ---------------- Function to estimate the failure probability with Cross-Entropy (J. Demange-Chryst) ------------------------------------------------


def CEIS_SG(N, p, phi, t, distr):
    """
    Author : Julien Demange-Chryst

    Adaptive cross-entropy algorithm to compute a failure probability using a single Gaussian auxiliary distribution.

    Parameters
    ----------
    N : INT
        Number of points drawn at each step.
    p : FLOAT
        Quantile to set the new intermediate critical threshold, 0<=p0<=1.
    phi : FUNCTION
        Function to estimate the failure probability.
    t : FLOAT
        Failure threshold.
    distr : OPENTURS DISTRIBUTION
        Input distribution.

    Raises
    ------
    RuntimeError
        N*p and 1/p must be positive integers. Adjust N and p accordingly.

    Returns
    -------
    Pr : FLOAT
        Estimated failure probability.
    samples : LIST
        List containing the samples drawn at each iteration.
    aux_distr : OPENTURNS DISTRIBUTION
        Final auxiliary distribution.
    N_tot : INT
        Total number of calls to the function.

    """
    if (N * p != np.fix(N * p)) or (1 / p != np.fix(1 / p)):
        raise RuntimeError(
            "N*p and 1/p must be positive integers. Adjust N and p accordingly"
        )

    j = 0  # current iteration
    max_it = 50  # maximal number of iterations
    N_tot = 0  # number of calls to the function

    dim = distr.getDimension()

    # Initialisation
    mu_init = np.array(distr.getMean())  # np.zeros(dim)
    sigma_init = np.diag(np.diag(np.array(distr.getCovariance())))  # np.eye(dim)
    gamma_hat = np.zeros(max_it + 1)

    mu_hat = mu_init
    sigma_hat = sigma_init
    gamma_hat[0] = 0

    samples = []

    # Adaptive algorithm
    for j in range(max_it):
        # Computation if the new auxiliary distribution
        ot_mu = ot.Point(mu_hat)
        ot_sigma = ot.CovarianceMatrix(sigma_hat)
        aux_distr = ot.Normal(ot_mu, ot_sigma)
        ot_X = aux_distr.getSample(N)
        X = np.array(ot_X)

        samples.append(X)
        Y = np.apply_along_axis(phi, 1, X)
        N_tot += N

        h = np.array(aux_distr.computePDF(X))

        # Break the loop if the threshold is greater or equal to the real one
        if gamma_hat[j] >= t:
            break

        # Computation of the new threshold
        gamma_hat[j + 1] = np.minimum(t, np.nanpercentile(Y, 100 * (1 - p)))
        I = Y >= gamma_hat[j + 1]
        W = np.array(distr.computePDF(X)) / h
        W = W.flatten()

        prod = np.matmul(W[I], X[I, :])
        summ = np.sum(W[I])
        mu_hat = (prod) / summ
        Xtmp = X[I, :] - mu_hat
        Xo = (Xtmp) * np.tile(np.sqrt(W[I]), (dim, 1)).T
        sigma_hat = np.matmul(Xo.T, Xo) / np.sum(W[I]) + 1e-6 * np.eye(dim)

    lv = j
    gamma_hat = gamma_hat[: lv + 1]

    # Estimation of the failure probability
    W_final = np.array(distr.computePDF(X)) / h
    W_final = W_final.flatten()
    I_final = Y >= t
    Pr = 1 / N * sum(I_final * W_final)

    return Pr, samples, aux_distr, N_tot
