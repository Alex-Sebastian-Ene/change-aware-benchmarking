"""IRT model fit (start with 1PL/2PL) and static / adaptive item subset selection.

Core objective 3. Owners: A. Vijaykrishnan, A. Chitnis.

Multidimensional 2PL IRT: P(Y_mi = 1) = sigmoid(theta_m . alpha_i - beta_i), fitted by
L2-regularised maximum likelihood (fit_mirt, the baseline) or hierarchical Bayesian
variational inference as in tinyBenchmarks (fit_mirt_bayes).
Selectors: IRT anchors, 1D Fisher, and MIRT V-optimality (static and adaptive).
Score estimators: anchor-weighted accuracy, p-IRT and gp-IRT.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

from cabench.design import adaptive_items as adaptive_items
from cabench.design import fisher_information as fisher_information
from cabench.design import fisher_static as fisher_static
from cabench.design import infer_theta as infer_theta
from cabench.design import theta_covariance as theta_covariance
from cabench.design import voptimal_gain as voptimal_gain
from cabench.design import voptimal_static as voptimal_static


def fit_mirt(Y, n_dims=2, epochs=2000, lr=0.05, l2=1e-3, seed=0, device="cpu"):
    """Fit on a 0/1 matrix Y (models x items). NaN means no response and is skipped.

    device is a torch device, such as "mps" on a Mac.
    Returns theta (M, D), alpha (Q, D), beta (Q,) and the training loss per epoch.
    """
    Y = torch.as_tensor(Y, dtype=torch.float32, device=device)
    observed = ~torch.isnan(Y)
    Y = torch.nan_to_num(Y)
    scale = Y.numel() / observed.sum()  # exactly 1 on a complete matrix: baseline unchanged
    torch.manual_seed(seed)
    n_models, n_items = Y.shape
    # drawn on the CPU, so a seed gives the same start on every device
    theta = (torch.randn(n_models, n_dims) * 0.1).to(device).requires_grad_()
    alpha = (torch.randn(n_items, n_dims) * 0.1).to(device).requires_grad_()
    beta = torch.zeros(n_items, requires_grad=True, device=device)
    opt = torch.optim.Adam([theta, alpha, beta], lr=lr)

    history = []
    for _ in range(epochs):
        opt.zero_grad()
        logits = theta @ alpha.T - beta
        nll = scale * F.binary_cross_entropy_with_logits(logits, Y, weight=observed.float())
        reg = l2 * (theta.pow(2).mean() + alpha.pow(2).mean() + beta.pow(2).mean())
        (nll + reg).backward()
        opt.step()
        history.append(nll.item())
    theta, alpha, beta = (x.detach().cpu().numpy() for x in (theta, alpha, beta))
    return theta, alpha, beta, history


def fit_mirt_bayes(Y, n_dims=2, epochs=2000, lr=0.05, seed=0):
    """Hierarchical Bayesian MIRT fitted by variational inference (tinyBenchmarks / py-irt).

    theta_m ~ N(0, I), alpha_id ~ N(mu_d, s_d^2), beta_i ~ N(mu_b, s_b^2). The prior means
    and scales are learned with the posterior (empirical Bayes, where py-irt puts
    hyperpriors on them). q is a mean-field Gaussian; one reparameterised sample per step.
    Same return as fit_mirt: posterior means, and the negative ELBO per answer per epoch.
    """
    Y = torch.as_tensor(Y, dtype=torch.float32)
    assert not torch.isnan(Y).any(), "fit_mirt_bayes expects a complete matrix"
    torch.manual_seed(seed)
    n_models, n_items = Y.shape

    def gaussian(*shape, scale=0.1):
        mean = (torch.randn(*shape) * scale).requires_grad_()
        return mean, torch.full(shape, -2.0, requires_grad=True)  # log std

    theta, alpha, beta = gaussian(n_models, n_dims), gaussian(n_items, n_dims), gaussian(n_items)
    hyper = torch.zeros(2, n_dims + 1, requires_grad=True)  # prior mean, log std: alphas, beta
    params = [*theta, *alpha, *beta, hyper]
    opt = torch.optim.Adam(params, lr=lr)

    def kl(q, mu, log_s):
        """KL(N(m, e^log_sq) || N(mu, e^log_s)), summed."""
        m, log_sq = q
        ratio = (torch.exp(2 * log_sq) + (m - mu) ** 2) / (2 * torch.exp(2 * log_s))
        return (log_s - log_sq + ratio - 0.5).sum()

    def sample(q):
        return q[0] + torch.exp(q[1]) * torch.randn_like(q[0])

    zeros = torch.zeros(n_dims)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        logits = sample(theta) @ sample(alpha).T - sample(beta)
        nll = F.binary_cross_entropy_with_logits(logits, Y, reduction="sum")
        prior = (
            kl(theta, zeros, zeros)
            + kl(alpha, hyper[0, :-1], hyper[1, :-1])
            + kl(beta, hyper[0, -1], hyper[1, -1])
        )
        loss = (nll + prior) / Y.numel()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return theta[0].detach().numpy(), alpha[0].detach().numpy(), beta[0].detach().numpy(), history


def fit_theta(Y_obs, mask, alpha, beta, theta_prior, steps=500, lr=0.05):
    """MAP theta for new models with items frozen, using only entries where mask is set.

    The prior is a Gaussian fitted to the training thetas, so a model seen on few items
    stays near typical ones.
    """
    Y_obs = torch.as_tensor(np.nan_to_num(Y_obs), dtype=torch.float32)
    mask = torch.as_tensor(mask, dtype=torch.float32)
    alpha, beta = torch.as_tensor(alpha), torch.as_tensor(beta)
    mu = torch.as_tensor(theta_prior.mean(0))
    prior_cov = np.atleast_2d(np.cov(theta_prior.T))
    precision = torch.as_tensor(np.linalg.inv(prior_cov), dtype=torch.float32)

    theta = mu.repeat(len(Y_obs), 1).requires_grad_()
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = theta @ alpha.T - beta
        nll = (F.binary_cross_entropy_with_logits(logits, Y_obs, reduction="none") * mask).sum()
        d = theta - mu
        (nll + 0.5 * ((d @ precision) * d).sum()).backward()
        opt.step()
    return theta.detach().numpy()


def predict_proba(theta, alpha, beta):
    return expit(theta @ alpha.T - beta)


def irt_anchors(embeddings, k, seed):
    """One anchor per K-means cluster (the item nearest the centroid).

    Each anchor is weighted by its cluster's share of items. `embeddings` is usually the
    standardised [alpha, beta] of every item.
    """
    km = KMeans(n_clusters=k, random_state=seed).fit(embeddings)
    anchors, _ = pairwise_distances_argmin_min(km.cluster_centers_, embeddings)
    return anchors, np.bincount(km.labels_, minlength=k) / len(embeddings)


def anchor_estimate(Y, anchors, weights):
    return Y[:, anchors] @ weights


def pirt_estimate(Y, seen, alpha, beta, theta_train):
    """Observed answers where `seen` (bool, same shape as Y), IRT-predicted P(correct)
    elsewhere, averaged per model."""
    theta = fit_theta(Y, seen, alpha, beta, theta_prior=theta_train)
    return np.where(seen, Y, predict_proba(theta, alpha, beta)).mean(1)


def gp_weight(err_anchor, err_pirt):
    """Weight on the anchor estimate that minimises the squared error of the blend."""
    p, c = np.mean(err_pirt**2), np.mean(err_anchor * err_pirt)
    d = np.mean((err_anchor - err_pirt) ** 2)
    return float(np.clip((p - c) / d, 0, 1)) if d else 0.5


def gp_estimate(anchor, pirt, lam):
    return lam * anchor + (1 - lam) * pirt
