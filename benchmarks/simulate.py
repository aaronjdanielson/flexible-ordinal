"""Known-probability simulation: which heads recover which conditional shapes.

Every scenario defines the true category distribution p(. | x) in closed form,
so a fitted head is scored by its expected Kullback-Leibler divergence from the
truth on a large test sample,

    excess = mean_i sum_k p_k(x_i) [log p_k(x_i) - log q_k(x_i)],

which is the test NLL minus the irreducible entropy. Zero is perfect recovery.
Unlike real-data NLL, it integrates out the noise of the test labels. It does
not separate the sources of error: the excess of any one fit combines the
approximation error of a head's structural assumption with estimation,
regularization, and optimization error. Comparing sample sizes suggests which
dominates (approximation error is the part that does not shrink with n), but
a single fit cannot attribute its excess.

Scenarios span the shapes ordinal outcomes take in practice: the home ground of
each implemented head (proportional odds, location-scale cumulative,
continuation ratio, adjacent category, log-concave, interlacing), shapes that fall wholly
or partly outside the families of the restricted heads (a uniform floor, which
is unimodal but not log-concave; middle-category inflation; polarized and
interior bimodality; heavy open-ended tails that put mass on both end
categories), and an unordered control. With freely varying per-row outputs,
the cumulative, continuation and interlacing heads, like softmax, can
represent any strictly positive category vector, so these generators are stress tests for
the restricted heads (proportional odds, adjacent, log-concave, s-concave),
not shapes that every ordinal head excludes.

Every head sees identical train, validation, and test rows for a given
(scenario, n, seed), so differences are paired.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit, gammaln, log_softmax
from scipy.stats import cauchy

N_FEATURES = 6
N_CLASSES = 7
HEADS = [
    "proportional_odds",
    "cumulative",
    "continuation",
    "adjacent",
    "log_concave",
    "s_concave",
    "interlacing",
    "softmax",
]


# --------------------------------------------------------------------------- #
# Shared nonlinear signals of the features
# --------------------------------------------------------------------------- #


def signals(X):
    """Three smooth nonlinear functions of the features, each roughly in [-2, 2]."""
    z1 = np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    z2 = 0.8 * X[:, 3] + 0.4 * (X[:, 4] ** 2 - 1.0)
    z3 = np.tanh(X[:, 5] + 0.5 * X[:, 0])
    return z1, z2, z3


def _binomial(pi, K=N_CLASSES):
    n = K - 1
    k = np.arange(K)
    log_choose = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    pi = np.clip(pi, 1e-12, 1 - 1e-12)[:, None]
    return np.exp(log_choose + k * np.log(pi) + (n - k) * np.log1p(-pi))


def _discrete_normal(mu, sigma, K=N_CLASSES):
    k = np.arange(K)
    return np.exp(log_softmax(-0.5 * ((k - mu[:, None]) / sigma[:, None]) ** 2, axis=1))


def _from_cdf(cdf):
    """Category probabilities from (rows, K-1) cumulative probabilities."""
    rows = len(cdf)
    full = np.concatenate([np.zeros((rows, 1)), cdf, np.ones((rows, 1))], axis=1)
    return np.diff(full, axis=1)


CUTPOINTS = np.array([-2.5, -1.2, -0.4, 0.3, 1.4, 2.6])


# --------------------------------------------------------------------------- #
# Scenarios: each maps features to a (rows, K) probability matrix
# --------------------------------------------------------------------------- #


def proportional_odds(X):
    z1, z2, _ = signals(X)
    eta = 1.5 * z1 + 0.8 * z2
    return _from_cdf(expit(CUTPOINTS[None, :] - eta[:, None]))


def location_scale(X):
    z1, _, z3 = signals(X)
    eta, scale = 1.5 * z1, np.exp(0.7 * z3)
    return _from_cdf(expit((CUTPOINTS[None, :] - eta[:, None]) / scale[:, None]))


def continuation_ratio(X):
    z1, z2, _ = signals(X)
    c = np.array([1.2, 0.8, 0.3, 0.0, -0.4, -0.8])
    b, e = np.linspace(1.5, -0.5, 6), np.linspace(-0.5, 1.0, 6)
    log_r = -np.logaddexp(0, -(c + np.outer(z1, b) + np.outer(z2, e)))  # log P(Y>k | Y>=k)
    log_stop = -np.logaddexp(0, c + np.outer(z1, b) + np.outer(z2, e))
    reach = np.concatenate([np.zeros((len(X), 1)), np.cumsum(log_r, axis=1)], axis=1)
    log_p = reach + np.concatenate([log_stop, np.zeros((len(X), 1))], axis=1)
    return np.exp(log_p)


def adjacent_category(X):
    z1, z2, _ = signals(X)
    beta = np.array([0.8, 0.5, 0.1, -0.1, -0.6, -1.0])
    eta = 0.8 * z1 + 0.3 * z2
    w = np.concatenate([np.zeros((len(X), 1)), np.cumsum(beta + eta[:, None], axis=1)], axis=1)
    return np.exp(log_softmax(w, axis=1))


def log_concave(X):
    z1, z2, z3 = signals(X)
    k = np.arange(1, N_CLASSES - 1)
    first = 1.5 + 1.2 * z1
    dec = np.logaddexp(0, -1.0 + 0.8 * z2[:, None] + 0.4 * (k - 3) * z3[:, None])
    slopes = np.concatenate([first[:, None], first[:, None] - np.cumsum(dec, axis=1)], axis=1)
    w = np.concatenate([np.zeros((len(X), 1)), np.cumsum(slopes, axis=1)], axis=1)
    return np.exp(log_softmax(w, axis=1))


def interlacing(X):
    """One gate per boundary, averaged over random split orders.

    p_k = prod_j |k - j - 1 + q_j| / ((k - 1)! (K - k)!), the interlacing head.
    """
    z1, z2, _ = signals(X)
    c = np.array([0.6, 0.3, 0.0, 0.0, -0.3, -0.6])
    b, e = np.linspace(1.2, 0.4, 6), np.linspace(-0.6, 0.9, 6)
    q = expit(c + np.outer(z1, b) + np.outer(z2, e))
    k = np.arange(N_CLASSES)
    offset = k[:, None] - k[None, :-1] - 1  # (K, K-1)
    log_norm = gammaln(k + 1) + gammaln(N_CLASSES - k)
    return np.exp(np.log(np.abs(offset[None] + q[:, None, :])).sum(axis=2) - log_norm)


def uniform_floor(X):
    """CUB-style: a binomial feeling component plus a uniform uncertainty floor."""
    z1, z2, _ = signals(X)
    xi = 0.1 + 0.5 * expit(2 * z2)
    return (1 - xi)[:, None] * _binomial(expit(1.2 * z1)) + xi[:, None] / N_CLASSES


def middle_inflated(X):
    """A binomial plus a point mass at the middle category (a 'shelter' choice)."""
    z1, z2, _ = signals(X)
    delta = 0.45 * expit(2 * z2)
    p = (1 - delta)[:, None] * _binomial(expit(1.3 * z1))
    p[:, N_CLASSES // 2] += delta
    return p


def polarized(X):
    """Mass at both ends, with the balance between them driven by the features."""
    z1, z2, z3 = signals(X)
    w = expit(2 * z1)
    low = _binomial(0.08 + 0.1 * expit(z2))
    high = _binomial(0.92 - 0.1 * expit(z3))
    return w[:, None] * low + (1 - w)[:, None] * high


def interior_bimodal(X):
    """Two interior modes whose locations and weights vary with the features."""
    z1, z2, z3 = signals(X)
    w = expit(1.5 * z3)
    sigma = np.full(len(X), 0.6)
    a = _discrete_normal(1.3 + 0.4 * z1, sigma)
    b = _discrete_normal(4.7 + 0.4 * z2, sigma)
    return w[:, None] * a + (1 - w)[:, None] * b


def heavy_tailed(X):
    """Cauchy latent with open-ended end categories: a peak plus heavy end mass."""
    z1, _, z3 = signals(X)
    loc = 3 + 1.5 * z1
    scale = 0.35 * np.exp(0.3 * z3)
    edges = np.arange(N_CLASSES - 1) + 0.5
    return _from_cdf(cauchy.cdf((edges[None, :] - loc[:, None]) / scale[:, None]))


_UNORDERED = np.random.default_rng(12345).normal(0, 1.5, size=(3, N_CLASSES))


def unordered(X):
    """Category logits with unrelated random coefficients: no ordinal structure."""
    z = np.stack(signals(X), axis=1)
    return np.exp(log_softmax(z @ _UNORDERED, axis=1))


SCENARIOS = {
    f.__name__: f
    for f in [
        proportional_odds,
        location_scale,
        continuation_ratio,
        adjacent_category,
        log_concave,
        interlacing,
        uniform_floor,
        middle_inflated,
        polarized,
        interior_bimodal,
        heavy_tailed,
        unordered,
    ]
}


# --------------------------------------------------------------------------- #
# Diagnostics of the truth itself
# --------------------------------------------------------------------------- #


def shape_profile(p):
    """Fractions of rows whose true distribution is log-concave / unimodal."""
    log_p = np.log(np.clip(p, 1e-300, None))
    second = log_p[:, 2:] - 2 * log_p[:, 1:-1] + log_p[:, :-2]
    log_concave_rows = (second <= 1e-9).all(axis=1)
    step = np.diff(p, axis=1)
    signs = np.where(np.abs(step) < 1e-12, 0, np.sign(step))
    # A row is unimodal when its nonzero steps never rise after falling.
    unimodal_rows = np.array([_unimodal_signs(row) for row in signs])
    return {
        "log_concave": float(log_concave_rows.mean()),
        "unimodal": float(unimodal_rows.mean()),
        "entropy": float(-(p * np.log(np.clip(p, 1e-300, None))).sum(axis=1).mean()),
    }


def _unimodal_signs(signs):
    signs = signs[signs != 0]
    falling = False
    for s in signs:
        if s < 0:
            falling = True
        elif falling:
            return False
    return True


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #


def make_data(scenario, n_train, seed, n_test):
    rng = np.random.default_rng(seed)
    n_valid = max(n_train // 4, 200)
    X = rng.normal(size=(n_train + n_valid + n_test, N_FEATURES))
    p = SCENARIOS[scenario](X)
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all(), scenario
    u = rng.random(len(X))[:, None]
    y = (u > np.cumsum(p, axis=1)).sum(axis=1)
    y = np.minimum(y, N_CLASSES - 1)
    cut = [n_train, n_train + n_valid]
    return np.split(X, cut), np.split(y, cut), p[cut[1] :]


def run_one(job):
    import torch

    torch.set_num_threads(1)
    from flexible_ordinal import fit

    scenario, head, n_train, seed, n_test, budget = job
    (X_tr, X_va, X_te), (y_tr, y_va, _), p_true = make_data(scenario, n_train, seed, n_test)
    epochs, patience = budget
    started = time.time()
    result = fit(
        X_tr,
        y_tr,
        X_va,
        y_va,
        classes=list(range(N_CLASSES)),
        head=head,
        hidden_dims=(32, 32),
        epochs=epochs,
        patience=patience,
        batch_size=128,
        seed=seed,
    )
    log_q = result.predictor.predict_log_proba(X_te)
    log_p = np.log(np.clip(p_true, 1e-300, None))
    kl = float((p_true * (log_p - log_q)).sum(axis=1).mean())
    return {
        "scenario": scenario,
        "head": head,
        "n_train": n_train,
        "seed": seed,
        "excess": kl,
        "valid_nll": result.history[result.best_epoch - 1]["valid_nll"],
        "stop_reason": result.stop_reason,
        "epochs_run": result.epochs_run,
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--heads", nargs="+", default=HEADS)
    parser.add_argument("--n-train", nargs="+", type=int, default=[2000])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--n-test", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/simulation"))
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    profile_X = np.random.default_rng(0).normal(size=(20000, N_FEATURES))
    profiles = {name: shape_profile(SCENARIOS[name](profile_X)) for name in args.scenarios}
    (args.output / "profiles.json").write_text(json.dumps(profiles, indent=2))

    jobs = [
        (scenario, head, n, seed, args.n_test, (args.epochs, args.patience))
        for scenario in args.scenarios
        for n in args.n_train
        for seed in range(args.seeds)
        for head in args.heads
    ]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(run_one, jobs):
            records.append(record)
            print(json.dumps(record), flush=True)
    (args.output / "records.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
