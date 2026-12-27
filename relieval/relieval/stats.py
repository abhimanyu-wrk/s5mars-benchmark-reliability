"""Tests on per-seed scores. The training seed is the unit of analysis; scores are in percentage points."""
import numpy as np
from scipy import stats as st


def welch(a, b, level=95):
    """Welch t-test of mean(a) - mean(b), with standard error, degrees of freedom and confidence interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff, se = a.mean() - b.mean(), np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = st.t.ppf(0.5 + level / 200, df)
    return dict(diff=float(diff), p=float(2 * st.t.sf(abs(diff / se), df)), se=float(se), df=float(df),
                ci=[float(diff - q * se), float(diff + q * se)], n_a=len(a), n_b=len(b))


def paired(a, b, level=95):
    """Paired t-test over shared seeds. a, b: {seed: score}."""
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        raise ValueError("a paired test needs at least two shared seeds")
    d = np.array([a[s] - b[s] for s in seeds], float)
    se, df = d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1
    q = st.t.ppf(0.5 + level / 200, df)
    return dict(diff=float(d.mean()), p=float(2 * st.t.sf(abs(d.mean() / se), df)), se=float(se), df=df, seeds=seeds,
                ci=[float(d.mean() - q * se), float(d.mean() + q * se)], n_positive=int((d > 0).sum()))


def tost(result, margin):
    """Two one-sided tests for |difference| < margin, from a ``welch`` or ``paired`` result. Returns the p value."""
    lo = st.t.sf((result["diff"] + margin) / result["se"], result["df"])
    hi = st.t.cdf((result["diff"] - margin) / result["se"], result["df"])
    return float(max(lo, hi))


def holm(pvalues):
    """Holm-adjusted p values. Accepts a dict or a sequence and returns the same kind."""
    keys = list(pvalues) if isinstance(pvalues, dict) else range(len(pvalues))
    p = np.array([pvalues[k] for k in keys], float)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return {k: float(v) for k, v in zip(keys, adj)} if isinstance(pvalues, dict) else adj.tolist()


def two_by_two(y00, y01, y10, y11):
    """Two-way model y ~ A * B with effect coding (-1/2, +1/2), ordinary least squares.

    yAB lists the scores with factor A at level A and factor B at level B. 'A' and 'B' are the main effects
    (averages of the two simple effects); 'AxB' is (y11 - y10) - (y01 - y00) in cell means.
    """
    X, y = [], []
    for a, b, v in ((-.5, -.5, y00), (-.5, .5, y01), (.5, -.5, y10), (.5, .5, y11)):
        for x in v:
            X.append([1.0, a, b, a * b])
            y.append(x)
    X, y = np.array(X), np.array(y, float)
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ X.T @ y
    df = len(y) - 4
    if df < 1:
        raise ValueError("the two-way model needs more than one score in at least one cell")
    r = y - X @ beta
    se = np.sqrt(np.diag(inv) * (r @ r) / df)
    return {name: dict(est=float(beta[i]), se=float(se[i]), p=float(2 * st.t.sf(abs(beta[i] / se[i]), df)), df=df)
            for i, name in ((1, "A"), (2, "B"), (3, "AxB"))}
