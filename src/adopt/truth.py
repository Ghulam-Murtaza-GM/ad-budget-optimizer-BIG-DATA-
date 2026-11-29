"""Ground truth of the simulator: the exact expected-revenue curve of each platform.

Revenue(B) per day = B * 1000/CPM(B) * CTR * CVR * AOV * G,   CPM(B) = CPM0 * (B / B_ref)^kappa
so it is a power law  a * B^(1-kappa).  G averages the audience multipliers over the platform's audience mix.
"""
import numpy as np

from . import params as P


def mix_gain(pi: int) -> float:
    """Expected (ctr_mult * cvr_mult / cost_mult) over the audience mix of platform index pi."""
    g = 1.0
    for name, table in P.ATTRS.items():
        probs = np.array(P.MIX[name][pi])
        vals = np.array([c * v / k for (c, v, k) in table.values()])
        g *= float((probs * vals).sum())
    return g


def curve_params() -> dict:
    """{platform: (a, b)} with daily revenue = a * (daily budget)^b for an average-demand day."""
    ref = P.reference_budget()
    out = {}
    for i, p in enumerate(P.PLATFORMS):
        c = P.PLATFORM[p]
        rho = 1000.0 / c["cpm"] * c["ctr"] * c["cvr"] * c["aov"] * mix_gain(i)
        kappa = c["kappa"]
        out[p] = (rho * ref[i] ** kappa, 1.0 - kappa)
    return out


def true_daily_revenue(platform: str, budget):
    a, b = curve_params()[platform]
    return a * np.power(budget, b)


def true_roas_at_reference() -> dict:
    ref = P.reference_budget()
    return {p: float(true_daily_revenue(p, ref[i]) / ref[i]) for i, p in enumerate(P.PLATFORMS)}
