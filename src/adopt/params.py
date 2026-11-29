"""All simulator settings in one place (the 'ground truth' the recommender is later scored against).

Everything here is an assumption chosen to look like a Pakistani lawn-suit brand's ad account. It is NOT real data.
"""
import numpy as np

PLATFORMS = ["Facebook", "Instagram", "Google", "TikTok", "YouTube"]
START_DATE = "2025-11-01"
N_DAYS = 365

# --- money -----------------------------------------------------------------------------------------------------------
DAILY_TOTAL_BUDGET = 33_000.0          # Rs per day across all platforms (~Rs 1M per 30 days, i.e. one normal month)
HISTORICAL_SHARE = dict(Facebook=0.30, Instagram=0.25, Google=0.20, TikTok=0.15, YouTube=0.10)
BUDGET_NOISE_SIGMA = 0.45              # day-to-day variation of each platform's budget (this is what lets us learn curves)

# --- per-platform economics at the platform's *reference* daily budget ----------------------------------------------
#            CPM(Rs/1000 imp)  CTR     CVR (click->order)  AOV (Rs)  kappa = how fast CPM rises with daily budget
PLATFORM = dict(
    Facebook=dict(cpm=610, ctr=0.011, cvr=0.024, aov=4200, kappa=0.30),
    Instagram=dict(cpm=568, ctr=0.009, cvr=0.020, aov=4600, kappa=0.25),
    Google=dict(cpm=847, ctr=0.030, cvr=0.022, aov=3800, kappa=0.45),
    TikTok=dict(cpm=302, ctr=0.016, cvr=0.0075, aov=3600, kappa=0.15),
    YouTube=dict(cpm=198, ctr=0.005, cvr=0.012, aov=4400, kappa=0.20),
)
AOV_CV2 = 0.25                          # squared coefficient of variation of an order's value

# --- audience segments: (ctr multiplier, cvr multiplier, cost multiplier) ------------------------------------------
AGE = {"18-24": (1.15, 0.85, 1.00), "25-34": (1.05, 1.15, 1.05), "35-44": (0.95, 1.10, 1.00), "45+": (0.80, 0.80, 0.90)}
GENDER = {"F": (1.20, 1.25, 1.00), "M": (0.80, 0.60, 1.00)}
CITY = {"Lahore": (1.00, 1.20, 1.10), "Karachi": (1.00, 1.00, 1.05), "Islamabad": (1.00, 1.10, 1.10),
        "Faisalabad": (1.00, 0.90, 0.90), "Other": (0.95, 0.70, 0.80)}
DEVICE = {"mobile": (1.00, 0.95, 1.00), "desktop": (0.80, 1.40, 1.30), "tablet": (0.90, 1.00, 0.90)}
CAMPAIGN = {"Brand Awareness": (0.70, 0.50, 0.80), "Summer Lawn": (1.00, 1.00, 1.00), "Eid Collection": (1.15, 1.30, 1.15),
            "Retargeting": (1.60, 2.20, 1.40), "New Arrivals": (1.10, 0.90, 1.00), "11.11 Sale": (1.30, 1.20, 0.95)}

# audience mix per platform (rows follow PLATFORMS order, each row sums to 1)
MIX = dict(
    age=[[.20, .38, .27, .15], [.30, .40, .20, .10], [.12, .36, .32, .20], [.55, .30, .10, .05], [.25, .35, .25, .15]],
    gender=[[.70, .30], [.80, .20], [.55, .45], [.65, .35], [.50, .50]],
    city=[[.30, .25, .15, .10, .20], [.28, .28, .16, .08, .20], [.25, .27, .20, .08, .20], [.22, .30, .12, .12, .24], [.26, .27, .17, .10, .20]],
    device=[[.85, .10, .05], [.92, .05, .03], [.60, .35, .05], [.97, .02, .01], [.70, .20, .10]],
    campaign=[[.10, .20, .15, .25, .15, .15], [.15, .20, .15, .20, .20, .10], [.05, .20, .15, .35, .15, .10],
              [.30, .20, .10, .10, .25, .05], [.40, .15, .10, .15, .15, .05]],
)
ATTRS = dict(age=AGE, gender=GENDER, city=CITY, device=DEVICE, campaign=CAMPAIGN)

# --- seasonality (applied to conversion rate; normalised to average 1 over the year) -------------------------------------
MONTH_DEMAND = {1: .85, 2: 1.05, 3: 1.30, 4: 1.10, 5: 1.20, 6: 1.00, 7: .85, 8: .80, 9: .85, 10: .90, 11: 1.15, 12: 1.15}
DOW_DEMAND = [0.95, 0.95, 0.95, 1.00, 1.05, 1.10, 1.00]   # Monday..Sunday
SHOCK_SIGMA = 0.12                       # platform-day demand shock (lognormal, mean 1)
BUDGET_FOLLOWS_SEASON = 0.30             # managers raise budgets a bit in busy months (a confounder the fit must handle)
ROW_WEIGHT_SIGMA = 0.8                   # how unevenly a platform-day's budget is spread across its rows


def rng_for(seed: int, *tag: int) -> np.random.Generator:
    return np.random.default_rng([seed, *tag])


def reference_budget() -> np.ndarray:
    return np.array([DAILY_TOTAL_BUDGET * HISTORICAL_SHARE[p] for p in PLATFORMS])
