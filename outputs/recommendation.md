# Where should we spend the next Rs 1,000,000?

Plan for the next 30 days, based on a year of (simulated) ad records. Guard-rails: every platform gets between 5% and 45%.

| Platform | Recommended | Rupees | Historical share | Marginal ROAS | Response exponent b (90% CI) | Notes |
|---|---:|---:|---:|---:|---|---|
| Google | 41% (stable range 31%-45%) | Rs 408,000 | 20% | 1.92 | 0.58 (0.50-0.65) | beyond past daily spend |
| Facebook | 30% (stable range 25%-38%) | Rs 304,000 | 30% | 1.92 | 0.64 (0.56-0.72) |  |
| Instagram | 19% (stable range 14%-26%) | Rs 188,000 | 25% | 1.92 | 0.72 (0.61-0.82) |  |
| TikTok | 5% (stable range 5%-5%) | Rs 50,000 | 15% | 1.62 | 0.75 (0.62-0.91) | at min guard-rail, beyond past daily spend |
| YouTube | 5% (stable range 5%-5%) | Rs 50,000 | 10% | 1.13 | 0.71 (0.46-0.94) | at min guard-rail |

Expected revenue: **Rs 2,958,665** (ROAS 2.96; 80% interval Rs 2,879,738 - Rs 3,032,114).

## Scored against the simulator's true response curves

| Plan | Facebook | Instagram | Google | TikTok | YouTube | Revenue | % of oracle | vs historical split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recommended | 30% | 19% | 41% | 5% | 5% | Rs 2,883,509 | 99.6% | +4.3% |
| Historical split | 30% | 25% | 20% | 15% | 10% | Rs 2,763,804 | 95.5% | +0.0% |
| Equal split | 20% | 20% | 20% | 20% | 20% | Rs 2,609,302 | 90.1% | -5.6% |
| Chase best average ROAS | 40% | 5% | 45% | 5% | 5% | Rs 2,844,780 | 98.3% | +2.9% |
| Oracle (knows true curves) | 38% | 18% | 34% | 5% | 5% | Rs 2,894,769 | 100.0% | +4.7% |

The scores use the simulator's own curves, so they show the method works when its assumptions hold; real accounts will be noisier.
