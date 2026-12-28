# E-Commerce Checkout A/B Test

An end-to-end A/B testing project: experiment design, SQL analysis, statistical
hypothesis testing, segment-level regression, and visualization — the full
workflow a data scientist runs when a product team ships an experiment.

**Scenario:** An online store tests a new one-click checkout flow (treatment)
against its existing multi-step checkout (control), across 40,000 users over
a 21-day window.

## Results at a glance

| Metric | Control | Treatment |
|---|---|---|
| Conversion rate | 8.69% | 10.04% |
| Users | 19,990 | 20,010 |

- **Absolute lift:** +1.35 percentage points
- **Relative lift:** +15.5%
- **95% CI for the difference:** [+0.78pp, +1.92pp]
- **P-value:** < 0.0001 (statistically significant at α = 0.05)

![Conversion rate with confidence intervals](visuals/01_conversion_rate_ci.png)

The lift holds up over the full 21-day window (no novelty-effect decay):

![Daily conversion trend](visuals/02_daily_trend.png)

Segment analysis shows the effect is **not uniform** — it's driven almost
entirely by mobile users:

![Conversion by device](visuals/03_segment_by_device.png)

A logistic regression confirms this with a statistically significant
`treatment × mobile` interaction term (p < 0.001), meaning mobile users
respond significantly more strongly to the new checkout flow than desktop
users do — a concrete, actionable finding for a phased rollout.

## Why this project exists

Most portfolio A/B testing projects stop at "run a t-test, get a p-value."
This one goes further, covering the parts that actually come up in data
science interviews and real workplace decisions:

- **Pre-experiment planning** — how many users do you actually need? (power analysis)
- **Experiment integrity checks** — is the traffic split actually balanced? (sample ratio mismatch check)
- **Stability over time** — is the effect a real lift, or a novelty spike that fades?
- **Heterogeneous treatment effects** — does the effect vary by segment, and what should you do about it?

## Project structure

```
ab-testing-project/
├── data/
│   └── experiment_data.csv        # generated experiment dataset (40,000 rows)
├── sql/
│   ├── schema.sql                 # database schema
│   └── analysis_queries.sql       # business-question SQL queries
├── analysis/
│   ├── data_generator.py          # generates the synthetic experiment dataset
│   ├── load_and_query.py          # loads data into SQLite, runs SQL queries
│   ├── power_analysis.py          # pre-experiment sample size calculation
│   ├── hypothesis_test.py         # two-proportion z-test + confidence interval
│   ├── segment_regression.py      # logistic regression for segment effects
│   └── visualize_results.py       # generates all charts
├── visuals/                       # generated PNG charts
├── requirements.txt
└── README.md
```

## How to run it

```bash
pip install -r requirements.txt

cd analysis
python data_generator.py       # generates data/experiment_data.csv
python load_and_query.py       # loads into SQLite, runs SQL queries
python power_analysis.py       # sample size / power calculations
python hypothesis_test.py      # main statistical test
python segment_regression.py   # segment-level regression
python visualize_results.py    # generates charts into ../visuals/
```

## Methodology notes

**Why a two-proportion z-test?** Conversion is a binary outcome (converted /
did not convert), and with tens of thousands of users per group, the sampling
distribution of the difference in proportions is well-approximated by a
normal distribution — making the z-test both appropriate and standard
practice for this kind of experiment.

**Why check for Sample Ratio Mismatch (SRM)?** If the actual traffic split
deviates meaningfully from the intended 50/50 (e.g., 52/48 becomes
statistically implausible at large sample sizes), it's often a sign of a bug
in the randomization or logging pipeline — and any results from a broken
split shouldn't be trusted, regardless of how significant they look.

**Why look at segments after the top-line result?** A significant overall
effect can hide the fact that it's driven entirely by one segment. Here, the
regression's interaction term shows the treatment barely moves desktop users
but meaningfully lifts mobile users — the kind of finding that changes a
rollout decision from "ship to everyone" to "ship to mobile first."

**On the synthetic data:** this project uses a generated dataset with a known
baked-in effect (see `data_generator.py`) rather than a scraped or found
dataset. This is a deliberate choice — it lets the statistical methods be
validated against ground truth (does the z-test correctly detect the
effect I put in? does the regression correctly recover the interaction I
built?), which is harder to verify with an unlabeled real-world dataset.

## Author

Built as part of a data science portfolio focused on experimentation and
causal inference. Feedback and PRs welcome.
