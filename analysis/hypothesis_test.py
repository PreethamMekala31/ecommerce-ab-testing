"""
hypothesis_test.py

Runs the core A/B test analysis: a two-proportion z-test comparing conversion
rates between control and treatment, plus a 95% confidence interval for the
difference in conversion rates.

H0 (null hypothesis): treatment conversion rate = control conversion rate
H1 (alternative):      treatment conversion rate != control conversion rate
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "experiment_data.csv"


def two_proportion_z_test(conversions_a, n_a, conversions_b, n_b, alpha=0.05):
    """
    conversions_a/n_a: control group conversions and sample size
    conversions_b/n_b: treatment group conversions and sample size
    """
    p_a = conversions_a / n_a
    p_b = conversions_b / n_b

    # pooled proportion under the null hypothesis (rates are equal)
    p_pool = (conversions_a + conversions_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))

    z_stat = (p_b - p_a) / se_pool
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))  # two-sided

    # confidence interval for the DIFFERENCE in proportions (unpooled SE)
    se_diff = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = norm.ppf(1 - alpha / 2)
    diff = p_b - p_a
    ci_low = diff - z_crit * se_diff
    ci_high = diff + z_crit * se_diff

    relative_lift = (p_b - p_a) / p_a * 100

    return {
        "control_rate": p_a,
        "treatment_rate": p_b,
        "absolute_diff_pp": diff * 100,
        "relative_lift_pct": relative_lift,
        "z_stat": z_stat,
        "p_value": p_value,
        "ci_95_low_pp": ci_low * 100,
        "ci_95_high_pp": ci_high * 100,
        "significant_at_0.05": p_value < alpha,
    }


def run_analysis():
    df = pd.read_csv(DATA_PATH)

    control = df[df["group"] == "control"]
    treatment = df[df["group"] == "treatment"]

    results = two_proportion_z_test(
        conversions_a=control["converted"].sum(),
        n_a=len(control),
        conversions_b=treatment["converted"].sum(),
        n_b=len(treatment),
    )
    return results


def print_results(results):
    print("=" * 60)
    print("TWO-PROPORTION Z-TEST RESULTS")
    print("=" * 60)
    print(f"Control conversion rate:    {results['control_rate']*100:.3f}%")
    print(f"Treatment conversion rate:  {results['treatment_rate']*100:.3f}%")
    print(f"Absolute difference:        {results['absolute_diff_pp']:+.3f} percentage points")
    print(f"Relative lift:              {results['relative_lift_pct']:+.2f}%")
    print(f"95% CI for the difference:  [{results['ci_95_low_pp']:+.3f}pp, {results['ci_95_high_pp']:+.3f}pp]")
    print(f"Z-statistic:                {results['z_stat']:.3f}")
    print(f"P-value:                    {results['p_value']:.6f}")
    print(f"Statistically significant?  {'YES' if results['significant_at_0.05'] else 'NO'} (alpha = 0.05)")
    print()
    if results["significant_at_0.05"]:
        print("Interpretation: We reject the null hypothesis. The new checkout")
        print("flow's conversion rate is significantly different from the old one,")
        print("and the 95% CI does not include zero, so this is unlikely to be noise.")
    else:
        print("Interpretation: We fail to reject the null hypothesis. The observed")
        print("difference could plausibly be due to random chance at this sample size.")


if __name__ == "__main__":
    results = run_analysis()
    print_results(results)
