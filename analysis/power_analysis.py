"""
power_analysis.py

Answers the question you should ask BEFORE running an experiment:
"How many users do I need per group to reliably detect the effect I care about?"

Uses statsmodels' power analysis for a two-proportion z-test.
"""

from scipy.stats import norm


def required_sample_size(baseline_rate, minimum_detectable_effect,
                          alpha=0.05, power=0.80):
    """
    Sample size per group for a two-proportion z-test, using the standard
    closed-form formula (Cohen, 1988):

        n = (z_alpha/2 + z_beta)^2 * (p1(1-p1) + p2(1-p2)) / (p1 - p2)^2

    baseline_rate: current conversion rate (e.g. 0.087 for 8.7%)
    minimum_detectable_effect: smallest absolute lift worth detecting
                                (e.g. 0.01 for +1 percentage point)
    alpha: significance level (false positive rate you're willing to accept)
    power: probability of detecting a true effect if one exists (1 - false negative rate)
    """
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect

    z_alpha = norm.ppf(1 - alpha / 2)   # two-sided
    z_beta = norm.ppf(power)

    numerator = (z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))
    denominator = (p1 - p2) ** 2

    n_per_group = numerator / denominator
    return int(round(n_per_group))


if __name__ == "__main__":
    baseline = 0.087   # observed control conversion rate from our data
    scenarios = [0.005, 0.01, 0.015, 0.02]

    print("Sample size required PER GROUP to detect a given lift")
    print(f"(baseline conversion rate = {baseline*100:.1f}%, alpha=0.05, power=0.80)\n")
    for mde in scenarios:
        n = required_sample_size(baseline, mde)
        print(f"  Minimum detectable effect: +{mde*100:.1f}pp  ->  {n:,} users per group "
              f"({n*2:,} total)")

    print("\nOur actual experiment had ~20,000 users per group, which is well")
    print("powered to detect effects down to roughly a +1.0 percentage point lift.")
