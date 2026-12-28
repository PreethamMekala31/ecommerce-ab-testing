"""
segment_regression.py

Goes one step beyond the top-line A/B test result: uses logistic regression
to answer "does the treatment effect vary by segment, controlling for other
factors at the same time?"

This answers a question stakeholders always ask after seeing a significant
result: "Does this work equally well for everyone, or should we roll it out
selectively?"

We build the model by hand with numpy (via scipy's minimize) so there's no
external ML dependency beyond numpy/scipy/pandas -- keeps the project
lightweight and shows you understand what's happening under the hood.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "experiment_data.csv"


def build_design_matrix(df):
    """
    One-hot encode categorical variables and add an interaction term between
    group and device_type (mobile), since that's where we suspect the effect
    is strongest.
    """
    d = df.copy()
    d["is_treatment"] = (d["group"] == "treatment").astype(int)
    d["is_mobile"] = (d["device_type"] == "mobile").astype(int)
    d["is_tablet"] = (d["device_type"] == "tablet").astype(int)
    d["is_email"] = (d["traffic_source"] == "email").astype(int)
    d["is_paid_search"] = (d["traffic_source"] == "paid_search").astype(int)
    d["is_social"] = (d["traffic_source"] == "social").astype(int)
    d["treatment_x_mobile"] = d["is_treatment"] * d["is_mobile"]

    feature_cols = [
        "is_treatment", "is_mobile", "is_tablet",
        "is_email", "is_paid_search", "is_social",
        "treatment_x_mobile",
    ]
    X = d[feature_cols].values.astype(float)
    X = np.hstack([np.ones((X.shape[0], 1)), X])  # intercept
    y = d["converted"].values.astype(float)
    return X, y, ["intercept"] + feature_cols


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def neg_log_likelihood(beta, X, y):
    z = X @ beta
    p = sigmoid(z)
    eps = 1e-9
    ll = y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)
    return -np.sum(ll)


def fit_logistic_regression(X, y):
    n_features = X.shape[1]
    beta0 = np.zeros(n_features)
    result = minimize(neg_log_likelihood, beta0, args=(X, y), method="BFGS")
    beta_hat = result.x

    # standard errors from the inverse Hessian (approx.)
    hessian_inv = result.hess_inv
    se = np.sqrt(np.diag(hessian_inv))
    z_scores = beta_hat / se
    from scipy.stats import norm
    p_values = 2 * (1 - norm.cdf(np.abs(z_scores)))

    return beta_hat, se, p_values


def run():
    df = pd.read_csv(DATA_PATH)
    X, y, feature_names = build_design_matrix(df)
    beta_hat, se, p_values = fit_logistic_regression(X, y)

    print("=" * 70)
    print("LOGISTIC REGRESSION: P(converted) ~ treatment + device + source")
    print("=" * 70)
    print(f"{'Feature':<22} {'Coef':>10} {'Odds Ratio':>12} {'P-value':>10}")
    for name, b, p in zip(feature_names, beta_hat, p_values):
        odds_ratio = np.exp(b)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"{name:<22} {b:>10.4f} {odds_ratio:>12.4f} {p:>10.4f} {sig}")

    print()
    print("Key takeaway: a positive, significant 'treatment_x_mobile' coefficient")
    print("means the treatment's lift is significantly LARGER on mobile than on")
    print("desktop -- an actionable finding for a phased or device-targeted rollout.")


if __name__ == "__main__":
    run()
