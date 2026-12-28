"""
data_generator.py

Simulates a realistic A/B test dataset for an e-commerce checkout experiment.

Scenario:
    An online store is testing a new "one-click checkout" flow (treatment)
    against the existing multi-step checkout (control). We simulate user-level
    data including device type and traffic source, and a conversion outcome
    (did the user complete a purchase?).

    A true underlying effect is baked in (treatment increases conversion by
    ~1.5 percentage points) so that the statistical tests in this project can
    be validated against a known ground truth.

Output:
    ../data/experiment_data.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_USERS = 40000
START_DATE = datetime(2026, 1, 1)
EXPERIMENT_DAYS = 21

DEVICE_TYPES = ["mobile", "desktop", "tablet"]
DEVICE_WEIGHTS = [0.55, 0.35, 0.10]

TRAFFIC_SOURCES = ["organic", "paid_search", "email", "social"]
TRAFFIC_WEIGHTS = [0.40, 0.25, 0.20, 0.15]

# Baseline conversion rates differ by device/source to make the data realistic
BASE_CONVERSION = {
    "mobile": 0.070,
    "desktop": 0.095,
    "tablet": 0.080,
}

SOURCE_LIFT = {
    "organic": 0.000,
    "paid_search": 0.010,
    "email": 0.020,
    "social": -0.010,
}

# True treatment effect: +1.5pp overall, but stronger on mobile
# (this simulates a realistic "novelty + UX fit" pattern worth discovering)
TREATMENT_EFFECT = {
    "mobile": 0.025,
    "desktop": 0.008,
    "tablet": 0.010,
}


def generate_data(n_users=N_USERS):
    user_ids = np.arange(1, n_users + 1)
    group = np.random.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    device = np.random.choice(DEVICE_TYPES, size=n_users, p=DEVICE_WEIGHTS)
    source = np.random.choice(TRAFFIC_SOURCES, size=n_users, p=TRAFFIC_WEIGHTS)

    # random signup/visit timestamp spread across the experiment window
    days_offset = np.random.randint(0, EXPERIMENT_DAYS, size=n_users)
    seconds_offset = np.random.randint(0, 86400, size=n_users)
    timestamps = [
        START_DATE + timedelta(days=int(d), seconds=int(s))
        for d, s in zip(days_offset, seconds_offset)
    ]

    conversions = np.zeros(n_users, dtype=int)

    for i in range(n_users):
        p = BASE_CONVERSION[device[i]] + SOURCE_LIFT[source[i]]
        if group[i] == "treatment":
            p += TREATMENT_EFFECT[device[i]]
        p = max(0.001, min(0.99, p))
        conversions[i] = np.random.binomial(1, p)

    df = pd.DataFrame({
        "user_id": user_ids,
        "group": group,
        "device_type": device,
        "traffic_source": source,
        "visit_timestamp": timestamps,
        "converted": conversions,
    })

    df = df.sort_values("visit_timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_data()
    output_path = "/home/claude/ab-testing-project/data/experiment_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows -> {output_path}")
    print(df.groupby("group")["converted"].agg(["count", "mean"]))
