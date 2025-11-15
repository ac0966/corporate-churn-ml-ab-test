"""Generate synthetic corporate churn data for StreamFlow Inc.

Each row is a customer, with:
- Features: tenure, age, usage, pricing behavior.
- A latent churn probability.
- A simulated churn label for next month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR, CUSTOMERS_PATH, RANDOM_SEED


def generate_synthetic_customers(
    n_customers: int = 50_000,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    customer_id = np.arange(1, n_customers + 1)

    # Demographics / account features
    tenure_months = rng.integers(1, 60, size=n_customers)
    age = rng.normal(35, 10, size=n_customers).clip(18, 80).astype(int)
    country_tier = rng.choice([1, 2, 3], size=n_customers, p=[0.2, 0.5, 0.3])

    # Product usage features
    watch_time_hours = rng.gamma(shape=2.0, scale=10.0, size=n_customers)
    num_devices = rng.integers(1, 5, size=n_customers)
    support_tickets_last_90d = rng.poisson(lam=0.2, size=n_customers)

    # Pricing & engagement flags
    plan_type = rng.choice([0, 1, 2], size=n_customers, p=[0.4, 0.4, 0.2])  # 0=basic,1=standard,2=premium
    discount_seeker = rng.binomial(1, 0.3, size=n_customers)

    # Base churn log-odds
    base_logit = (
        -2.2
        + 0.4 * (1 / np.sqrt(tenure_months))  # shorter tenure -> higher churn
        - 0.5 * np.log1p(watch_time_hours)    # more watch time -> lower churn
        + 0.3 * (plan_type == 0)             # basic plan more likely to churn
        - 0.2 * (plan_type == 2)             # premium less likely
        + 0.25 * discount_seeker             # discount seekers more likely
        + 0.15 * (country_tier == 3)         # lower tier markets churn more
        + 0.3 * (support_tickets_last_90d >= 2)  # frequent support -> frustration
    )

    # Non-linear interaction: very low watch time & short tenure strongly increases churn
    interaction_term = (
        1.0
        * (watch_time_hours < 5).astype(float)
        * (tenure_months < 6).astype(float)
    )

    logit = base_logit + interaction_term

    # True churn probability
    churn_prob = 1 / (1 + np.exp(-logit))

    churned_next_month = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "age": age,
            "country_tier": country_tier,
            "watch_time_hours": watch_time_hours,
            "num_devices": num_devices,
            "support_tickets_last_90d": support_tickets_last_90d,
            "plan_type": plan_type,
            "discount_seeker": discount_seeker,
            "true_churn_prob": churn_prob,
            "churned_next_month": churned_next_month,
        }
    )

    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_customers()
    df.to_csv(CUSTOMERS_PATH, index=False)
    print(f"Saved synthetic customer data to {CUSTOMERS_PATH} with {len(df)} rows.")


if __name__ == "__main__":
    main()
