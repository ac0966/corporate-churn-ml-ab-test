"""Score customers with the best churn model."""

from __future__ import annotations

import pandas as pd
import joblib

from .config import CUSTOMERS_PATH, CUSTOMER_SCORES_PATH, BEST_MODEL_PATH

FEATURE_COLS = [
    "tenure_months",
    "age",
    "country_tier",
    "watch_time_hours",
    "num_devices",
    "support_tickets_last_90d",
    "plan_type",
    "discount_seeker",
]


def main() -> None:
    if not CUSTOMERS_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {CUSTOMERS_PATH}. Run `python -m src.data_generation` first."
        )
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {BEST_MODEL_PATH}. Run `python -m src.train_models` first."
        )

    df = pd.read_csv(CUSTOMERS_PATH)
    bundle = joblib.load(BEST_MODEL_PATH)
    model = bundle["model"]

    X = df[FEATURE_COLS].to_numpy()
    churn_score = model.predict_proba(X)[:, 1]

    df_scores = df.copy()
    df_scores["churn_score"] = churn_score

    CUSTOMER_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_scores.to_csv(CUSTOMER_SCORES_PATH, index=False)
    print(f"Saved scored customers to {CUSTOMER_SCORES_PATH}")


if __name__ == "__main__":
    main()
