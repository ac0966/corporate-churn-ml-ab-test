from src.data_generation import generate_synthetic_customers


def test_generate_synthetic_customers_basic():
    df = generate_synthetic_customers(n_customers=1000, random_state=123)
    assert len(df) == 1000

    required_cols = {
        "customer_id",
        "tenure_months",
        "age",
        "country_tier",
        "watch_time_hours",
        "num_devices",
        "support_tickets_last_90d",
        "plan_type",
        "discount_seeker",
        "true_churn_prob",
        "churned_next_month",
    }
    assert required_cols.issubset(df.columns)
