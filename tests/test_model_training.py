from src.data_generation import generate_synthetic_customers
from src.train_models import train_and_evaluate


def test_train_and_evaluate_runs():
    df = generate_synthetic_customers(n_customers=2000, random_state=0)
    best_name, metrics = train_and_evaluate(df)
    assert isinstance(best_name, str)
    assert len(metrics) >= 1
