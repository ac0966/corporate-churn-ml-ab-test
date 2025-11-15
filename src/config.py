"""Global configuration for the corporate churn ML + A/B testing project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"
CUSTOMER_SCORES_PATH = DATA_DIR / "customer_scores.csv"

MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_churn_model.pkl"

REPORTS_DIR = BASE_DIR / "reports"
MODEL_COMPARISON_REPORT = REPORTS_DIR / "model_comparison.md"
AB_TEST_REPORT = REPORTS_DIR / "ab_test_results.md"

RANDOM_SEED = 42
TARGET_COL = "churned_next_month"
ID_COL = "customer_id"