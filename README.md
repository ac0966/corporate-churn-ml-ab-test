# Customer Churn Risk Modeling & A/B Testing for a Global Subscription Company

This repository contains a **corporate-style machine learning project** for a fictional
Fortune 100 subscription company, **StreamFlow Inc.**, which operates a global
video streaming platform.

## Business problem

Executive leadership at StreamFlow is concerned about **monthly customer churn**.
Product and CRM teams propose a **"Save-the-Churners" retention campaign**:

- Each month, a subset of customers receives a personalized retention offer
  (discount / free month / upgrade).
- Marketing budget only allows targeting **at most 20%** of the active base.
- Leadership wants to know:

> 1. Can a machine learning model accurately identify **high churn risk** customers?
> 2. Does **model-based targeting** outperform the current **rule-based targeting** strategy?
> 3. What is the **incremental business impact** (churn reduction) if we roll this out?

This project answers those questions using:

- **Supervised ML** (churn classification)
- **Model comparison within one algorithm family** (tree-based ensembles)
- A **simulated A/B test** of:
  - **Control**: existing rule-based targeting
  - **Treatment**: ML-driven targeting

The entire project uses **synthetic, reproducible data**, written from scratch.

---

## Technical overview

### 1. Synthetic data generation

`src/data_generation.py` creates a realistic dataset of ~50,000 customers with:

- Demographics: `age`, `tenure_months`, `country_tier`
- Product usage: `watch_time_hours`, `num_devices`, `support_tickets_last_90d`
- Pricing & behavior: `plan_type`, `discount_seeker`
- Target label: `churned_next_month` (0/1)
- Latent `true_churn_prob` (used to simulate the label)

The data-generating process is designed so that:

- Churn depends non-linearly on feature interactions
- Some segments (e.g. short-tenure, low-usage, high price sensitivity)
  are much more likely to churn
- These interactions are **well captured by tree-based models**, which informs
  our choice of model family.

The script saves:

- `data/customers.csv`

---

### 2. Model training & comparison

`src/train_models.py` trains and compares **three tree-based ensemble models**:

- `RandomForestClassifier`
- `GradientBoostingClassifier`
- `HistGradientBoostingClassifier`

All models are evaluated on a held-out validation set using:

- ROC AUC
- PR AUC
- Log loss
- **Top-decile recall**  
  (how many of the actual churners are captured in the **top 10% highest-risk customers**, relevant for limited campaign budget).

The script:

1. Splits data into train/validation.
2. Trains each algorithm.
3. Evaluates metrics.
4. Selects a **single winner** based on:
   - Highest ROC AUC.
   - If tie, highest top-decile recall.
5. Writes a **justification** for the chosen algorithm into:

   - `reports/model_comparison.md`

6. Saves the best model to:

   - `models/best_churn_model.pkl`

This is **not** an algorithm zoo: we compare **variations within the same modeling family**
(tree ensembles) and provide a principled **corporate-style justification** for the final choice.

---

### 3. Scoring customers

`src/score_customers.py` uses the best model to score **the full customer base**:

- Adds a `churn_score` column (predicted probability of churn).
- Saves the result to:

  - `data/customer_scores.csv`

This file feeds into the A/B test simulation.

---

### 4. A/B test: ML vs rule-based targeting

StreamFlow currently uses a **rule-based targeting strategy**:

> Target users who are on the basic plan and have low recent watch time.

We simulate a **1-month retention campaign** where the business can target at most
**20%** of customers with a retention offer.

We compare:

1. **Rule-based strategy** (status quo):  
   Target users satisfying a business rule based on features.

2. **ML-based strategy** (proposed):  
   Target the top 20% customers by predicted churn risk (`churn_score`).

We assume:

- A customer's **baseline churn probability** comes from the synthetic DGP.
- Receiving a retention offer **reduces** churn probability by an amount that
  is **larger for high-risk customers**.

`src/ab_test_simulation.py`:

- Simulates two arms: **Control (rule-based)** vs **Treatment (ML-based)**.
- Computes A/B test metrics:
  - Churn rate in each arm
  - Absolute & relative churn reduction
  - Standard error, z-score, p-value
  - 95% confidence interval
- Writes an **executive-style summary** to:

  - `reports/ab_test_results.md`

---

## 👩‍💻 Author
Akshay Choudhary  
[LinkedIn](https://www.linkedin.com/in/akshay-choudhary-44b09880/) | [GitHub](https://github.com/ac0966)
