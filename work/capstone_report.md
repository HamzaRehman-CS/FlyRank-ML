# Capstone Report — Content Refresh Prioritization

- **Author:** Hamza Rehman
- **Lane:** Content Refresh Prioritization / Content Opportunity Scoring
- **Repo:** [`https://github.com/HamzaRehman-CS/FlyRank-ML`](https://github.com/HamzaRehman-CS/FlyRank-ML)
- **Date:** August 2026
- **Deployed URL:** [`https://hamzarehman-cs.github.io/FlyRank-ML/`](https://hamzarehman-cs.github.io/FlyRank-ML/)

---

## 1. Problem Framing

### Unit of Analysis & Objective
This project addresses editorial resource allocation in large-scale enterprise content portfolios. The unit of analysis is an individual pseudonymized URL (content item) evaluated over a trailing 90-day search performance window.

### Output & Action
The output is a calibrated **Refresh Priority Score (0–100)**, an operational **Suggested Action** (`refresh`, `expand_and_refresh`, `refresh_and_review_ctr`, `refresh_and_review_engagement`, `monitor`), a **Confidence Tier** (`high`, `medium`, `low`), and interpretable **Reason Codes**. A human content editor reviews top-ranked assets, conducts on-page optimization, updates outdated facts, expands thin sections, or improves SERP snippets.

### Cost of a Wrong Call
- **False Positive:** Editorial time (~2–4 hours) spent revising a page with no remaining search market demand or unaddressable decay.
- **False Negative:** High-value, revenue-generating commercial URLs experiencing silent organic erosion are left unmaintained until total rank collapse occurs.

### Why ML Helps
Heuristic rules (e.g., sorting solely by page age or impression counts) fail to capture complex non-linear interactions between SERP rank positions, click efficiency, search consistency, and content depth. Machine learning isolates subtle decay trajectories across 30,000 URLs with significantly higher top-K precision.

---

## 2. Data Safety & Leakage Prevention

### Data Used
The study utilizes `data/raw/content_refresh_anonymized.csv` (30,000 rows × 44 columns across 32 clients).

### Excluded Columns & Leakage Prevention
1. `trend_direction` and `trend_pct`: **Strictly Excluded.** The ground-truth target `is_declining_label` is derived from `trend_direction == 'down'`. Retaining either field creates direct tautological label leakage.
2. `content_id` and `client_id`: **Excluded from Features.** Used solely as join keys and for group-level data partitioning to prevent domain memorization.
3. Zero client-identifying strings, private domain names, or proprietary URLs exist in the repository.

---

## 3. Baseline Architecture

We establish a deterministic 4-component composite scoring formula as our primary benchmark:
$$\text{Baseline Refresh Score} = 0.40 \cdot \text{Visibility} + 0.30 \cdot \text{FreshnessRisk} + 0.25 \cdot \text{PositionOpportunity} + 0.05 \cdot \text{DepthGap}$$

On the unseen client-holdout test set (Base Rate = 39.1%), the rule baseline achieves:
- **Precision@50:** 0.240
- **ROC-AUC:** 0.627
- **Average Precision (PR-AUC):** 0.468
- **F1 Score:** 0.274

---

## 4. Model & Analysis

### Feature Space (52 Dimensions)
- **18 Numeric Features:** `search_volume`, `competition`, `cpc`, `word_count`, `char_count`, $\log(1+\text{impressions})$, $\log(1+\text{clicks})$, $\log(1+\text{sessions})$, $\log(1+\text{ai\_sessions})$, `days_with_impressions`, `days_with_sessions`, `content_age_days`, `days_since_last_update`, `ctr`, `avg_position`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`.
- **8 Categorical Features (One-Hot Encoded):** `competition_level`, `content_type`, `main_intent`, `age_tier`, `freshness_tier`, `word_count_tier`, `impression_tier`, `position_tier`.

### Target Definition
$$\text{is\_declining\_label} = (\text{trend\_direction} == \text{"down"}).\text{astype(int)}$$

---

## 5. Evaluation & Comparative Results

### Client-Grouped Holdout Split
To ensure realistic generalization across different domains, we hold out ~20% of clients (6 clients, 2,325 pages) completely unseen during training (26 clients, 27,675 pages).

### Explicit Baseline vs. Model Comparison Table

| Model | Precision@20 | Precision@50 | Precision@100 | ROC-AUC | Avg Precision | Accuracy | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Holdout Base Rate** | *0.391* | *0.391* | *0.391* | *0.500* | *0.391* | *0.609* | *1.000* | *0.562* |
| **Rule Baseline** | 0.150 | 0.240 | 0.360 | 0.627 | 0.468 | 0.609 | 0.189 | 0.274 |
| **Logistic Regression** | 0.350 | 0.400 | 0.440 | 0.700 | 0.522 | 0.661 | 0.567 | 0.566 |
| **Decision Tree** | 0.550 | 0.620 | 0.600 | 0.742 | 0.575 | 0.677 | 0.716 | 0.634 |
| **Random Forest (Selected)** | **0.600** | **0.720** | **0.690** | **0.747** | **0.610** | **0.672** | **0.741** | **0.639** |
| **Gradient Boosting** | **0.900** | **0.900** | **0.850** | **0.782** | **0.689** | **0.684** | **0.724** | **0.642** |

### Key Lift Findings
- **Random Forest Lift:** Achieves **Precision@50 = 0.720** vs. Baseline 0.240 (**3.0× lift**).
- **Gradient Boosting Lift:** Achieves **Precision@50 = 0.900** vs. Baseline 0.240 (**3.75× lift**).

---

## 6. Interpretation & Feature Signals

Top drivers of organic performance decline:
1. `days_with_impressions` (16.1% importance): Loss of continuous search appearance is the earliest leading indicator of ranking decay.
2. `log_impressions_90d` (12.8% importance): High historical impression scale separates actionable macro-traffic decay from low-volume statistical noise.
3. `avg_position` (10.8% importance): Strike-zone rankings (ranks 8–18) experience rapid decline when competing content updates.
4. `content_age_days` (9.5% importance) and `word_count` (4.1% importance): Thin, aging assets suffer the highest baseline attrition.

---

## 7. Ranked Recommendations & Action Playbook

### Final Blended Priority Scoring
$$\text{Score}_{\text{final}} = 100 \times \left( 0.70 \cdot P(\text{Decline} \mid X) + 0.30 \cdot \text{Baseline}_{\text{norm}} \right)$$

### Operational Queue Distribution
- **High Confidence (Priority Review):** 3,365 pages (11.2%)
- **Medium Confidence (Scheduled Optimization):** 11,578 pages (38.6%)
- **Low Confidence (Monitoring):** 15,057 pages (50.2%)

**Action Mix:**
- `refresh`: 15,316 items
- `monitor`: 13,006 items
- `expand_and_refresh`: 859 items
- `refresh_and_review_ctr`: 630 items
- `refresh_and_review_engagement`: 189 items

---

## 8. Reproducibility

### Exact Replication Instructions
```bash
# Clone and setup
git clone https://github.com/HamzaRehman-CS/FlyRank-ML.git
cd FlyRank-ML
pip install -r requirements.txt

# Run complete reference pipeline
python -X utf8 scripts/run_all.py

# Run capstone multi-model evaluation and figure generator
python -X utf8 work/scripts/train_capstone_models.py
```

- **Random State:** 42 across all splits and algorithms.
- **Python Version:** 3.14+ (compatible with 3.10–3.13).

---

## 9. Acknowledgments

Special thanks to **[FlyRank](https://flyrank.ai)** ([https://flyrank.ai](https://flyrank.ai)) for the dataset, mentorship, and domain research framework.
