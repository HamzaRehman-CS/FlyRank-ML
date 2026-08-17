# FlyRank Machine Learning Internship — Feature Leakage & Validation Audit

- **Lane:** Content Refresh Prioritization / Content Opportunity Scoring
- **Repository:** [`HamzaRehman-CS/FlyRank-ML`](https://github.com/HamzaRehman-CS/FlyRank-ML)
- **Dataset:** Bundled anonymized search performance export (`data/raw/content_refresh_anonymized.csv` — 30,000 rows × 44 columns, 32 clients)
- **Date:** August 2026

---

## 1. Executive Summary

In search intelligence machine learning, **feature leakage** is the primary cause of inflated offline performance that degrades rapidly upon deployment. A model that achieves 0.99 ROC-AUC by inadvertently consuming downstream outcome signals provides zero real-world decision support to content editors.

This document details the rigorous leakage audit conducted on the FlyRank dataset, identifying potential leakage vectors, documenting excluded variables, verifying group-level data isolation, and establishing an honest validation contract.

---

## 2. Target Variable Formulation & The Label Derivation Trap

### Target Definition
The target variable is defined as:
$$\text{is\_declining\_label} = \begin{cases} 1 & \text{if } \text{trend\_direction} = \text{"down"} \\ 0 & \text{otherwise} \end{cases}$$

### The Critical Leakage Vector
In the raw data warehouse schema:
1. `trend_direction` is a categorical bin derived deterministically from `trend_pct` ($\text{trend\_direction} = \text{"down"}$ when $\text{trend\_pct} \le -15\%$).
2. Therefore, including `trend_direction` or `trend_pct` in the feature matrix $X$ would constitute **direct label leakage** (tautological feature leakage).
3. If either column were retained, any simple linear model would learn a degenerate decision boundary achieving near 100% precision with zero utility.

### Audit Verdict: **PASSED**
- Both `trend_direction` and `trend_pct` are **strictly excluded** from all model training and feature preprocessing pipelines (`scripts/ml_utils.py` and `work/scripts/train_capstone_models.py`).
- Verification check:
  ```python
  assert "trend_direction" not in feature_matrix.columns
  assert "trend_pct" not in feature_matrix.columns
  ```

---

## 3. Data Integrity & Granularity Audit

### Granularity & Identity Leakage
- **Primary Keys:** `content_id` and `client_id` are pseudonymous identifiers.
- **Rule:** Identifiers are used exclusively for joins and group-aware splitting. They are **never** encoded, embedded, or supplied as input features to prevent the model from memorizing client-specific baseline traffic volumes.

### Measurement Gotchas & Corrections
1. **Rate Scaling (×100):** Rates (`ctr`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`) are stored on a 0–100 scale (e.g., `ctr = 0.76` represents 0.76%, not 76%).
2. **Missing Rank Sentinel:** `avg_position = 0` denotes unranked / no search visibility (1,205 rows), rather than rank position zero. This is handled via clipping and indicator interaction in `position_opportunity_score`.
3. **Cross-System Rate Artifacts:** `scroll_rate` and `ai_traffic_pct` can legitimately exceed 100 due to differing event collection systems (GA4 sessions vs. standalone scroll triggers). These values are valid behavioral measurements and are not artificially truncated.
4. **Missingness by Content Type:** Rather than naive `fillna(0)` which artificially injects category correlation into missing keyword data, missingness is preserved with explicit indicator flags (`has_clicks`, `has_ai_sessions`).

---

## 4. Grouped Validation Design (Client-Aware Holdout)

### Split Architecture
Random k-fold or row-level train/test splits cause severe **data contamination** in multi-tenant search data because individual content strategies, domain authority tiers, and site architectures correlate strongly across URLs within the same client. Evaluating a model on held-out URLs from a client whose other URLs were in the training set measures domain memorization rather than true search pattern generalizability.

### Implementation Contract
- **Strategy:** Grouped Client Holdout (`client_holdout`).
- **Isolation:** ~20% of unique client organizations (6 out of 32 clients) are randomly held out into a dedicated test partition ($N_{\text{test}} = 2,325$ items).
- **Training Partition:** 26 clients ($N_{\text{train}} = 27,675$ items).
- **Zero Client Overlap:**
  $$\text{Clients}(\text{Train}) \cap \text{Clients}(\text{Test}) = \emptyset$$

### Validation Statistics
| Partition | Clients | Sample Size | Positive Count | Base Rate (Decline %) |
|---|---:|---:|---:|---:|
| **Train Set** | 26 | 27,675 | 15,353 | 55.48% |
| **Test Set (Holdout)** | 6 | 2,325 | 909 | 39.10% |
| **Total Cohort** | 32 | 30,000 | 16,262 | 54.21% |

*Note on Base Rate:* The holdout test partition exhibits an organic decline base rate of 39.10%. Precision@50 metrics must be evaluated relative to this 39.1% baseline rather than arbitrary 50% chance.

---

## 5. Complete Feature Inclusion / Exclusion Inventory

| Column Name | Status | Type / Scale | Rationale |
|---|---|---|---|
| `content_id` | **EXCLUDED** | ID | Identifier only; excluded to prevent client memorization |
| `client_id` | **EXCLUDED** | ID | Grouping key only; excluded from feature vector |
| `trend_direction` | **EXCLUDED** | Categorical | Direct ground-truth label derivation (Leakage) |
| `trend_pct` | **EXCLUDED** | Continuous (%) | Direct mathematical source of label (Leakage) |
| `is_declining_label` | **TARGET** | Binary (0/1) | Ground-truth training target |
| `search_volume` | **INCLUDED** | Continuous | Market demand signal |
| `competition` | **INCLUDED** | Continuous (0–1) | SERP keyword density and competitive friction |
| `cpc` | **INCLUDED** | Continuous ($) | Commercial intent and advertiser value proxy |
| `word_count` | **INCLUDED** | Integer | Content depth indicator |
| `char_count` | **INCLUDED** | Integer | Structural length |
| `log_impressions_90d` | **INCLUDED** | Continuous | Log-transformed visibility ($\log(1 + x)$) |
| `log_clicks_90d` | **INCLUDED** | Continuous | Log-transformed search click capture |
| `log_sessions_90d` | **INCLUDED** | Continuous | Log-transformed GA4 traffic volume |
| `log_ai_sessions_90d` | **INCLUDED** | Continuous | Log-transformed AI discovery / LLM referral traffic |
| `days_with_impressions`| **INCLUDED** | Integer (0–90) | Consistency of search demand capture |
| `days_with_sessions` | **INCLUDED** | Integer (0–90) | Consistency of user visits |
| `content_age_days` | **INCLUDED** | Continuous | URL maturity and historical baseline |
| `days_since_last_update`| **INCLUDED** | Continuous | Content staleness and decay risk |
| `ctr` | **INCLUDED** | Percentage | Search snippet click-through efficiency |
| `avg_position` | **INCLUDED** | Continuous | Average Google Search Console rank |
| `engagement_rate` | **INCLUDED** | Percentage | GA4 active session engagement ratio |
| `scroll_rate` | **INCLUDED** | Percentage | Page depth consumption ratio |
| `ai_traffic_pct` | **INCLUDED** | Percentage | Share of visits originating from AI assistants |
| `competition_level` | **INCLUDED** | Categorical (One-Hot) | High / Medium / Low competition band |
| `content_type` | **INCLUDED** | Categorical (One-Hot) | Article / Blog / Landing / Product page type |
| `main_intent` | **INCLUDED** | Categorical (One-Hot) | Informational / Commercial / Navigational |
| `age_tier` | **INCLUDED** | Categorical (One-Hot) | Age cohort bin |
| `freshness_tier` | **INCLUDED** | Categorical (One-Hot) | Update recency bin |
| `word_count_tier` | **INCLUDED** | Categorical (One-Hot) | Length classification bin |
| `impression_tier` | **INCLUDED** | Categorical (One-Hot) | Demand volume tier |
| `position_tier` | **INCLUDED** | Categorical (One-Hot) | Top 3 / Page 1 / Page 2–5 / Deep rank tier |

---

## 6. Audit Conclusion & Integrity Sign-Off

1. **Leakage Elimination:** Zero target-correlated features are present in the final 52-column feature matrix.
2. **Generalization Safety:** Models are evaluated strictly on unseen client domains via grouped partitioning.
3. **Reproducibility Guarantee:** All preprocessing pipelines and random state initializations (`random_state = 42`) are fixed and verified.
