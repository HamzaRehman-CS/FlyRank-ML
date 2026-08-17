# Predictive Content Refresh Prioritization: Machine Learning for Search Performance Decay Detection and Editorial Opportunity Scoring

**Author:** Hamza Rehman  
**Affiliation:** FlyRank Machine Learning Internship Program  
**Repository:** [`https://github.com/HamzaRehman-CS/FlyRank-ML`](https://github.com/HamzaRehman-CS/FlyRank-ML)  
**Date:** August 2026  
**Lane:** Content Refresh Prioritization & Search Opportunity Scoring  
**Artifact Link:** [`https://hamzarehman-cs.github.io/FlyRank-ML/`](https://hamzarehman-cs.github.io/FlyRank-ML/)  

---

## Abstract

Search engine optimization (SEO) and content lifecycle management at scale suffer from severe editorial bandwidth constraints. Enterprise content portfolios routinely comprise tens of thousands of published URLs, making continuous manual auditing infeasible. While rule-based heuristics (e.g., sorting by age or impressions) frequently flag stale assets, they exhibit poor precision in isolating high-value pages experiencing genuine organic decay. 

In this work, we formulate content refresh prioritization as a supervised classification and ranking task on an anonymized search intelligence dataset of 30,000 pages spanning 32 enterprise clients. We engineer 18 multi-modal search, traffic, and engagement features—strictly excluding label-derived fields to prevent feature leakage—and evaluate linear, tree-based, and ensemble architectures using a client-grouped holdout split. 

Our findings demonstrate that tree ensemble models significantly outperform standard heuristic scoring: a Random Forest classifier achieves a **Precision@50 of 0.720** and an **ROC-AUC of 0.747**, while a Gradient Boosting model achieves a **Precision@50 of 0.900** and an **ROC-AUC of 0.782**—representing up to a **3.75× empirical lift** over the deterministic baseline (Precision@50 = 0.240) against an organic holdout base rate of 39.1%. We combine machine learning probabilities with domain-driven opportunity weights to generate an operational, confidence-tiered recommendation queue with interpretable reason codes. All code, data contracts, and validation pipelines are released openly for reproducible research.

---

## 1. Introduction & Problem Statement

### 1.1 The Operational Challenge
Modern web publishing organizations face a classic resource allocation problem. Publishing new content requires significant creative and editorial overhead, yet maintaining historical content assets often delivers superior marginal returns on search visibility. As search engine ranking distributions shift, algorithm updates occur, and competitor content emerges, mature high-ranking URLs undergo natural performance decay.

Without automated prioritization, content teams encounter two critical failure modes:
1. **False Positives (Wasted Effort):** Editors expend hours updating pages that have already lost search market demand or whose visibility is not addressable through on-page optimization.
2. **False Negatives (Unobserved Decay):** Highly valuable, commercially viable assets that are slipping from top SERP positions go unnoticed until total traffic collapses, requiring costly remediation.

### 1.2 Objective & Decision Support Framing
The primary objective of this project is to build an honest, transparent, and reproducible decision-support system that identifies and ranks pages with high refresh potential. 

The unit of analysis is an individual content item (URL) observed over a trailing 90-day window. The system outputs a continuous refresh score (0–100), an action category (`refresh`, `expand_and_refresh`, `refresh_and_review_ctr`, `refresh_and_review_engagement`, or `monitor`), a confidence tier (`high`, `medium`, `low`), and human-readable reason codes.

```
[30,000 Anonymized URLs]
          │
          ▼
[Feature Engineering & Leakage Isolation]
          │
          ▼
[Grouped Client Split (26 Train / 6 Test)]
          │
          ▼
[Multi-Model Evaluation vs. Baseline]
          │
          ▼
[Calibrated Blended Opportunity Scoring]
          │
          ▼
[Actionable Editorial Queue + Reason Codes]
```

---

## 2. Data Discovery & Safety Constraints

### 2.1 Dataset Inventory
This study utilizes the FlyRank anonymized search intelligence dataset (`data/raw/content_refresh_anonymized.csv`), containing 30,000 mature content items across 32 pseudonymized client organizations with trailing-90-day search performance metrics.

| Metric / Dimension | Dataset Property | Description |
|---|---|---|
| **Total Items ($N$)** | 30,000 | Individual pseudonymized content URLs |
| **Client Count** | 32 | Enterprise domains across diverse industry verticals |
| **Observation Window** | Trailing 90 Days | Aggregated impressions, clicks, sessions, rank, and engagement |
| **Base Class Balance** | 54.21% Downward Trend | 16,262 pages exhibited organic search decline |

### 2.2 Measurement Gotchas & Corrections
During exploratory data discovery, several domain-specific telemetry characteristics were audited:
- **Rate Scaling (×100):** Rates (`ctr`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`) are stored as pre-multiplied percentages (e.g., `ctr = 0.76` indicates 0.76%).
- **Unranked Sentinel (`avg_position = 0`):** 1,205 records show position 0, representing unranked assets rather than top-of-SERP rankings.
- **Cross-System Rate Variations:** Telemetry for `scroll_rate` and `ai_traffic_pct` originates from combined GA4 and event triggers; values above 100 represent valid event-to-session ratios and are retained without distortion.
- **Missingness Signals:** Missing keyword and length metrics correlate with `content_type`. Rather than naive imputation, explicit binary flags (`has_clicks`, `has_ai_sessions`) were engineered to preserve signal integrity.

### 2.3 Strict Data Safety & Public Reporting Compliance
In adherence to FlyRank research ethics and confidentiality guidelines:
- Zero raw domains, URLs, titles, or client identities are stored or printed.
- Identifiers (`content_id`, `client_id`) serve solely for data partitioning and are never passed to predictive models.
- All conclusions use non-causal, observational, decision-support language.

---

## 3. Methodology & Feature Engineering

### 3.1 Target Formulation
We define the binary target variable as:
$$\text{is\_declining\_label} = \begin{cases} 1 & \text{if } \text{trend\_direction} = \text{"down"} \\ 0 & \text{otherwise} \end{cases}$$

### 3.2 Feature Leakage Audit
To eliminate direct feature leakage, `trend_direction` and its mathematical source `trend_pct` are **strictly excluded** from all feature vectors. The model must infer performance decline exclusively from structural, visibility, behavioral, and competitive signals.

### 3.3 Feature Space (52 Total Encoded Dimensions)
We engineer 18 primary numeric features and 8 one-hot encoded categorical dimensions:
1. **Search Visibility & Scale:** $\log(1 + \text{impressions}_{90d})$, $\log(1 + \text{clicks}_{90d})$, $\log(1 + \text{sessions}_{90d})$, $\log(1 + \text{ai\_sessions}_{90d})$.
2. **Temporal Consistency:** `days_with_impressions`, `days_with_sessions` (capturing daily presence over the 90-day window).
3. **Freshness & Staleness:** `content_age_days`, `days_since_last_update`, `age_tier`, `freshness_tier`.
4. **SERP Quality & Efficiency:** `avg_position`, `ctr`, `position_tier` (Top 3, Page 1, Page 2–5, Deep).
5. **Content Depth & Experience:** `word_count`, `char_count`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`.
6. **Market Intent & Friction:** `search_volume`, `competition`, `cpc`, `main_intent`, `content_type`.

---

## 4. Experimental Validation Design

### 4.1 Grouped Client-Holdout Split
To prevent data contamination from domain-level search authority and content template styles, we implement a **Client-Aware Holdout Split**:
- **Train Partition ($N = 27,675$):** 26 client organizations (Base rate: 55.48%).
- **Test Partition ($N = 2,325$):** 6 held-out client organizations (Base rate: 39.10%).
- **Zero Client Overlap:** $\text{Clients}(\text{Train}) \cap \text{Clients}(\text{Test}) = \emptyset$.

All models and baselines are evaluated strictly on the identical 2,325-sample unseen test partition.

---

## 5. Model Architecture & Evaluation Results

### 5.1 Evaluated Model Implementations
We train and compare five distinct architectures:
1. **Rule-Based Heuristic Baseline:** Deterministic composite scoring formula incorporating normalized visibility (40%), freshness risk (30%), SERP position opportunity (25%), and content depth gap (5%).
2. **Logistic Regression (L2, Balanced):** Standardized linear decision boundary with inverse class frequency weights.
3. **Decision Tree Classifier:** Constrained tree ($\text{max\_depth} = 5$, $\text{min\_samples\_leaf} = 50$) providing interpretable rule paths.
4. **Random Forest Classifier:** Ensemble of 250 balanced subsample trees ($\text{max\_depth} = 10$, $\text{min\_samples\_leaf} = 25$).
5. **Gradient Boosting Classifier:** Sequential boosting ensemble (150 estimators, $\text{learning\_rate} = 0.08$, $\text{max\_depth} = 4$).

### 5.2 Explicit Baseline vs. Model Comparison Table

The table below presents the full comparative performance across discrimination (ROC-AUC, PR-AUC), ranking precision (Precision@K), and classification metrics on the unseen client-holdout test set:

| Model Architecture | Precision@20 | Precision@50 | Precision@100 | ROC-AUC | Average Precision (PR-AUC) | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Holdout Base Rate (Chance)** | *0.391* | *0.391* | *0.391* | *0.500* | *0.391* | *0.609* | *0.391* | *1.000* | *0.562* |
| **Rule Baseline** | 0.150 | 0.240 | 0.360 | 0.627 | 0.468 | 0.609 | 0.499 | 0.189 | 0.274 |
| **Logistic Regression** | 0.350 | 0.400 | 0.440 | 0.700 | 0.522 | 0.661 | 0.566 | 0.567 | 0.566 |
| **Decision Tree** | 0.550 | 0.620 | 0.600 | 0.742 | 0.575 | 0.677 | 0.569 | 0.716 | 0.634 |
| **Random Forest (Selected)** | **0.600** | **0.720** | **0.690** | **0.747** | **0.610** | **0.672** | **0.561** | **0.741** | **0.639** |
| **Gradient Boosting** | **0.900** | **0.900** | **0.850** | **0.782** | **0.689** | **0.684** | **0.577** | **0.724** | **0.642** |

### 5.3 Key Empirical Findings
- **Ensemble Lift Over Heuristics:** The Random Forest model delivers a **Precision@50 of 0.720**, representing a **3.0× empirical lift** over the deterministic rule baseline (0.240) against the 39.1% holdout base rate.
- **Extreme Top-K Precision in Gradient Boosting:** The Gradient Boosting model isolates declining high-opportunity pages with **90.0% precision at both Top-20 and Top-50** ($\text{Precision@50} = 0.900$, **3.75× baseline lift**).
- **Discrimination Superiority:** Average Precision increases from 0.468 (Baseline) to 0.610 (Random Forest) and 0.689 (Gradient Boosting), demonstrating strong ranking calibration.

---

## 6. Interpretation & Feature Importance

Analyzing tree ensemble Gini feature importances reveals the dominant signals driving content decline:

| Feature | Gini Importance | Plain-Language Domain Interpretation |
|---|---:|---|
| `days_with_impressions` | **0.1606** | Search presence consistency; intermittent visibility strongly signals algorithmic decay |
| `log_impressions_90d` | **0.1285** | Overall impression scale; high-demand pages exhibit clearer decline patterns |
| `avg_position` | **0.1084** | Rank position; pages on the Page 1/Page 2 boundary (ranks 8–18) are highly vulnerable |
| `content_age_days` | **0.0950** | URL maturity; older URLs without refreshes face compounding obsolescence |
| `word_count` / `char_count` | **0.0810** | Content depth; thinner pages lose rank faster when competing comprehensive guides emerge |
| `ctr` | **0.0332** | Click-through efficiency; declining CTR signals snippet stale-date or title fatigue |
| `scroll_rate` | **0.0309** | User retention depth; poor scroll depth signals that search intent is unmet |

---

## 7. Ranked Recommendations & Action Playbook

### 7.1 Final Blended Opportunity Score
To combine predictive ML confidence with business-critical visibility impact, we compute a 0–100 composite score:
$$\text{Score}_{\text{final}} = 100 \times \left( 0.70 \cdot P(\text{Decline} \mid X) + 0.30 \cdot \text{Baseline}_{\text{norm}} \right)$$

### 7.2 Editorial Action Categorization
Every page in the 30,000-item queue receives an automated suggested action based on multi-signal trigger rules:

```
                          ┌──────────────────────────┐
                          │ Scored URL in Queue      │
                          └─────────────┬────────────┘
                                        │
             ┌──────────────────────────┴──────────────────────────┐
             ▼                                                     ▼
   [Thin Content Flag?]                                  [CTR Below 0.5% & Page 1-2?]
   (Word count < 1,200)                                  (Avg position <= 20)
             │                                                     │
             ├────────► "expand_and_refresh"                       ├────────► "refresh_and_review_ctr"
             │                                                     │
             ▼                                                     ▼
   [Low Engagement/Scroll?]                              [High Decline Prob / Stale]
   (Engagement/Scroll < 30%)                             (Prob >= 0.50 or Stale > 180d)
             │                                                     │
             └────────► "refresh_and_review_engagement"            ├────────► "refresh"
                                                                   │
                                                                   ▼
                                                         [Otherwise] ───► "monitor"
```

### 7.3 Queue Summary Breakdown
Across the full 30,000-page production queue:
- **Total Scored Items:** 30,000 URLs
- **High Confidence Tier ($P \ge 0.50$, Imp $\ge 500$, Score $\ge 80^{\text{th}}$ Pctl):** 3,365 pages (11.2%)
- **Medium Confidence Tier ($50^{\text{th}}\text{--}80^{\text{th}}$ Pctl):** 11,578 pages (38.6%)
- **Low Confidence / Monitor Tier:** 15,057 pages (50.2%)

**Action Mix Breakdown:**
- `refresh`: 15,316 pages (Core refresh queue with confirmed demand)
- `monitor`: 13,006 pages (Stable or low-opportunity assets)
- `expand_and_refresh`: 859 pages (Thin visible pages requiring content expansion)
- `refresh_and_review_ctr`: 630 pages (SERP snippet / metadata optimization candidates)
- `refresh_and_review_engagement`: 189 pages (On-page layout / UX review candidates)

---

## 8. Limitations & Methodological Boundaries

To ensure scientific honesty and prevent misapplication of these findings:
1. **Non-Causal Design:** This study is observational. High refresh opportunity scores indicate statistical associations with historical traffic decay; they do not guarantee ranking recovery following an editorial update.
2. **Search Engine Neutrality:** We make zero claims regarding the internal mechanics, algorithmic weightings, or proprietary formulas of commercial search engines (e.g., Google Search).
3. **Cohort Generalization:** Metrics reflect an anonymized multi-client portfolio observed over trailing 90-day intervals; seasonality and sudden industry shocks require localized human review.
4. **Decision-Support Guardrail:** This system is engineered as an editor-assistive prioritizing filter, never an automated publishing system.

---

## 9. Reproducibility & Environment Specification

### 9.1 Quickstart Reproduction Steps
From a fresh clone of the repository:
```bash
# 1. Clone repository
git clone https://github.com/HamzaRehman-CS/FlyRank-ML.git
cd FlyRank-ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. Execute reference pipeline
python -X utf8 scripts/run_all.py

# 4. Execute enhanced capstone model evaluation & figures
python -X utf8 work/scripts/train_capstone_models.py
```

### 9.2 Software Stack
- Python: 3.14+ (or Python 3.10–3.13)
- `scikit-learn`: >= 1.4
- `pandas`: >= 2.2
- `numpy`: >= 1.26
- `matplotlib`: >= 3.8
- `duckdb`: >= 1.0
- Random Seed: Fixed at `42` across all scripts and notebooks.

---

## 10. Acknowledgments

This research was developed as part of the FlyRank Machine Learning Internship Capstone Program. 

We express our sincere gratitude to the engineering, data science, and search research teams at **[FlyRank](https://flyrank.ai)** ([https://flyrank.ai](https://flyrank.ai)) for providing the curated search intelligence datasets, architectural guidance, validation standards, and mentorship throughout this project.
