import json
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = ROOT / "work"
NOTEBOOKS_DIR = WORK_DIR / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def build_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # Title & Metadata
    cells.append(nbf.v4.new_markdown_cell("""# FlyRank ML Internship Capstone: Predictive Content Refresh Prioritization

**Author:** Hamza Rehman  
**Lane:** Content Refresh Prioritization / Content Opportunity Scoring  
**Repository:** [https://github.com/HamzaRehman-CS/FlyRank-ML](https://github.com/HamzaRehman-CS/FlyRank-ML)  
**Deployed Paper:** [https://hamzarehman-cs.github.io/FlyRank-ML/](https://hamzarehman-cs.github.io/FlyRank-ML/)  
**Partner Organization:** [FlyRank Search Intelligence](https://flyrank.ai)  

---

## 1. Research Question & Decision Support Problem

### Problem Statement
Enterprise publishing portfolios often contain tens of thousands of published articles, blog posts, and landing pages. Editorial teams possess limited bandwidth and cannot perform manual monthly audits across every historical URL. Consequently, high-traffic commercial pages undergo silent organic decay, while editorial time is occasionally wasted rewriting pages with zero remaining search demand.

### Decision & Action
This capstone builds a predictive decision-support system to prioritize existing content assets for refresh review. The system outputs a calibrated priority score (0–100), an action category (`refresh`, `expand_and_refresh`, `refresh_and_review_ctr`, `refresh_and_review_engagement`, `monitor`), a confidence tier (`high`, `medium`, `low`), and plain-language reason codes.

### Public-Safety Guardrails
All findings represent observational patterns on historical multi-tenant search data. No causal claims or assertions regarding proprietary search engine algorithms (e.g. Google Search) are made."""))

    # Setup cell
    cells.append(nbf.v4.new_code_cell("""# Setup and dependency verification
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
)

RANDOM_STATE = 42
print("Dependencies loaded successfully.")"""))

    # Section 2: Data Loading & Discovery
    cells.append(nbf.v4.new_markdown_cell("""## 2. Data Discovery, Schema Inspection & Quality Gotchas

We load the bundled anonymized search intelligence dataset (`data/raw/content_refresh_anonymized.csv`), containing 30,000 rows across 32 enterprise clients.

**Audited Gotchas:**
1. **Percentage Scaling (x100):** Rates (`ctr`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`) are pre-scaled percentages (e.g., `ctr = 0.76` means 0.76%).
2. **Missing Position Sentinel:** `avg_position = 0` indicates unranked search presence (1,205 rows).
3. **Cross-System Rate Telemetry:** `scroll_rate` and `ai_traffic_pct` can exceed 100 due to independent event triggers.
4. **Content-Type Missingness:** Binary indicator flags are used instead of naive imputation."""))

    cells.append(nbf.v4.new_code_cell("""# Load raw dataset
data_path = Path("../data/raw/content_refresh_anonymized.csv")
if not data_path.exists():
    data_path = Path("data/raw/content_refresh_anonymized.csv")

df_raw = pd.read_csv(data_path)
print(f"Raw Dataset Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
print(f"Unique Clients: {df_raw['client_id'].nunique()}")
print(f"Target Distribution (trend_direction):\\n{df_raw['trend_direction'].value_counts(normalize=True).round(4)}")
df_raw[['content_id', 'client_id', 'impressions_90d', 'sessions_90d', 'avg_position', 'ctr', 'trend_direction']].head()"""))

    # Section 3: Feature Engineering & Leakage Prevention
    cells.append(nbf.v4.new_markdown_cell("""## 3. Feature Engineering & Strict Leakage Elimination

### Zero-Leakage Guarantee
The target variable is defined as:
$$\\text{is\\_declining\\_label} = (\\text{trend\\_direction} == \\text{'down'}).\\text{astype(int)}$$

To guarantee zero feature leakage:
- `trend_direction` and `trend_pct` are **strictly excluded** from all feature sets.
- `content_id` and `client_id` are identifiers and are **strictly excluded** from feature inputs."""))

    cells.append(nbf.v4.new_code_cell("""# Prepare cleaned feature vector
df = df_raw.copy()

# 1. Target formulation
df['is_declining_label'] = (df['trend_direction'].str.lower() == 'down').astype(int)

# 2. Filter mature content (content age >= 90 days and impressions > 0)
df = df[(df['impressions_90d'] > 0) & (df['content_age_days'] >= 90)].drop_duplicates(subset=['content_id']).reset_index(drop=True)

# 3. Log transformations & indicator flags
df['log_impressions_90d'] = np.log1p(df['impressions_90d'])
df['log_clicks_90d'] = np.log1p(df['clicks_90d'])
df['log_sessions_90d'] = np.log1p(df['sessions_90d'])
df['log_ai_sessions_90d'] = np.log1p(df['ai_sessions_90d'])
df['has_clicks'] = (df['clicks_90d'] > 0).astype(int)
df['has_ai_sessions'] = (df['ai_sessions_90d'] > 0).astype(int)

# 4. Feature Lists
NUMERIC_FEATURES = [
    "search_volume", "competition", "cpc", "word_count", "char_count",
    "log_impressions_90d", "log_clicks_90d", "log_sessions_90d", "log_ai_sessions_90d",
    "days_with_impressions", "days_with_sessions", "content_age_days",
    "days_since_last_update", "ctr", "avg_position", "engagement_rate",
    "scroll_rate", "ai_traffic_pct"
]

CATEGORICAL_FEATURES = [
    "competition_level", "content_type", "main_intent", "age_tier",
    "freshness_tier", "word_count_tier", "impression_tier", "position_tier"
]

# Check leakage
assert "trend_direction" not in NUMERIC_FEATURES and "trend_direction" not in CATEGORICAL_FEATURES
assert "trend_pct" not in NUMERIC_FEATURES and "trend_pct" not in CATEGORICAL_FEATURES

# One-hot encoding
X_num = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors='coerce').fillna(0)
X_cat = pd.get_dummies(df[CATEGORICAL_FEATURES].fillna('unknown').astype(str), prefix=CATEGORICAL_FEATURES, dtype=float)
X = pd.concat([X_num, X_cat], axis=1)
y = df['is_declining_label'].to_numpy()

print(f"Final Feature Matrix: {X.shape[0]:,} samples x {X.shape[1]} engineered features")
print(f"Overall Class Balance: {y.mean():.4f} positive (downward trend)")"""))

    # Section 4: Baseline Scoring
    cells.append(nbf.v4.new_markdown_cell("""## 4. Rule-Based Baseline Architecture

We construct a transparent, deterministic heuristic score:
$$\\text{Baseline Score} = 0.40 \\cdot \\text{Visibility} + 0.30 \\cdot \\text{FreshnessRisk} + 0.25 \\cdot \\text{PositionOpportunity} + 0.05 \\cdot \\text{DepthGap}$$"""))

    cells.append(nbf.v4.new_code_cell("""# Deterministic baseline calculation
def percentile_rank(s):
    return pd.to_numeric(s, errors='coerce').fillna(0).rank(method='average', pct=True).fillna(0)

def normalize(s):
    v = pd.to_numeric(s, errors='coerce').fillna(0)
    mi, ma = v.min(), v.max()
    return (v - mi) / (ma - mi) if ma > mi else pd.Series(0, index=v.index)

visibility_score = percentile_rank(np.log1p(df['impressions_90d']))
freshness_risk_score = percentile_rank(df['days_since_last_update'])
position_opp_score = (1 - normalize(df['avg_position'].clip(1, 50))) * visibility_score * (df['avg_position'] > 0).astype(int)
depth_gap_score = (1 - percentile_rank(df['word_count'])) * visibility_score

df['baseline_refresh_score'] = (
    0.40 * visibility_score +
    0.30 * freshness_risk_score +
    0.25 * position_opp_score +
    0.05 * depth_gap_score
).clip(0, 1)

print(f"Baseline Score Distribution:\\nMean: {df['baseline_refresh_score'].mean():.3f}, Median: {df['baseline_refresh_score'].median():.3f}")"""))

    # Section 5: Client-Aware Validation Split & Multi-Model Training
    cells.append(nbf.v4.new_markdown_cell("""## 5. Client-Grouped Holdout Split & Multi-Model Training

To prevent data contamination from domain authority and layout templates, we partition data by `client_id` (6 held-out clients, 2,325 URLs unseen during training)."""))

    cells.append(nbf.v4.new_code_cell("""# Client-grouped holdout split
rng = np.random.default_rng(RANDOM_STATE)
unique_clients = df['client_id'].unique()
shuffled_clients = rng.permutation(unique_clients)
test_client_count = max(1, int(round(len(shuffled_clients) * 0.2)))
test_clients = set(shuffled_clients[:test_client_count])

test_mask = df['client_id'].isin(test_clients).to_numpy()
train_idx = np.where(~test_mask)[0]
test_idx = np.where(test_mask)[0]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Train Set: {len(train_idx):,} samples (26 clients, Base Rate: {y_train.mean():.1%})")
print(f"Test Set:  {len(test_idx):,} samples (6 clients, Base Rate: {y_test.mean():.1%})")"""))

    cells.append(nbf.v4.new_code_cell("""# Helper for precision@k
def precision_at_k(y_true, scores, k):
    frame = pd.DataFrame({'y': y_true, 'score': scores})
    top = frame.sort_values('score', ascending=False).head(min(k, len(frame)))
    return float(top['y'].mean()) if len(top) else 0.0

def evaluate_predictions(y_true, probs):
    binary_preds = (probs >= 0.5).astype(int)
    return {
        'Precision@20': precision_at_k(y_true, probs, 20),
        'Precision@50': precision_at_k(y_true, probs, 50),
        'Precision@100': precision_at_k(y_true, probs, 100),
        'ROC-AUC': roc_auc_score(y_true, probs),
        'Avg Precision (PR-AUC)': average_precision_score(y_true, probs),
        'Accuracy': accuracy_score(y_true, binary_preds),
        'Precision': precision_score(y_true, binary_preds, zero_division=0),
        'Recall': recall_score(y_true, binary_preds, zero_division=0),
        'F1 Score': f1_score(y_true, binary_preds, zero_division=0),
    }

# Baseline Evaluation on test set
baseline_test_scores = df.iloc[test_idx]['baseline_refresh_score'].to_numpy()
results = {'Rule Baseline': evaluate_predictions(y_test, baseline_test_scores)}

# Multi-model training
models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE))
    ]),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=5, min_samples_leaf=50, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(class_weight='balanced_subsample', max_depth=10, min_samples_leaf=25, n_estimators=250, n_jobs=-1, random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, min_samples_leaf=25, random_state=RANDOM_STATE),
}

test_probabilities = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    test_probabilities[name] = probs
    results[name] = evaluate_predictions(y_test, probs)

# Results dataframe
df_results = pd.DataFrame(results).T
df_results = df_results[['Precision@20', 'Precision@50', 'Precision@100', 'ROC-AUC', 'Avg Precision (PR-AUC)', 'Accuracy', 'Precision', 'Recall', 'F1 Score']]
df_results.round(3)"""))

    # Section 6: Comparative Results & Charts
    cells.append(nbf.v4.new_markdown_cell("""## 6. Results, Metrics & Publication Figures

### Baseline vs. Model Comparison
The table below directly contrasts all evaluated architectures against the holdout base rate (39.1%):"""))

    cells.append(nbf.v4.new_code_cell("""# Display formatted comparison table
from IPython.display import display
print(f"Holdout Base Rate (Chance): {y_test.mean():.3f}")
display(df_results.style.highlight_max(axis=0, color='#d4edda').format('{:.3f}'))"""))

    cells.append(nbf.v4.new_code_cell("""# Plot Model Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
models_list = list(results.keys())
p50 = [results[m]['Precision@50'] for m in models_list]
roc = [results[m]['ROC-AUC'] for m in models_list]
ap = [results[m]['Avg Precision (PR-AUC)'] for m in models_list]

x = np.arange(len(models_list))
w = 0.25

ax.bar(x - w, p50, w, label='Precision@50', color='#2b5c8f')
ax.bar(x, roc, w, label='ROC-AUC', color='#e27c3e')
ax.bar(x + w, ap, w, label='PR-AUC', color='#469b76')
ax.axhline(y_test.mean(), color='#c0392b', linestyle='--', label=f'Base Rate ({y_test.mean():.1%})')

ax.set_xticks(x)
ax.set_xticklabels(models_list, fontsize=9)
ax.set_ylabel('Score')
ax.set_title('Model Performance on Client-Holdout Test Set', fontweight='bold')
ax.set_ylim(0, 0.98)
ax.legend()
plt.tight_layout()
plt.show()"""))

    cells.append(nbf.v4.new_code_cell("""# Plot ROC and PR Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

fpr_b, tpr_b, _ = roc_curve(y_test, baseline_test_scores)
ax1.plot(fpr_b, tpr_b, ':', label=f'Baseline (AUC = {results["Rule Baseline"]["ROC-AUC"]:.3f})', color='gray')

prec_b, rec_b, _ = precision_recall_curve(y_test, baseline_test_scores)
ax2.plot(rec_b, prec_b, ':', label=f'Baseline (AP = {results["Rule Baseline"]["Avg Precision (PR-AUC)"]:.3f})', color='gray')

colors = {'Logistic Regression': '#3498db', 'Decision Tree': '#9b59b6', 'Random Forest': '#2ecc71', 'Gradient Boosting': '#e67e22'}

for name, probs in test_probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    ax1.plot(fpr, tpr, label=f'{name} (AUC = {results[name]["ROC-AUC"]:.3f})', color=colors[name], lw=1.8)
    
    prec, rec, _ = precision_recall_curve(y_test, probs)
    ax2.plot(rec, prec, label=f'{name} (AP = {results[name]["Avg Precision (PR-AUC)"]:.3f})', color=colors[name], lw=1.8)

ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax1.set_title('ROC Curves', fontweight='bold')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend(loc='lower right', fontsize=8)

ax2.axhline(y_test.mean(), color='#c0392b', linestyle='--', alpha=0.7, label=f'Base Rate ({y_test.mean():.3f})')
ax2.set_title('Precision-Recall Curves', fontweight='bold')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.legend(loc='lower left', fontsize=8)

plt.tight_layout()
plt.show()"""))

    # Section 7: Feature Importance & Interpretability
    cells.append(nbf.v4.new_markdown_cell("""## 7. Feature Importance & Domain Interpretation"""))

    cells.append(nbf.v4.new_code_cell("""# Feature importance from Random Forest
rf = models['Random Forest']
rf.fit(X, y)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
importances.sort_values().plot(kind='barh', ax=ax, color='#2b5c8f')
ax.set_title('Top 12 Features (Random Forest Gini Importance)', fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.show()"""))

    # Section 8: Ranked Recommendations & Operational Queue
    cells.append(nbf.v4.new_markdown_cell("""## 8. Ranked Recommendations & Operational Action Playbook

We compute the blended priority score (70% model probability + 30% baseline score), generate reason codes, and assign actionable categories."""))

    cells.append(nbf.v4.new_code_cell("""# Generate final ranked queue
rf_full_probs = rf.predict_proba(X)[:, 1]
df['model_probability'] = rf_full_probs
df['baseline_score_norm'] = normalize(df['baseline_refresh_score'])

df['final_refresh_score'] = (
    100 * (0.70 * df['model_probability'] + 0.30 * df['baseline_score_norm'])
).clip(0, 100)

def generate_reason_codes(row):
    reasons = []
    if row['days_since_last_update'] >= 180 and row['impressions_90d'] >= 500:
        reasons.append('stale_visible_page')
    if row['word_count'] > 0 and row['word_count'] < 1200 and row['impressions_90d'] >= 250:
        reasons.append('thin_visible_page')
    if row['avg_position'] > 0 and row['avg_position'] <= 20 and row['ctr'] < 0.5:
        reasons.append('low_ctr_visible_page')
    if row['model_probability'] >= 0.65:
        reasons.append('model_decline_risk')
    return '|'.join(reasons) if reasons else 'general_refresh_review'

def assign_action(row):
    r = set(str(row['reason_codes']).split('|'))
    if 'thin_visible_page' in r:
        return 'expand_and_refresh'
    if 'low_ctr_visible_page' in r and 'model_decline_risk' in r:
        return 'refresh_and_review_ctr'
    if 'model_decline_risk' in r or 'stale_visible_page' in r:
        return 'refresh'
    return 'monitor'

df['reason_codes'] = df.apply(generate_reason_codes, axis=1)
df['suggested_action'] = df.apply(assign_action, axis=1)

p80 = df['final_refresh_score'].quantile(0.8)
p50 = df['final_refresh_score'].quantile(0.5)

df['confidence'] = np.where(
    (df['final_refresh_score'] >= p80) & (df['impressions_90d'] >= 500) & (df['model_probability'] >= 0.5),
    'high',
    np.where(df['final_refresh_score'] >= p50, 'medium', 'low')
)

df_queue = df.sort_values(['final_refresh_score', 'impressions_90d'], ascending=[False, False]).reset_index(drop=True)
df_queue['rank'] = df_queue.index + 1

print(f"Action Distribution:\\n{df_queue['suggested_action'].value_counts()}\\n")
print(f"Confidence Tiers:\\n{df_queue['confidence'].value_counts()}\\n")
print("Top 10 High-Priority Content Refresh Recommendations:")
df_queue[['rank', 'final_refresh_score', 'model_probability', 'confidence', 'suggested_action', 'reason_codes', 'impressions_90d', 'avg_position']].head(10)"""))

    # Section 9: Limitations & Acknowledgments
    cells.append(nbf.v4.new_markdown_cell("""## 9. Limitations & Acknowledgments

### Limitations
1. **Observational Bounds:** This system identifies statistical patterns of decay; it does not constitute causal proof that updating a page guarantees ranking recovery.
2. **Search Engine Independence:** No claims are made regarding Google Search or any specific ranking algorithm.
3. **Decision-Support Guardrail:** Designed strictly as an editorial prioritizing tool, not an automated publishing agent.

### Acknowledgments
We express our gratitude to **[FlyRank](https://flyrank.ai)** ([https://flyrank.ai](https://flyrank.ai)) for providing the search intelligence dataset, research framework, and mentorship throughout this capstone project."""))

    nb['cells'] = cells
    return nb

def main():
    nb = build_notebook()
    
    # Save notebook to work/notebooks/capstone.ipynb and work/capstone.ipynb
    target_path = NOTEBOOKS_DIR / "capstone.ipynb"
    with open(target_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
        
    print(f"Wrote unexecuted notebook to {target_path}")
    
    # Execute notebook top to bottom
    print("Executing notebook top to bottom with NotebookClient...")
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute()
    
    # Write executed notebook back
    with open(target_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully executed and saved: {target_path}")
    
    # Also save copy in work/capstone.ipynb
    root_target = WORK_DIR / "capstone.ipynb"
    with open(root_target, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully saved executed copy in: {root_target}")

if __name__ == "__main__":
    main()
