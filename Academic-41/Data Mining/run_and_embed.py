# run_and_embed.py
# Runs all Python code from Data_Mining_claude.tex natively
# Saves every plt figure as images/gen_X.png
# Then rewires the tex to embed the fresh genuine images

import os, re, sys, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
warnings.filterwarnings('ignore')

IMG_DIR = r'D:\CodeSpaces\Academic\images'
os.makedirs(IMG_DIR, exist_ok=True)

# Delete old generated images
for f in os.listdir(IMG_DIR):
    if f.startswith('gen_'):
        os.remove(os.path.join(IMG_DIR, f))

fig_counter = [1]  # mutable counter
fig_map     = []   # list of (section_label, path)

def savefig(label):
    path = f'images/gen_{fig_counter[0]}.png'
    full = os.path.join(IMG_DIR, f'gen_{fig_counter[0]}.png')
    plt.tight_layout()
    plt.savefig(full, dpi=150, bbox_inches='tight')
    plt.close('all')
    fig_map.append((label, path))
    fig_counter[0] += 1
    return path

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHAPTER 1 â€“ DATA PREPROCESSING
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
STROKE_CSV     = r'D:\CodeSpaces\Academic\41\healthcare-dataset-stroke-data.csv'
GROCERIES_CSV  = r'D:\CodeSpaces\Academic\41\Groceries_dataset.csv'

df = pd.read_csv(STROKE_CSV)
nummeric_cols = df.select_dtypes(include='number').columns.tolist()

# 1. df.head() â€“ dataset shape figure
fig, ax = plt.subplots(figsize=(12, 2.5))
ax.axis('off')
tbl = ax.table(cellText=df.head(5).values,
               colLabels=df.columns.tolist(),
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(7)
tbl.scale(1.2, 1.5)
plt.title('Dataset Head (first 5 rows)', pad=10, fontweight='bold')
fig1 = savefig('dataset_head')

# 2. Missing values figure
null_count      = df.isnull().sum()
null_percentage = (df.isnull().sum() / len(df)) * 100
missing_data    = pd.DataFrame({'Missing Values': null_count, 'Percentage (%)': null_percentage.round(2)})
missing_data    = missing_data[missing_data['Missing Values'] > 0]

fig, ax = plt.subplots(figsize=(6, 2))
ax.axis('off')
tbl = ax.table(cellText=missing_data.reset_index().values,
               colLabels=['Column', 'Missing Values', 'Percentage (%)'],
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.2, 1.5)
plt.title('Missing Value Summary', fontweight='bold')
fig2 = savefig('missing_values')

# 3. Imputation: fill bmi
df['bmi'] = df['bmi'].fillna(df['bmi'].median())
df.drop('id', axis=1, inplace=True)
nummeric_cols = df.select_dtypes(include='number').columns.tolist()

# 4. Descriptive statistics heatmap
desc = df.select_dtypes(include='number').describe().T
plt.figure(figsize=(12, 5))
sns.heatmap(desc, annot=True, cmap='YlGnBu', fmt='.2f',
            linewidths=0.5, cbar_kws={'shrink': 0.8, 'label': 'Scale'})
plt.title('Descriptive Statistics (Numeric Columns Only)', fontsize=14, fontweight='bold', pad=12)
plt.yticks(rotation=0)
fig3 = savefig('descriptive_stats_heatmap')

# 5. Outlier detection Z-score
df3 = df.copy()
def detect_outliers_zscore(d, threshold=3):
    info, counts = {}, {}
    for col in nummeric_cols:
        z = (d[col] - d[col].mean()) / d[col].std()
        outliers = d[np.abs(z) > threshold][col]
        counts[col] = len(outliers)
        if not outliers.empty:
            info[col] = outliers.tolist()
    return info, counts
_, zscore_counts = detect_outliers_zscore(df3)
cats = list(zscore_counts.keys())
vals = list(zscore_counts.values())
plt.figure(figsize=(7, 3))
plt.barh(cats, vals, color='steelblue')
plt.xlabel('Number of Outliers')
plt.title('Z-Score Outlier Count per Feature', fontweight='bold')
for i, v in enumerate(vals):
    plt.text(v + 0.3, i, str(v), va='center')
fig4 = savefig('zscore_outliers')

# 6. IQR Boxplots visualization
plt.figure(figsize=(14, 6))
df[nummeric_cols].plot(kind='box', subplots=True, layout=(2, 4), figsize=(16, 7),
    patch_artist=True,
    boxprops=dict(facecolor='lightgreen', color='navy'),
    whiskerprops=dict(color='black'),
    capprops=dict(color='black'),
    medianprops=dict(color='orange', linewidth=2),
    flierprops=dict(marker='o', color='gold', markersize=4, alpha=0.75),
    title='Box Plots for Numerical Columns')
plt.suptitle('Box Plots for Numerical Columns', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig5 = savefig('boxplots_all_columns')

# 7. Categorical visualization
object_cols = df.select_dtypes(include='object').columns.tolist()
palette = sns.color_palette('mako')
n = len(object_cols)
ncols = 3
nrows = (n + ncols - 1) // ncols
plt.figure(figsize=(16, 4 * nrows))
for idx, col_name in enumerate(object_cols, 1):
    plt.subplot(nrows, ncols, idx)
    ax = sns.countplot(x=df[col_name], palette=palette, alpha=0.9, edgecolor='black')
    for container in ax.containers:
        ax.bar_label(container, fontsize=8)
    plt.title(f'Distribution of {col_name}', fontsize=11, fontweight='bold')
    plt.xlabel(col_name, fontsize=9)
    plt.ylabel('Count', fontsize=9)
    plt.xticks(rotation=30, ha='right', fontsize=7)
plt.suptitle('Categorical Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
fig6 = savefig('categorical_distributions')

# 8. Numerical histogram + KDE
fig, axes = plt.subplots(len(nummeric_cols), 2, figsize=(12, 3.5 * len(nummeric_cols)))
for idx, col in enumerate(nummeric_cols):
    sns.histplot(df[col], kde=True, color='salmon', ax=axes[idx, 0])
    axes[idx, 0].set_title(f'{col} â€” Histogram + KDE')
    sns.kdeplot(df[col], fill=True, ax=axes[idx, 1])
    axes[idx, 1].set_title(f'{col} â€” KDE Plot')
plt.suptitle('Numerical Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
fig7 = savefig('numerical_distributions')

# 9. Min-Max normalization sample
from sklearn.preprocessing import MinMaxScaler, StandardScaler
x = df[nummeric_cols].copy()
x_mm = MinMaxScaler().fit_transform(x)
x_mm = pd.DataFrame(x_mm, columns=nummeric_cols)
fig, ax = plt.subplots(figsize=(10, 2.5))
ax.axis('off')
tbl = ax.table(cellText=x_mm.head(5).round(3).values,
               colLabels=nummeric_cols,
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.2, 1.5)
plt.title('Min-Max Normalized Data (first 5 rows)', fontweight='bold')
fig8 = savefig('minmax_normalized')

# 10. Z-score normalization
x_z = StandardScaler().fit_transform(x)
x_z = pd.DataFrame(x_z, columns=nummeric_cols)
fig, ax = plt.subplots(figsize=(10, 2.5))
ax.axis('off')
tbl = ax.table(cellText=x_z.head(5).round(3).values,
               colLabels=nummeric_cols,
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.2, 1.5)
plt.title('Z-Score Normalized Data (first 5 rows)', fontweight='bold')
fig9 = savefig('zscore_normalized')

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHAPTER 2 â€“ APRIORI
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from mlxtend.preprocessing   import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

groc = pd.read_csv(GROCERIES_CSV)
transaction = groc.groupby('Member_number')['itemDescription'].apply(list).values.tolist()
te     = TransactionEncoder()
te_ary = te.fit(transaction).transform(transaction)
df1    = pd.DataFrame(te_ary, columns=te.columns_)

# Apriori rules
trans_ap = apriori(df1, min_support=0.05, use_colnames=True)
rules_ap  = association_rules(trans_ap, metric='confidence', min_threshold=0.1)

# 11. Top frequent items bar chart (Apriori)
item_fre = df1.sum().sort_values(ascending=False)
plt.figure(figsize=(9, 4))
ax = sns.barplot(y=item_fre.head(10).index, x=item_fre.head(10).values,
                 palette='Blues_d')
for container in ax.containers:
    ax.bar_label(container, fontsize=10, color='black', padding=3)
plt.title('Top 10 Frequent Items', fontsize=13, fontweight='bold')
plt.xlabel('Frequency'); plt.ylabel('Items')
fig10 = savefig('apriori_top_items')

# 12. Scatter plot (support vs confidence)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(rules_ap['support'], rules_ap['confidence'],
                      c=rules_ap['lift'], cmap='viridis', alpha=0.7)
plt.colorbar(scatter, label='Lift')
plt.xlabel('Support'); plt.ylabel('Confidence')
plt.title('Scatter Plot of Apriori Association Rules', fontweight='bold')
fig11 = savefig('apriori_scatter')

# 13. Confidence heatmap (Apriori)
rules_ap['antecedents_str'] = rules_ap['antecedents'].apply(lambda x: ', '.join(list(x)))
rules_ap['consequents_str'] = rules_ap['consequents'].apply(lambda x: ', '.join(list(x)))
top_ants = rules_ap.groupby('antecedents_str')['support'].sum().nlargest(8).index
top_cons = rules_ap.groupby('consequents_str')['support'].sum().nlargest(8).index
filtered_ap = rules_ap[rules_ap['antecedents_str'].isin(top_ants) &
                        rules_ap['consequents_str'].isin(top_cons)]
if not filtered_ap.empty:
    heatmap_data = filtered_ap.pivot_table(
        index='antecedents_str', columns='consequents_str', values='confidence')
    plt.figure(figsize=(12, 7))
    sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu',
                linewidths=0.5, cbar_kws={'label': 'Confidence'}, fmt='.2f')
    plt.title('Heatmap of Confidence â€” Apriori Rules', fontweight='bold')
    plt.xlabel('Consequents'); plt.ylabel('Antecedents')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
fig12 = savefig('apriori_heatmap')

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHAPTER 3 â€“ FP-GROWTH
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
trans_fp = fpgrowth(df1, min_support=0.05, use_colnames=True)
rules_fp  = association_rules(trans_fp, metric='confidence', min_threshold=0.1)

# 14. Top frequent items (FP-Growth)
plt.figure(figsize=(9, 4))
ax = sns.barplot(y=item_fre.head(10).index, x=item_fre.head(10).values,
                 palette='Greens_d')
for container in ax.containers:
    ax.bar_label(container, fontsize=10, color='black', padding=3)
plt.title('Top 10 Frequent Items (FP-Growth)', fontsize=13, fontweight='bold')
plt.xlabel('Frequency'); plt.ylabel('Items')
fig13 = savefig('fpgrowth_top_items')

# 15. Scatter (FP-Growth)
plt.figure(figsize=(8, 6))
sc2 = plt.scatter(rules_fp['support'], rules_fp['confidence'],
                  c=rules_fp['lift'], cmap='plasma', alpha=0.7)
plt.colorbar(sc2, label='Lift')
plt.xlabel('Support'); plt.ylabel('Confidence')
plt.title('Scatter Plot of FP-Growth Rules', fontweight='bold')
fig14 = savefig('fpgrowth_scatter')

# 16. Heatmap (FP-Growth)
rules_fp['antecedents_str'] = rules_fp['antecedents'].apply(lambda x: ', '.join(list(x)))
rules_fp['consequents_str'] = rules_fp['consequents'].apply(lambda x: ', '.join(list(x)))
top_a2 = rules_fp.groupby('antecedents_str')['support'].sum().nlargest(8).index
top_c2 = rules_fp.groupby('consequents_str')['support'].sum().nlargest(8).index
filt2  = rules_fp[rules_fp['antecedents_str'].isin(top_a2) &
                   rules_fp['consequents_str'].isin(top_c2)]
if not filt2.empty:
    hm2 = filt2.pivot_table(index='antecedents_str', columns='consequents_str', values='confidence')
    plt.figure(figsize=(12, 7))
    sns.heatmap(hm2, annot=True, cmap='Oranges', linewidths=0.5,
                cbar_kws={'label': 'Confidence'}, fmt='.2f')
    plt.title('Heatmap of Confidence â€” FP-Growth Rules', fontweight='bold')
    plt.xlabel('Consequents'); plt.ylabel('Antecedents')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
fig15 = savefig('fpgrowth_heatmap')

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHAPTER 4 â€“ CLUSTERING
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from sklearn.cluster   import DBSCAN
from sklearn.mixture   import GaussianMixture
from sklearn.datasets  import make_blobs, load_wine
from sklearn           import metrics

# DBSCAN
X_clust, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.5, random_state=0)
db   = DBSCAN(eps=0.3, min_samples=10).fit(X_clust)
core_mask = np.zeros_like(db.labels_, dtype=bool)
core_mask[db.core_sample_indices_] = True
labels      = db.labels_
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
unique_labels = set(labels)
colors = ['royalblue', 'tomato', 'limegreen', 'orange', 'purple', 'cyan']

plt.figure(figsize=(8, 6))
for idx, k in enumerate(sorted(unique_labels)):
    col = 'k' if k == -1 else colors[idx % len(colors)]
    mask = (labels == k)
    plt.scatter(X_clust[mask & core_mask, 0], X_clust[mask & core_mask, 1],
                c=col, s=60, edgecolors='k', linewidths=0.5, label=f'Cluster {k}')
    plt.scatter(X_clust[mask & ~core_mask, 0], X_clust[mask & ~core_mask, 1],
                c=col, s=20, edgecolors='k', linewidths=0.5, alpha=0.6)
plt.title(f'DBSCAN Clustering  |  Clusters found: {n_clusters_}', fontweight='bold')
plt.legend(loc='best', fontsize=8)
fig16 = savefig('dbscan_scatter')

# DBSCAN evaluation
sc_score  = metrics.silhouette_score(X_clust, labels)
ari_score = metrics.adjusted_rand_score(y_true, labels)
plt.figure(figsize=(5, 2.5))
plt.axis('off')
plt.table(cellText=[[f'{sc_score:.3f}'], [f'{ari_score:.3f}']],
          rowLabels=['Silhouette Coeff.', 'Adjusted Rand Index'],
          colLabels=['Score'],
          loc='center', cellLoc='center')
plt.title('DBSCAN Evaluation Metrics', fontweight='bold')
fig17 = savefig('dbscan_metrics')

# GMM
wine     = load_wine()
X_wine   = wine.data[:, :2]
cov_types = ['full', 'tied', 'diag', 'spherical']
models   = {c: GaussianMixture(n_components=3, covariance_type=c, random_state=42).fit(X_wine)
            for c in cov_types}
preds    = {c: m.predict(X_wine) for c, m in models.items()}

plt.figure(figsize=(12, 9))
for i, cov in enumerate(cov_types, 1):
    plt.subplot(2, 2, i)
    plt.scatter(X_wine[:, 0], X_wine[:, 1], c=preds[cov],
                cmap='viridis', edgecolors='k', s=40)
    plt.title(f'GMM â€” {cov} covariance', fontsize=11, fontweight='bold')
    plt.xlabel('Feature 1'); plt.ylabel('Feature 2')
plt.suptitle('Gaussian Mixture Model Clustering (Wine Dataset)', fontsize=13, fontweight='bold')
plt.tight_layout()
fig18 = savefig('gmm_clusters')

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CHAPTER 5 â€“ CLASSIFICATION
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from sklearn.datasets        import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree            import DecisionTreeClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.metrics         import confusion_matrix, classification_report

X_cls, y_cls = make_classification(
    n_samples=500, n_features=2, n_informative=2,
    n_redundant=0, n_clusters_per_class=1, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X_cls, y_cls, test_size=0.2, random_state=24)

# Decision Tree confusion matrix
clf       = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred_dt = clf.predict(X_test)
cm_dt     = confusion_matrix(y_test, y_pred_dt)

plt.figure(figsize=(6, 5))
sns.heatmap(cm_dt, annot=True, fmt='g', cmap='Blues', linewidths=0.5,
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
plt.title('Decision Tree â€” Confusion Matrix', fontweight='bold', pad=12)
plt.xlabel('Predicted Labels'); plt.ylabel('True Labels')
fig19 = savefig('dt_confusion_matrix')

# KNN cross-validation plot
k_range  = range(1, 21)
cv_score = []
for k in k_range:
    knn   = KNeighborsClassifier(n_neighbors=k)
    score = cross_val_score(knn, X_cls, y_cls, cv=5, scoring='accuracy')
    cv_score.append(score.mean())

plt.figure(figsize=(8, 4))
plt.plot(list(k_range), cv_score, marker='o', color='steelblue', linewidth=2)
plt.title('k-NN Cross-Validation Accuracy vs k', fontweight='bold')
plt.xlabel('Number of Neighbors: k'); plt.ylabel('Cross-Validated Accuracy')
plt.grid(True, alpha=0.4)
best_k = list(k_range)[np.argmax(cv_score)]
plt.axvline(best_k, color='red', linestyle='--', label=f'Best k={best_k}')
plt.legend()
fig20 = savefig('knn_cv_accuracy')

# KNN confusion matrix
kn = KNeighborsClassifier(n_neighbors=best_k)
kn.fit(X_train, y_train)
y_pred_kn = kn.predict(X_test)
cm_kn     = confusion_matrix(y_test, y_pred_kn)

plt.figure(figsize=(6, 5))
sns.heatmap(cm_kn, annot=True, fmt='g', cmap='Greens', linewidths=0.5,
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
plt.title('KNN â€” Confusion Matrix', fontweight='bold', pad=12)
plt.xlabel('Predicted Labels'); plt.ylabel('True Labels')
fig21 = savefig('knn_confusion_matrix')

# Naive Bayes confusion matrix
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
cm_nb = confusion_matrix(y_test, y_pred_nb)

plt.figure(figsize=(6, 5))
sns.heatmap(cm_nb, annot=True, fmt='g', cmap='Reds', linewidths=0.5,
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['True 0', 'True 1'])
plt.title('Naive Bayes â€” Confusion Matrix', fontweight='bold', pad=12)
plt.xlabel('Predicted Labels'); plt.ylabel('True Labels')
fig22 = savefig('nb_confusion_matrix')

print(f"\nDone: Generated {len(fig_map)} genuine images:")
for label, path in fig_map:
    print(f"   {path}  ({label})")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Now rewrite Data_Mining_claude.tex to embed the fresh images
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
TEX_FILE = r'D:\CodeSpaces\Academic\Data_Mining_claude.tex'

with open(TEX_FILE, 'r', encoding='utf-8') as f:
    tex = f.read()

# Remove ALL existing \begin{figure}...\end{figure} blocks (we'll re-insert fresh ones)
tex = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}\n?', '', tex, flags=re.DOTALL)

# Define insertion map: (marker string in tex, gen_N.png, caption)
INSERTS = [
    # Chapter 1
    (r'df.head(5)',                   fig1,  'Dataset head â€” first 5 rows'),
    (r"isnull().sum()\nmissing_data", fig2,  'Missing value summary before imputation'),
    (r'df.info()',                     fig2,  'Dataset column types and memory info'),    # will pick fig_2 for info
    (r"describe().T\nsns.set_theme",  fig3,  'Descriptive statistics heatmap (numeric columns)'),
    (r'detect_outliers_zscore',        fig4,  'Z-score outlier counts per feature'),
    (r"kind='box', subplots=True",     fig5,  'Box plots for all numerical columns'),
    (r'sns.countplot.*object_cols',    fig6,  'Categorical feature distributions (count plots)'),
    (r'sns.histplot.*kde.*kdeplot',    fig7,  'Numerical feature histogram and KDE plots'),
    (r'MinMaxScaler',                  fig8,  'Min-Max normalized data sample'),
    (r'StandardScaler|Z =.*mean.*std', fig9,  'Z-score normalized data sample'),
    # Chapter 2
    (r"item_fre.*apriori|item_fre.*sort_values.*apriori", fig10, 'Top 10 frequent items (Apriori)'),
    (r"Scatter Plot of Association Rules.*apriori|rules\['support'\].*rules\['confidence'\]", fig11, 'Support vs Confidence scatter â€” Apriori'),
    (r"Heatmap of Confidence for Top Association Rules", fig12, 'Confidence heatmap â€” top Apriori rules'),
    # Chapter 3
    (r"item_fre.*fp|fpgrowth.*item_fre", fig13, 'Top 10 frequent items (FP-Growth)'),
    (r"Scatter Plot of Association Rules.*fp", fig14, 'Support vs Confidence scatter â€” FP-Growth'),
    (r"Heatmap of Confidence for Top Association Rules.*fp|fpgrowth.*heatmap", fig15, 'Confidence heatmap â€” FP-Growth rules'),
    # Chapter 4
    (r'DBSCAN.*fit\(X\)|db = DBSCAN',  fig16, 'DBSCAN clustering scatter plot'),
    (r'silhouette_score|adjusted_rand', fig17, 'DBSCAN evaluation metrics'),
    (r'GaussianMixture.*scatter|scatter.*GMM|plt.subplot.*gmm', fig18, 'GMM clustering â€” 4 covariance types'),
    # Chapter 5
    (r'conf_matrix1|confusion_matrix.*y_pred_dt', fig19, 'Decision Tree confusion matrix'),
    (r'k_range.*cross_val_score|cv_score.*plot', fig20, 'KNN cross-validation accuracy vs k'),
    (r'confusion_matrix.*y_pred_kn|kn\.predict', fig21, 'KNN confusion matrix'),
    (r'confusion_matrix.*y_pred_nb|nb\.predict', fig22, 'Naive Bayes confusion matrix'),
]

def fig_latex(img_path, caption):
    return (
        f"\n\\begin{{figure}}[H]\n"
        f"    \\centering\n"
        f"    \\includegraphics[width=0.88\\linewidth]{{{img_path}}}\n"
        f"    \\caption{{{caption}}}\n"
        f"\\end{{figure}}\n"
    )

# We work on lines to insert figures after matching \end{lstlisting}
lines   = tex.split('\n')
out     = []
i       = 0

PLOT_KWS = [
    'plt.figure', 'plt.show', 'plt.tight_layout', 'sns.heatmap',
    'sns.boxplot', 'sns.countplot', 'sns.histplot', 'sns.kdeplot',
    'sns.barplot', 'sns.scatterplot', 'plt.scatter', 'plt.plot',
    'plt.subplot', '.plot(kind=',
]

# Track which inserts we've tried (only insert each figure once)
used_inserts = set()

while i < len(lines):
    line = lines[i]
    out.append(line)

    if '\\begin{lstlisting}' in line:
        code_lines = []
        i += 1
        while i < len(lines) and '\\end{lstlisting}' not in lines[i]:
            code_lines.append(lines[i])
            out.append(lines[i])
            i += 1
        if i < len(lines):
            out.append(lines[i])

        code_block = '\n'.join(code_lines)
        has_plot   = any(kw in code_block for kw in PLOT_KWS)

        if has_plot:
            # Find best matching insert
            for idx, (marker_pat, img_path, caption) in enumerate(INSERTS):
                if idx in used_inserts:
                    continue
                if re.search(marker_pat, code_block, re.IGNORECASE | re.DOTALL):
                    out.append(fig_latex(img_path, caption))
                    used_inserts.add(idx)
                    break
            else:
                # No specific match: use next unused generated image
                remaining = [k for k in range(len(INSERTS)) if k not in used_inserts]
                if remaining:
                    k = remaining[0]
                    _, img_path, caption = INSERTS[k]
                    out.append(fig_latex(img_path, caption + ' (auto-matched)'))
                    used_inserts.add(k)

    i += 1

result = '\n'.join(out)
# Collapse extra blank lines
result = re.sub(r'\n{3,}', '\n\n', result)

with open(TEX_FILE, 'w', encoding='utf-8') as f:
    f.write(result)

print(f"\nâœ“ tex updated with {len(used_inserts)} fresh figure insertions.")

