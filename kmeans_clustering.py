"""
K-Means Clustering on Mall Customers Dataset
Internship Project: Customer Segmentation based on Purchase History
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────
import os

# ── Path: looks for the CSV next to this script, or update the path below ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, 'Mall_Customers.csv')

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"\n[ERROR] Could not find Mall_Customers.csv at:\n  {CSV_PATH}\n"
        "Please place Mall_Customers.csv in the same folder as this script,\n"
        "or update CSV_PATH at the top of this file with the full path.\n"
    )

df = pd.read_csv(CSV_PATH)

print("=" * 55)
print("       MALL CUSTOMERS — K-MEANS CLUSTERING")
print("=" * 55)
print(f"\n Dataset Shape : {df.shape[0]} rows × {df.shape[1]} columns")
print(f" Columns       : {list(df.columns)}\n")
print(" First 5 rows:")
print(df.head().to_string(index=False))
print("\n Statistical Summary:")
print(df.describe().round(2).to_string())
print(f"\n Missing Values: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────
# 2. FEATURE SELECTION & PREPROCESSING
# ─────────────────────────────────────────────
# Encode Gender (Male=0, Female=1)
df['Gender_Encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Features used for clustering (purchase-history-style features)
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n Features used for clustering:", features)

# ─────────────────────────────────────────────
# 3. FIND OPTIMAL K — ELBOW + SILHOUETTE
# ─────────────────────────────────────────────
inertias, silhouette_scores = [], []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, km.labels_))

optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\n Optimal K (highest Silhouette Score): {optimal_k}")
print(f" Silhouette Score at K={optimal_k}: {max(silhouette_scores):.4f}")

# ─────────────────────────────────────────────
# 4. FIT FINAL MODEL
# ─────────────────────────────────────────────
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"\n Cluster Distribution:")
print(df['Cluster'].value_counts().sort_index().to_string())

# ─────────────────────────────────────────────
# 5. CLUSTER PROFILES
# ─────────────────────────────────────────────
profile = df.groupby('Cluster')[features + ['Gender_Encoded']].mean().round(2)
profile.columns = ['Avg Age', 'Avg Income (k$)', 'Avg Spending Score', 'Pct Female']
profile['Count'] = df['Cluster'].value_counts().sort_index()
profile['Pct Female'] = (profile['Pct Female'] * 100).round(1)

print("\n Cluster Profiles:")
print(profile.to_string())

# Auto-label clusters based on Income & Spending Score
def label_cluster(row):
    inc = row['Avg Income (k$)']
    spd = row['Avg Spending Score']
    mid_inc = profile['Avg Income (k$)'].median()
    mid_spd = profile['Avg Spending Score'].median()
    if inc >= mid_inc and spd >= mid_spd:
        return 'High Income, High Spend'
    elif inc >= mid_inc and spd < mid_spd:
        return 'High Income, Low Spend'
    elif inc < mid_inc and spd >= mid_spd:
        return 'Low Income, High Spend'
    else:
        return 'Low Income, Low Spend'

profile['Label'] = profile.apply(label_cluster, axis=1)
print("\n Cluster Labels:")
for i, row in profile.iterrows():
    print(f"  Cluster {i}: {row['Label']} — {int(row['Count'])} customers")

# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────
PALETTE = ['#E63946', '#2A9D8F', '#E9C46A', '#264653', '#F4A261',
           '#A8DADC', '#457B9D', '#1D3557', '#6A0572', '#FF6B6B']
colors   = [PALETTE[i] for i in range(optimal_k)]

fig = plt.figure(figsize=(20, 16), facecolor='#0F1117')
fig.suptitle('Mall Customer Segmentation — K-Means Clustering',
             fontsize=22, color='white', fontweight='bold', y=0.98)

cluster_colors = [PALETTE[c] for c in df['Cluster']]

# ── Plot 1: Elbow Curve ──
ax1 = fig.add_subplot(3, 3, 1)
ax1.set_facecolor('#1A1D2E')
ax1.plot(list(K_range), inertias, 'o-', color='#2A9D8F', lw=2.5, ms=7)
ax1.axvline(optimal_k, color='#E63946', ls='--', lw=1.5, label=f'K={optimal_k}')
ax1.set_title('Elbow Curve', color='white', fontsize=13, pad=10)
ax1.set_xlabel('Number of Clusters (K)', color='#AAAAAA')
ax1.set_ylabel('Inertia (WCSS)', color='#AAAAAA')
ax1.tick_params(colors='#AAAAAA')
for spine in ax1.spines.values(): spine.set_color('#333')
ax1.legend(facecolor='#1A1D2E', labelcolor='white', fontsize=9)
ax1.grid(alpha=0.15)

# ── Plot 2: Silhouette Scores ──
ax2 = fig.add_subplot(3, 3, 2)
ax2.set_facecolor('#1A1D2E')
bars = ax2.bar(list(K_range), silhouette_scores,
               color=['#E63946' if k == optimal_k else '#2A9D8F' for k in K_range],
               edgecolor='none', width=0.6)
ax2.set_title('Silhouette Score per K', color='white', fontsize=13, pad=10)
ax2.set_xlabel('K', color='#AAAAAA')
ax2.set_ylabel('Silhouette Score', color='#AAAAAA')
ax2.tick_params(colors='#AAAAAA')
for spine in ax2.spines.values(): spine.set_color('#333')
ax2.grid(alpha=0.15, axis='y')

# ── Plot 3: Income vs Spending Score ──
ax3 = fig.add_subplot(3, 3, 3)
ax3.set_facecolor('#1A1D2E')
for c in range(optimal_k):
    mask = df['Cluster'] == c
    ax3.scatter(df.loc[mask, 'Annual Income (k$)'],
                df.loc[mask, 'Spending Score (1-100)'],
                c=PALETTE[c], s=60, alpha=0.85, label=f'Cluster {c}', edgecolors='none')
# Plot centroids (inverse transform)
centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax3.scatter(centers_orig[:, 1], centers_orig[:, 2],
            c='white', s=180, marker='*', zorder=5, edgecolors='#333', lw=0.5)
ax3.set_title('Income vs Spending Score', color='white', fontsize=13, pad=10)
ax3.set_xlabel('Annual Income (k$)', color='#AAAAAA')
ax3.set_ylabel('Spending Score', color='#AAAAAA')
ax3.tick_params(colors='#AAAAAA')
for spine in ax3.spines.values(): spine.set_color('#333')
ax3.legend(facecolor='#1A1D2E', labelcolor='white', fontsize=8)
ax3.grid(alpha=0.15)

# ── Plot 4: Age vs Spending Score ──
ax4 = fig.add_subplot(3, 3, 4)
ax4.set_facecolor('#1A1D2E')
for c in range(optimal_k):
    mask = df['Cluster'] == c
    ax4.scatter(df.loc[mask, 'Age'],
                df.loc[mask, 'Spending Score (1-100)'],
                c=PALETTE[c], s=60, alpha=0.85, label=f'Cluster {c}', edgecolors='none')
ax4.set_title('Age vs Spending Score', color='white', fontsize=13, pad=10)
ax4.set_xlabel('Age', color='#AAAAAA')
ax4.set_ylabel('Spending Score', color='#AAAAAA')
ax4.tick_params(colors='#AAAAAA')
for spine in ax4.spines.values(): spine.set_color('#333')
ax4.grid(alpha=0.15)

# ── Plot 5: Age vs Annual Income ──
ax5 = fig.add_subplot(3, 3, 5)
ax5.set_facecolor('#1A1D2E')
for c in range(optimal_k):
    mask = df['Cluster'] == c
    ax5.scatter(df.loc[mask, 'Age'],
                df.loc[mask, 'Annual Income (k$)'],
                c=PALETTE[c], s=60, alpha=0.85, label=f'Cluster {c}', edgecolors='none')
ax5.set_title('Age vs Annual Income', color='white', fontsize=13, pad=10)
ax5.set_xlabel('Age', color='#AAAAAA')
ax5.set_ylabel('Annual Income (k$)', color='#AAAAAA')
ax5.tick_params(colors='#AAAAAA')
for spine in ax5.spines.values(): spine.set_color('#333')
ax5.grid(alpha=0.15)

# ── Plot 6: Cluster Size Bar ──
ax6 = fig.add_subplot(3, 3, 6)
ax6.set_facecolor('#1A1D2E')
counts = df['Cluster'].value_counts().sort_index()
ax6.bar([f'C{i}' for i in counts.index], counts.values,
        color=colors[:len(counts)], edgecolor='none', width=0.55)
for i, v in enumerate(counts.values):
    ax6.text(i, v + 1, str(v), ha='center', color='white', fontsize=10, fontweight='bold')
ax6.set_title('Customers per Cluster', color='white', fontsize=13, pad=10)
ax6.set_xlabel('Cluster', color='#AAAAAA')
ax6.set_ylabel('Count', color='#AAAAAA')
ax6.tick_params(colors='#AAAAAA')
for spine in ax6.spines.values(): spine.set_color('#333')
ax6.grid(alpha=0.15, axis='y')

# ── Plot 7: Feature Distribution by Cluster (Box) ──
ax7 = fig.add_subplot(3, 3, 7)
ax7.set_facecolor('#1A1D2E')
bp_data = [df.loc[df['Cluster'] == c, 'Annual Income (k$)'].values for c in range(optimal_k)]
bp = ax7.boxplot(bp_data, patch_artist=True, medianprops=dict(color='white', lw=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color); patch.set_alpha(0.75)
for element in ['whiskers', 'caps', 'fliers']:
    for item in bp[element]: item.set_color('#666')
ax7.set_title('Income Distribution by Cluster', color='white', fontsize=13, pad=10)
ax7.set_xlabel('Cluster', color='#AAAAAA')
ax7.set_ylabel('Annual Income (k$)', color='#AAAAAA')
ax7.set_xticklabels([f'C{i}' for i in range(optimal_k)], color='#AAAAAA')
ax7.tick_params(colors='#AAAAAA')
for spine in ax7.spines.values(): spine.set_color('#333')
ax7.grid(alpha=0.15, axis='y')

# ── Plot 8: Spending Score Distribution ──
ax8 = fig.add_subplot(3, 3, 8)
ax8.set_facecolor('#1A1D2E')
bp_data2 = [df.loc[df['Cluster'] == c, 'Spending Score (1-100)'].values for c in range(optimal_k)]
bp2 = ax8.boxplot(bp_data2, patch_artist=True, medianprops=dict(color='white', lw=2))
for patch, color in zip(bp2['boxes'], colors):
    patch.set_facecolor(color); patch.set_alpha(0.75)
for element in ['whiskers', 'caps', 'fliers']:
    for item in bp2[element]: item.set_color('#666')
ax8.set_title('Spending Score by Cluster', color='white', fontsize=13, pad=10)
ax8.set_xlabel('Cluster', color='#AAAAAA')
ax8.set_ylabel('Spending Score', color='#AAAAAA')
ax8.set_xticklabels([f'C{i}' for i in range(optimal_k)], color='#AAAAAA')
ax8.tick_params(colors='#AAAAAA')
for spine in ax8.spines.values(): spine.set_color('#333')
ax8.grid(alpha=0.15, axis='y')

# ── Plot 9: Radar / Profile Heatmap ──
ax9 = fig.add_subplot(3, 3, 9)
ax9.set_facecolor('#1A1D2E')
heat_data = profile[['Avg Age', 'Avg Income (k$)', 'Avg Spending Score']].copy()
# Normalise each column 0-1
heat_norm = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min())
im = ax9.imshow(heat_norm.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax9.set_xticks(range(3))
ax9.set_xticklabels(['Age', 'Income', 'Spending'], color='#AAAAAA', fontsize=9)
ax9.set_yticks(range(optimal_k))
ax9.set_yticklabels([f'Cluster {i}' for i in range(optimal_k)], color='#AAAAAA', fontsize=9)
for i in range(optimal_k):
    for j in range(3):
        ax9.text(j, i, f'{heat_data.values[i, j]:.1f}',
                 ha='center', va='center', color='black', fontsize=8, fontweight='bold')
ax9.set_title('Cluster Profile Heatmap (Normalised)', color='white', fontsize=13, pad=10)
for spine in ax9.spines.values(): spine.set_color('#333')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(SCRIPT_DIR, 'kmeans_clustering.png'),
            dpi=150, bbox_inches='tight', facecolor='#0F1117')
plt.close()
print("\n Visualisation saved → kmeans_clustering.png")

# ─────────────────────────────────────────────
# 7. SAVE LABELLED DATASET
# ─────────────────────────────────────────────
df['Cluster_Label'] = df['Cluster'].map(profile['Label'])
out_path = os.path.join(SCRIPT_DIR, 'customers_clustered.csv')
df.drop(columns='Gender_Encoded').to_csv(out_path, index=False)
print(f" Labelled dataset saved → customers_clustered.csv")

# ─────────────────────────────────────────────
# 8. FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("                 FINAL SUMMARY")
print("=" * 55)
print(f"  Algorithm     : K-Means (k-means++ init)")
print(f"  Optimal K     : {optimal_k}")
print(f"  Silhouette    : {max(silhouette_scores):.4f}  (1.0 = perfect)")
print(f"  Features      : {features}")
print(f"  Total Cust.   : {len(df)}")
print("\n  Cluster Insights:")
for i, row in profile.iterrows():
    print(f"   Cluster {i} ({int(row['Count'])} customers): {row['Label']}")
    print(f"     Age={row['Avg Age']:.0f}  Income=${row['Avg Income (k$)']:.0f}k  "
          f"Score={row['Avg Spending Score']:.0f}  Female={row['Pct Female']:.0f}%")
print("=" * 55)
