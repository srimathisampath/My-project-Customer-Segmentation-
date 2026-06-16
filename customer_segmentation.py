import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── 1. GENERATE SYNTHETIC CUSTOMER DATASET ───────────────────────────────────
n = 300
ages        = np.concatenate([np.random.normal(25,3,80), np.random.normal(45,5,100),
                               np.random.normal(35,4,70), np.random.normal(55,6,50)])
incomes     = np.concatenate([np.random.normal(30000,5000,80), np.random.normal(80000,15000,100),
                               np.random.normal(55000,8000,70), np.random.normal(100000,20000,50)])
spending    = np.concatenate([np.random.normal(200,50,80), np.random.normal(600,100,100),
                               np.random.normal(400,80,70), np.random.normal(900,150,50)])
freq        = np.concatenate([np.random.normal(3,1,80), np.random.normal(8,2,100),
                               np.random.normal(5,1,70), np.random.normal(12,3,50)])
loyalty_yrs = np.concatenate([np.random.normal(1,0.5,80), np.random.normal(5,1,100),
                               np.random.normal(3,0.8,70), np.random.normal(8,2,50)])

df = pd.DataFrame({
    'CustomerID':   [f'C{str(i).zfill(4)}' for i in range(1, n+1)],
    'Age':          np.clip(ages, 18, 70).astype(int),
    'Annual_Income': np.clip(incomes, 15000, 200000).astype(int),
    'Monthly_Spend': np.clip(spending, 50, 1500).astype(int),
    'Purchase_Freq': np.clip(freq, 1, 20).astype(int),
    'Loyalty_Years': np.clip(loyalty_yrs, 0.1, 15).round(1),
    'Gender':       np.random.choice(['Male','Female'], n),
    'Category_Pref':np.random.choice(['Electronics','Fashion','Groceries','Sports'], n,
                                     p=[0.25,0.35,0.25,0.15])
})

# ─── 2. PREPROCESSING ─────────────────────────────────────────────────────────
features = ['Age','Annual_Income','Monthly_Spend','Purchase_Freq','Loyalty_Years']
X = df[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─── 3. ELBOW + SILHOUETTE → CHOOSE k=4 ──────────────────────────────────────
inertias, silhouettes = [], []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

best_k = 4
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['Cluster'] = km_final.fit_predict(X_scaled)

# ─── 4. LABEL SEGMENTS ────────────────────────────────────────────────────────
seg_stats = df.groupby('Cluster')[['Annual_Income','Monthly_Spend','Purchase_Freq','Age']].mean()
income_order = seg_stats['Annual_Income'].argsort().values

label_map = {
    income_order[0]: 'Budget Shoppers',
    income_order[1]: 'Occasional Buyers',
    income_order[2]: 'Regular Customers',
    income_order[3]: 'Premium Loyalists'
}
df['Segment'] = df['Cluster'].map(label_map)

seg_colors = {
    'Budget Shoppers':   '#FF6B6B',
    'Occasional Buyers': '#FFA07A',
    'Regular Customers': '#4ECDC4',
    'Premium Loyalists': '#45B7D1'
}
df['Color'] = df['Segment'].map(seg_colors)

# ─── 5. PCA FOR 2‑D VIZ ──────────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df['PC1'] = X_pca[:,0]
df['PC2'] = X_pca[:,1]

# ─── 6. MASTER FIGURE (2×3 grid) ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#F0F4F8')

# ── Title banner ──
fig.text(0.5, 0.97, 'Customer Segmentation Analysis Dashboard',
         ha='center', va='top', fontsize=22, fontweight='bold', color='#1A1A2E')
fig.text(0.5, 0.94, 'K-Means Clustering | Python & Scikit-learn | 300 Customers',
         ha='center', va='top', fontsize=13, color='#555')

plt.subplots_adjust(top=0.91, bottom=0.07, left=0.07, right=0.97,
                    hspace=0.38, wspace=0.32)

# Plot 1 – Elbow Curve
ax1 = fig.add_subplot(2, 3, 1)
ax1.set_facecolor('white')
ax1.plot(list(K_range), inertias, 'o-', color='#3498DB', lw=2.5, ms=7)
ax1.axvline(best_k, ls='--', color='#E74C3C', lw=1.8, label=f'Optimal k={best_k}')
ax1.set_title('Elbow Curve', fontweight='bold', fontsize=13)
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia (Within-cluster SSE)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2 – Silhouette Scores
ax2 = fig.add_subplot(2, 3, 2)
ax2.set_facecolor('white')
ax2.plot(list(K_range), silhouettes, 's-', color='#2ECC71', lw=2.5, ms=7)
ax2.axvline(best_k, ls='--', color='#E74C3C', lw=1.8, label=f'Optimal k={best_k}')
ax2.set_title('Silhouette Scores', fontweight='bold', fontsize=13)
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3 – PCA 2-D Scatter
ax3 = fig.add_subplot(2, 3, 3)
ax3.set_facecolor('white')
for seg, col in seg_colors.items():
    mask = df['Segment'] == seg
    ax3.scatter(df.loc[mask,'PC1'], df.loc[mask,'PC2'],
                c=col, label=seg, alpha=0.7, s=40, edgecolors='white', lw=0.4)
ax3.set_title('Customer Segments (PCA 2-D)', fontweight='bold', fontsize=13)
ax3.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
ax3.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
ax3.legend(fontsize=8, loc='upper right')
ax3.grid(True, alpha=0.3)

# Plot 4 – Segment Distribution (Donut)
ax4 = fig.add_subplot(2, 3, 4)
ax4.set_facecolor('white')
seg_counts = df['Segment'].value_counts()
wedges, texts, autotexts = ax4.pie(
    seg_counts, labels=seg_counts.index,
    colors=[seg_colors[s] for s in seg_counts.index],
    autopct='%1.1f%%', startangle=140,
    wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
    textprops={'fontsize': 9})
for at in autotexts: at.set_fontsize(9); at.set_fontweight('bold')
ax4.set_title('Segment Distribution', fontweight='bold', fontsize=13)

# Plot 5 – Income vs Spend Bubble
ax5 = fig.add_subplot(2, 3, 5)
ax5.set_facecolor('white')
for seg, col in seg_colors.items():
    mask = df['Segment'] == seg
    ax5.scatter(df.loc[mask,'Annual_Income']/1000,
                df.loc[mask,'Monthly_Spend'],
                c=col, label=seg, alpha=0.65,
                s=df.loc[mask,'Purchase_Freq']*15,
                edgecolors='white', lw=0.5)
ax5.set_title('Income vs Monthly Spend\n(bubble = purchase freq)', fontweight='bold', fontsize=12)
ax5.set_xlabel('Annual Income (₹ thousands)')
ax5.set_ylabel('Monthly Spend (₹)')
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)

# Plot 6 – Segment Profile Radar (Spider)
ax6 = fig.add_subplot(2, 3, 6, polar=True)
ax6.set_facecolor('white')
radar_features = ['Age','Income\n(norm)','Spend\n(norm)','Frequency','Loyalty']
N = len(radar_features)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

seg_means = df.groupby('Segment')[features].mean()
seg_means_norm = (seg_means - seg_means.min()) / (seg_means.max() - seg_means.min())

for seg, col in seg_colors.items():
    vals = seg_means_norm.loc[seg].tolist()
    vals += vals[:1]
    ax6.plot(angles, vals, '-o', color=col, lw=2, ms=5, label=seg)
    ax6.fill(angles, vals, color=col, alpha=0.08)

ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(radar_features, fontsize=9)
ax6.set_ylim(0, 1)
ax6.set_yticks([0.25, 0.5, 0.75])
ax6.set_yticklabels(['25%','50%','75%'], fontsize=7)
ax6.set_title('Segment Profiles\n(Radar Chart)', fontweight='bold', fontsize=12, pad=18)
ax6.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
ax6.grid(True, alpha=0.4)

plt.savefig('/home/claude/customer_segmentation_dashboard.png',
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Dashboard saved.")

# ─── 7. SEGMENT INSIGHTS FIGURE ───────────────────────────────────────────────
fig2, axes = plt.subplots(1, 4, figsize=(20, 6))
fig2.patch.set_facecolor('#F0F4F8')
fig2.suptitle('Segment Key Characteristics', fontsize=17, fontweight='bold',
              color='#1A1A2E', y=1.01)

metrics = ['Annual_Income','Monthly_Spend','Purchase_Freq','Loyalty_Years']
ylabels  = ['Annual Income (₹)','Monthly Spend (₹)','Purchases / Month','Loyalty (Years)']
segs_ord = ['Budget Shoppers','Occasional Buyers','Regular Customers','Premium Loyalists']
colors   = [seg_colors[s] for s in segs_ord]

for ax, metric, ylabel in zip(axes, metrics, ylabels):
    ax.set_facecolor('white')
    vals = [df[df['Segment']==s][metric].mean() for s in segs_ord]
    bars = ax.bar(range(4), vals, color=colors, edgecolor='white', linewidth=1.5,
                  width=0.6)
    for bar, v in zip(bars, vals):
        fmt = f'₹{v/1000:.0f}K' if 'Income' in ylabel or 'Spend' in ylabel else f'{v:.1f}'
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                fmt, ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333')
    ax.set_xticks(range(4))
    ax.set_xticklabels([s.replace(' ','\n') for s in segs_ord], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(ylabel, fontweight='bold', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('/home/claude/segment_insights.png',
            dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close()
print("Insights saved.")

# ─── 8. PRINT SUMMARY ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("CUSTOMER SEGMENTATION SUMMARY")
print("="*60)
sil = silhouette_score(X_scaled, km_final.labels_)
print(f"Optimal Clusters (k): {best_k}   |   Silhouette Score: {sil:.3f}")
print(f"Total Customers: {n}\n")
summary = df.groupby('Segment').agg(
    Count=('CustomerID','count'),
    Avg_Age=('Age','mean'),
    Avg_Income=('Annual_Income','mean'),
    Avg_Spend=('Monthly_Spend','mean'),
    Avg_Freq=('Purchase_Freq','mean'),
    Avg_Loyalty=('Loyalty_Years','mean')
).round(1)
print(summary.to_string())

df.to_csv('/home/claude/customer_segments.csv', index=False)
print("\nCSV exported: customer_segments.csv")
