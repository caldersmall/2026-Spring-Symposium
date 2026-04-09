"""
Anomaly Detection via Distribution Shift in Business Transaction Data
Calder Small | DSCI 311-001 Statistical Machine Learning
School of Mathematical and Data Sciences | West Virginia University | Spring 2026

Dataset: Kaggle ULB Credit Card Fraud Dataset
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Usage:
    1. Download creditcard.csv from Kaggle and place in this directory
    2. pip install pandas numpy scipy scikit-learn matplotlib seaborn
    3. python anomaly_detection.py
    4. python anomaly_detection.py /path/to/creditcard.csv
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

FEATURES        = [f'V{i}' for i in range(1, 29)] + ['Time', 'Amount']
TOP_FEATURES    = ['V1','V2','V4','V9','V10','V20','V23','V26','V28','Amount']
KL_THRESHOLD    = 0.15      # flag a feature when KL divergence exceeds this
WASS_THRESHOLD  = 0.25      # flag a feature when Wasserstein distance exceeds this
BATCH_SIZE      = 500       # number of transactions per test batch
N_BATCHES       = 3
KDE_GRID_PTS    = 200       # resolution for KDE evaluation grid
KDE_BANDWIDTH   = 'silverman'


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & SPLIT DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str = 'creditcard.csv') -> pd.DataFrame:
    """Load the Kaggle ULB Credit Card Fraud dataset (284 807 rows, 31 cols)."""
    print(f"[1/5] Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    print(f"      Shape     : {df.shape}")
    print(f"      Fraud rows: {df['Class'].sum()}  ({df['Class'].mean()*100:.2f} %)")
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Separate legitimate (Class=0) from fraud (Class=1) rows.
    The baseline KDE model is trained on 80 % of legitimate transactions.
    The remaining 20 % legit plus all fraud rows form the test pool used
    to construct evaluation batches.
    """
    legit = df[df['Class'] == 0].copy()
    fraud = df[df['Class'] == 1].copy()

    baseline, held_out_legit = train_test_split(
        legit, test_size=test_size, random_state=random_state)

    test_pool = pd.concat([held_out_legit, fraud]).sample(
        frac=1, random_state=random_state)

    print(f"      Baseline  : {len(baseline)} legitimate transactions")
    print(f"      Test pool : {len(test_pool)} rows ({int(test_pool['Class'].sum())} fraud)")
    return baseline, test_pool


# ─────────────────────────────────────────────────────────────────────────────
# 2.  FIT BASELINE KDE PROBABILITY DENSITIES
# ─────────────────────────────────────────────────────────────────────────────

def fit_baseline_kdes(baseline_df: pd.DataFrame,
                      features: list = FEATURES,
                      bandwidth: str = KDE_BANDWIDTH) -> dict:
    """
    Fit a non-parametric Kernel Density Estimate (KDE) on each feature of the
    baseline (legitimate) distribution.  Features are z-scored before fitting
    so the KDE bandwidth heuristics remain well-conditioned across very
    different-scale features (e.g. Time vs PCA components).

    Returns a dict  {feature: {'kde': gaussian_kde, 'mean': float, 'std': float}}
    """
    print("[2/5] Fitting baseline KDEs ...")
    kdes = {}
    for feat in features:
        vals = baseline_df[feat].values
        mu, sigma = vals.mean(), vals.std() + 1e-9
        norm_vals = (vals - mu) / sigma
        kdes[feat] = {
            'kde'  : gaussian_kde(norm_vals, bw_method=bandwidth),
            'mean' : mu,
            'std'  : sigma,
        }
    print(f"      KDEs fitted for {len(kdes)} features.")
    return kdes


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DISTANCE METRICS
# ─────────────────────────────────────────────────────────────────────────────

def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """
    KL Divergence  D_KL(P ‖ Q) = Σ P(x) · log(P(x) / Q(x))

    Measures the information lost when Q approximates P.  Non-symmetric.
    Particularly sensitive to distribution tails where rare fraud patterns hide.
    Both p and q are treated as unnormalised probability mass vectors.
    """
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(rel_entr(p, q)))   # rel_entr(a,b) = a*log(a/b) for a>0


def wasserstein_dist(baseline_samples: np.ndarray,
                     batch_samples:    np.ndarray) -> float:
    """
    Wasserstein-1 Distance  W(P, Q) = inf_γ ∫ |x - y| dγ(x, y)

    Also called Earth Mover's Distance.  Computes the minimum cost to
    transport probability mass from P to Q.  Geometrically intuitive and
    robust to disjoint supports — captures bulk distribution movement well.
    """
    return float(wasserstein_distance(baseline_samples, batch_samples))


def compute_feature_drift(baseline_df: pd.DataFrame,
                          batch_df:    pd.DataFrame,
                          kdes:        dict,
                          features:    list = FEATURES,
                          n_grid:      int  = KDE_GRID_PTS) -> dict:
    """
    Compare each feature's empirical batch distribution against the baseline KDE.

    Algorithm per feature:
      1. Z-score both baseline and batch values using baseline (mean, std).
      2. Evaluate baseline KDE p(x) on a shared grid.
      3. Fit a temporary KDE to the batch q(x) on the same grid.
      4. Compute KL divergence and Wasserstein distance.

    Returns:
        {feature: {'kl': float, 'wasserstein': float}}
    """
    results = {}
    for feat in features:
        info = kdes[feat]
        mu, sigma = info['mean'], info['std']

        base_norm  = (baseline_df[feat].values - mu) / sigma
        batch_norm = (batch_df[feat].values    - mu) / sigma

        # Shared evaluation grid
        lo   = min(base_norm.min(), batch_norm.min()) - 1.0
        hi   = max(base_norm.max(), batch_norm.max()) + 1.0
        grid = np.linspace(lo, hi, n_grid)

        p = np.clip(info['kde'](grid), 0, None)

        if len(batch_norm) < 2:
            q = np.ones(n_grid) / n_grid
        else:
            bkde = gaussian_kde(batch_norm, bw_method=KDE_BANDWIDTH)
            q    = np.clip(bkde(grid), 0, None)

        results[feat] = {
            'kl'          : kl_divergence(p, q),
            'wasserstein' : wasserstein_dist(base_norm, batch_norm),
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 4.  BATCH CONSTRUCTION & FLAGGING
# ─────────────────────────────────────────────────────────────────────────────

def build_batches(test_pool: pd.DataFrame,
                  batch_size:   int = BATCH_SIZE,
                  n_batches:    int = N_BATCHES,
                  random_state: int = 42) -> list:
    """
    Build evaluation batches:
      Batch 1 — purely legitimate transactions (control)
      Batch 2 — batch_size-1 legit + 1 fraud (highest drift scenario)
      Batch 3 — batch_size-1 legit + 1 fraud
    """
    legit_pool = test_pool[test_pool['Class'] == 0]
    fraud_pool = test_pool[test_pool['Class'] == 1]

    batches = []
    for i in range(n_batches):
        n_fraud = 0 if i == 0 else 1
        legit_s = legit_pool.sample(n=batch_size - n_fraud,
                                    random_state=random_state + i)
        if n_fraud:
            fraud_s = fraud_pool.sample(n=1, random_state=random_state + i)
            batch   = pd.concat([legit_s, fraud_s])
        else:
            batch = legit_s
        batches.append(batch)
    return batches


def analyse_batch(batch_df:    pd.DataFrame,
                  baseline_df: pd.DataFrame,
                  kdes:        dict,
                  features:    list = FEATURES,
                  kl_thresh:   float = KL_THRESHOLD,
                  wass_thresh: float = WASS_THRESHOLD) -> dict:
    """
    Full analysis for a single batch.

    Returns a summary dict:
      drift           — per-feature {kl, wasserstein}
      mean_kl         — mean KL divergence across all features
      mean_wasserstein— mean Wasserstein distance
      n_flagged       — number of features exceeding at least one threshold
      flagged_features— list of flagged feature names
      n_fraud         — ground-truth fraud count in batch
      batch_flagged   — True if any feature is flagged
    """
    drift = compute_feature_drift(baseline_df, batch_df, kdes, features)

    mean_kl   = float(np.mean([v['kl']          for v in drift.values()]))
    mean_wass = float(np.mean([v['wasserstein']  for v in drift.values()]))

    flagged = [f for f, v in drift.items()
               if v['kl'] > kl_thresh or v['wasserstein'] > wass_thresh]

    return {
        'drift'            : drift,
        'mean_kl'          : mean_kl,
        'mean_wasserstein' : mean_wass,
        'n_flagged'        : len(flagged),
        'flagged_features' : flagged,
        'n_fraud'          : int(batch_df['Class'].sum()),
        'batch_flagged'    : len(flagged) > 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5.  VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_distribution_shift(baseline_df:   pd.DataFrame,
                             batch_results: list,
                             feature:       str  = 'Amount',
                             outpath:       str  = 'distribution_shift.png') -> str:
    """
    Central distribution visualisation: baseline p(x) overlaid with each
    batch's empirical q(x) for the most discriminative feature (Amount).
    Shows KL and Wasserstein scores per batch.
    """
    baseline_vals = baseline_df[feature].values
    clip_hi = np.percentile(baseline_vals, 99)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    batch_colors = ['#2196F3', '#F44336', '#FF9800']
    batch_labels = [
        'Batch 1 — No Fraud',
        'Batch 2 — 1 Fraud (Highest Drift)',
        'Batch 3 — 1 Fraud',
    ]

    base_clip = baseline_vals[baseline_vals <= clip_hi]

    for i, (res, ax) in enumerate(zip(batch_results, axes)):
        batch_vals  = res['_batch'][feature].values
        batch_clip  = batch_vals[batch_vals <= clip_hi]

        ax.hist(base_clip,  bins=70, density=True, alpha=0.45,
                color='#4CAF50', label='Baseline (legit)', edgecolor='none')
        ax.hist(batch_clip, bins=70, density=True, alpha=0.55,
                color=batch_colors[i], label=batch_labels[i], edgecolor='none')

        kl   = res['drift'][feature]['kl']
        wass = res['drift'][feature]['wasserstein']
        flagged_str = '⚠ FLAGGED' if (kl > KL_THRESHOLD or wass > WASS_THRESHOLD) else '✓ OK'

        ax.set_title(f"{batch_labels[i]}\nKL = {kl:.3f}   W = {wass:.3f}   {flagged_str}",
                     fontsize=9, fontweight='bold')
        ax.set_xlabel(feature, fontsize=9)
        if i == 0:
            ax.set_ylabel('Density', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.set_xlim(left=0, right=clip_hi)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle(
        f'Distribution Shift — {feature}: Baseline vs Incoming Batches\n'
        f'(KL threshold = {KL_THRESHOLD},  Wasserstein threshold = {WASS_THRESHOLD})',
        fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      Saved → {outpath}")
    return outpath


def plot_kl_heatmap(batch_results: list,
                    top_features:  list  = TOP_FEATURES,
                    kl_thresh:     float = KL_THRESHOLD,
                    outpath:       str   = 'kl_heatmap.png'):
    """KL divergence heatmap: features (columns) × batches (rows)."""
    n   = len(batch_results)
    mat = np.array([[r['drift'][f]['kl'] for f in top_features]
                    for r in batch_results])

    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=mat.max())
    plt.colorbar(im, ax=ax, label='KL Divergence')

    for r in range(n):
        for c, feat in enumerate(top_features):
            val = mat[r, c]
            if val > kl_thresh:
                ax.add_patch(mpatches.FancyBboxPatch(
                    (c - 0.5, r - 0.5), 1, 1,
                    linewidth=2, edgecolor='crimson', facecolor='none'))
            ax.text(c, r, f'{val:.2f}', ha='center', va='center',
                    fontsize=9, color='black' if val < 0.6 * mat.max() else 'white')

    ax.set_xticks(range(len(top_features))); ax.set_xticklabels(top_features, fontsize=10)
    ax.set_yticks(range(n));                ax.set_yticklabels([f'B{i+1}' for i in range(n)], fontsize=10)
    ax.set_title('KL Divergence Heatmap — All Features × Batches\n'
                 f'Red border = flagged (KL > {kl_thresh})', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      Saved → {outpath}")


def plot_mean_drift_bars(batch_results: list,
                         outpath:       str = 'mean_drift_bars.png'):
    """Grouped bar chart: mean KL and Wasserstein per batch."""
    labels    = [f'Batch {i+1}' for i in range(len(batch_results))]
    mean_kl   = [r['mean_kl']          for r in batch_results]
    mean_wass = [r['mean_wasserstein']  for r in batch_results]

    x     = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - width/2, mean_kl,   width, label='Mean KL Divergence', color='#1565C0', alpha=0.85)
    b2 = ax.bar(x + width/2, mean_wass, width, label='Mean Wasserstein',   color='#B71C1C', alpha=0.85)

    ax.axhline(KL_THRESHOLD,   color='#1565C0', linestyle='--', alpha=0.6, label=f'KL thresh={KL_THRESHOLD}')
    ax.axhline(WASS_THRESHOLD, color='#B71C1C', linestyle='--', alpha=0.6, label=f'W thresh={WASS_THRESHOLD}')

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('Score')
    ax.set_title('Mean Drift Scores per Batch', fontweight='bold')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      Saved → {outpath}")


def plot_top_features(batch_results: list,
                      batch_idx:     int = 1,
                      outpath:       str = 'top_features.png'):
    """Horizontal bar chart of top features by KL divergence for the most anomalous batch."""
    drift   = batch_results[batch_idx]['drift']
    df_feat = (pd.DataFrame([{'feature': f, 'kl': v['kl']}
                              for f, v in drift.items()])
               .sort_values('kl', ascending=False).head(10))

    colors = ['#D32F2F' if v > KL_THRESHOLD else '#1976D2' for v in df_feat['kl']]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df_feat['feature'][::-1].values,
            df_feat['kl'][::-1].values,
            color=colors[::-1])
    ax.axvline(KL_THRESHOLD, color='black', linestyle='--',
               linewidth=1.5, label=f'Threshold = {KL_THRESHOLD}')
    ax.set_xlabel('KL Divergence')
    ax.set_title(f'Top Features by Drift — Batch {batch_idx+1} (Highest Anomaly)', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      Saved → {outpath}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def print_results(batch_results: list):
    print("\n" + "═" * 65)
    print("  FINAL RESULTS SUMMARY")
    print("═" * 65)
    print(f"  {'Batch':<8} {'Fraud':>6} {'Mean KL':>10} {'Mean W':>12} "
          f"{'# Flagged':>10} {'Alert':>8}")
    print("─" * 65)
    for i, r in enumerate(batch_results):
        flag = "⚠ YES" if r['batch_flagged'] else "  NO"
        print(f"  Batch {i+1:<3}  {r['n_fraud']:>6}  {r['mean_kl']:>10.3f}  "
              f"{r['mean_wasserstein']:>12.3f}  {r['n_flagged']:>10}  {flag:>8}")
    print("═" * 65)
    print("\n  Top discriminative features (Batch 2 — highest drift):")
    top5 = sorted(batch_results[1]['drift'].items(),
                  key=lambda x: x[1]['kl'], reverse=True)[:5]
    for feat, scores in top5:
        print(f"    {feat:<12}  KL = {scores['kl']:.3f}   "
              f"Wasserstein = {scores['wasserstein']:.3f}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(csv_path: str = 'creditcard.csv'):
    """Execute the full anomaly-detection pipeline end-to-end."""
    print("\n" + "═" * 65)
    print("  Anomaly Detection via Distribution Shift")
    print("  Calder Small · DSCI 311-001 · WVU Spring 2026")
    print("═" * 65)

    df                   = load_data(csv_path)
    baseline_df, test_df = split_data(df)

    print("[3/5] Building test batches ...")
    batches = build_batches(test_df)

    print("[4/5] Fitting KDEs & computing drift metrics ...")
    kdes = fit_baseline_kdes(baseline_df)

    batch_results = []
    for i, batch in enumerate(batches):
        res          = analyse_batch(batch, baseline_df, kdes)
        res['_batch'] = batch
        batch_results.append(res)
        n_f   = res['n_fraud']
        alert = "⚠ FLAGGED" if res['batch_flagged'] else "✓ clean"
        print(f"      Batch {i+1}: {len(batch)} txns, {n_f} fraud  →  "
              f"KL={res['mean_kl']:.3f}  W={res['mean_wasserstein']:.3f}  {alert}")

    print_results(batch_results)

    print("[5/5] Generating plots ...")
    plot_distribution_shift(baseline_df, batch_results)
    plot_kl_heatmap(batch_results)
    plot_mean_drift_bars(batch_results)
    plot_top_features(batch_results, batch_idx=1)

    print("\nDone.  Output files written to the current directory.")
    return baseline_df, batch_results, kdes


if __name__ == '__main__':
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else 'creditcard.csv'
    run_pipeline(csv)
