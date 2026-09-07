"""Per-asset directional fingerprint and crash/correction classifier.

Canonical pipeline (Paper 2, Winsorize-3sigma + StandardScaler + PCA10):

    sub_w = winsorize(sub, feat20, sigma=3.0)
    scaler, pca = fit_scaler_pca(sub_w, feat20)
    fingerprints = build_fingerprints(sub_w, feat20, scaler, pca)
    tri_df = build_triangulation(sub_w, feat20, scaler, pca, fingerprints)
    lda, thresh = fit_classifier(tri_df, tau=10)
    auc_dict = compute_auc_profile(tri_df, tau_list=[1,5,10,20,40,60,120])

Canonical results (10-fold grouped CV, ticker as group):
    AUC tau=1:  0.742 +/- 0.039
    AUC tau=10: 0.692 +/- 0.033
    Youden threshold: 0.288
    TPR crash:  56.2%
    TNR corr:   74.1%

Key finding: direction of deformation discriminates crash from correction;
magnitude (distance from normal state) carries no information (AUC 0.470).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEAT20 = [
    'rvol_20d', 'rvol_40d', 'rvol_80d', 'rvol_180d',
    'mad_20d',  'mad_40d',  'mad_80d',  'mad_180d',
    'skew_20d', 'skew_40d', 'skew_80d', 'skew_180d',
    'kurt_20d', 'kurt_40d', 'kurt_80d', 'kurt_180d',
    'tail_asym_20d', 'tail_asym_40d', 'tail_asym_80d', 'tail_asym_180d',
]

LABEL_COL   = 'event_label_v3'
CRASH_LABEL = 'pre_crash'
CORR_LABEL  = 'pre_correction'
NORMAL_LABEL = 'normal'

# Minimum observations for stable fingerprint estimation
MIN_NORMAL = 20
MIN_CRASH  = 5
MIN_CORR   = 5

# Canonical hyperparameters
WINSORIZE_SIGMA = 3.0
N_PCA_COMPONENTS = 10
YOUDEN_THRESHOLD = 0.288   # canonical, recompute with fit_classifier()


# ---------------------------------------------------------------------------
# Step 1: Winsorizing
# ---------------------------------------------------------------------------
def winsorize(
    df: pd.DataFrame,
    feat_cols: list[str],
    sigma: float = WINSORIZE_SIGMA,
) -> pd.DataFrame:
    """Clip each feature at +/- sigma standard deviations.

    Removes data anomalies (erroneous prices from dividend adjustments or
    trading halts) that inflate kurtosis estimates and bias PCA. At sigma=3,
    ~1.7% of observations are clipped across the canonical 20-feature set.

    Results are robust to sigma=5 and to IQR-based (robust) scaling.
    """
    df_w = df.copy()
    n_clipped = 0
    for feat in feat_cols:
        mu  = df_w[feat].mean()
        sig = df_w[feat].std()
        lo, hi = mu - sigma * sig, mu + sigma * sig
        n_clipped += (df_w[feat] < lo).sum() + (df_w[feat] > hi).sum()
        df_w[feat] = df_w[feat].clip(lo, hi)
    pct = n_clipped / df_w[feat_cols].count().sum() * 100
    print(f"winsorize({sigma}sigma): {n_clipped} values clipped ({pct:.3f}%)")
    return df_w


# ---------------------------------------------------------------------------
# Step 2: Scaler + PCA
# ---------------------------------------------------------------------------
def fit_scaler_pca(
    df: pd.DataFrame,
    feat_cols: list[str],
    n_components: int = N_PCA_COMPONENTS,
    random_state: int = 42,
) -> tuple[StandardScaler, PCA]:
    """Fit StandardScaler and PCA on all valid (non-NaN) rows.

    PCA is justified as a linear baseline by the low intrinsic dimension of
    the HOM feature manifold (d~9-11, TwoNN estimator). 90% of variance is
    captured in 9 PCs for the canonical feat20 set.
    """
    valid = df[feat_cols].notna().all(axis=1)
    X_raw = df.loc[valid, feat_cols].values

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_raw)

    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_sc)

    cum_var  = np.cumsum(pca.explained_variance_ratio_)
    idx90    = np.where(cum_var >= 0.90)[0]
    n90_str  = str(idx90[0] + 1) if len(idx90) > 0 else f">{n_components}"
    print(f"PCA: PC1={pca.explained_variance_ratio_[0]:.3f}  "
          f"PC2={pca.explained_variance_ratio_[1]:.3f}  "
          f"90% variance in {n90_str} PCs")
    return scaler, pca


def transform(
    df: pd.DataFrame,
    feat_cols: list[str],
    scaler: StandardScaler,
    pca: PCA,
) -> np.ndarray:
    """Project df rows onto PC space. NaN rows yield NaN rows."""
    n = len(df)
    PC = np.full((n, pca.n_components_), np.nan)
    valid = df[feat_cols].notna().all(axis=1).values
    if valid.sum() > 0:
        PC[valid] = pca.transform(
            scaler.transform(df.loc[valid, feat_cols].values))
    return PC


# ---------------------------------------------------------------------------
# Step 3: Per-asset fingerprints
# ---------------------------------------------------------------------------
class AssetFingerprint:
    """Directional fingerprint for one asset.

    Attributes
    ----------
    ticker : str
    norm_medoid : np.ndarray, shape (n_components,)
        Mean PC coordinate of all normal-label days.
    dir_crash : np.ndarray, shape (n_components,)
        Unit vector from norm_medoid toward crash-medoid.
    dir_corr : np.ndarray, shape (n_components,)
        Unit vector from norm_medoid toward correction-medoid.
    angle_crash_corr : float
        Angle in degrees between dir_crash and dir_corr.
    n_normal, n_crash, n_corr : int
        Sample sizes used for estimation.
    """

    def __init__(
        self,
        ticker: str,
        norm_medoid: np.ndarray,
        crash_medoid: np.ndarray,
        corr_medoid: np.ndarray,
        n_normal: int,
        n_crash: int,
        n_corr: int,
    ) -> None:
        self.ticker      = ticker
        self.norm_medoid = norm_medoid
        self.n_normal    = n_normal
        self.n_crash     = n_crash
        self.n_corr      = n_corr

        dc = crash_medoid - norm_medoid
        dr = corr_medoid  - norm_medoid
        nc, nr = np.linalg.norm(dc), np.linalg.norm(dr)

        self.dir_crash = dc / nc
        self.dir_corr  = dr / nr

        cos = np.clip(np.dot(self.dir_crash, self.dir_corr), -1, 1)
        self.angle_crash_corr = float(np.degrees(np.arccos(cos)))

    def project(self, PC_point: np.ndarray) -> tuple[float, float]:
        """Project a PC-space point onto (dir_crash, dir_corr).

        Returns
        -------
        proj_crash, proj_corr : float
            Signed projections; positive = in the direction of crash/corr.
        """
        vec = PC_point - self.norm_medoid
        return float(np.dot(vec, self.dir_crash)), \
               float(np.dot(vec, self.dir_corr))


def build_fingerprints(
    df: pd.DataFrame,
    feat_cols: list[str],
    scaler: StandardScaler,
    pca: PCA,
    label_col: str = LABEL_COL,
    min_normal: int = MIN_NORMAL,
    min_crash: int  = MIN_CRASH,
    min_corr: int   = MIN_CORR,
) -> dict[str, AssetFingerprint]:
    """Build per-asset directional fingerprints.

    For each ticker, compute the Normal, Crash, and Correction medoids in
    PC space, then derive unit direction vectors from Normal toward each
    event-type medoid.

    Parameters
    ----------
    df : DataFrame with columns [ticker, date, label_col, *feat_cols]
    feat_cols : list of feature column names (canonical: FEAT20)
    scaler, pca : fitted from fit_scaler_pca()

    Returns
    -------
    dict mapping ticker -> AssetFingerprint
    """
    fingerprints: dict[str, AssetFingerprint] = {}
    skipped = 0

    for ticker, grp in df.groupby('ticker'):
        grp    = grp.sort_values('date').reset_index(drop=True)
        labels = grp[label_col].values
        valid  = grp[feat_cols].notna().all(axis=1).values
        n      = len(grp)

        PC = np.full((n, pca.n_components_), np.nan)
        if valid.sum() >= min_normal:
            PC[valid] = pca.transform(
                scaler.transform(grp.loc[valid, feat_cols].values))

        norm_mask  = (labels == NORMAL_LABEL) & valid
        crash_mask = (labels == CRASH_LABEL)  & valid
        corr_mask  = (labels == CORR_LABEL)   & valid

        if (norm_mask.sum()  < min_normal or
                crash_mask.sum() < min_crash  or
                corr_mask.sum()  < min_corr):
            skipped += 1
            continue

        nm = PC[norm_mask].mean(axis=0)
        cm = PC[crash_mask].mean(axis=0)
        rm = PC[corr_mask].mean(axis=0)

        dc = cm - nm
        dr = rm - nm
        if np.linalg.norm(dc) < 1e-10 or np.linalg.norm(dr) < 1e-10:
            skipped += 1
            continue

        fingerprints[ticker] = AssetFingerprint(
            ticker=ticker,
            norm_medoid=nm,
            crash_medoid=cm,
            corr_medoid=rm,
            n_normal=int(norm_mask.sum()),
            n_crash=int(crash_mask.sum()),
            n_corr=int(corr_mask.sum()),
        )

    print(f"build_fingerprints: {len(fingerprints)} assets  "
          f"({skipped} skipped, insufficient data)")
    return fingerprints


# ---------------------------------------------------------------------------
# Step 4: Triangulation DataFrame
# ---------------------------------------------------------------------------
def build_triangulation(
    df: pd.DataFrame,
    feat_cols: list[str],
    scaler: StandardScaler,
    pca: PCA,
    fingerprints: dict[str, AssetFingerprint],
    tau_list: list[int] | None = None,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Build event-level projection DataFrame.

    For each event start (transition from 'normal' to 'pre_crash' or
    'pre_correction'), project the PC coordinate at tau days before the
    event onto the asset's crash and correction directions.

    Parameters
    ----------
    tau_list : list of lead times in trading days. Default: [1,5,10,20,40,60,120]

    Returns
    -------
    DataFrame with columns:
        ticker, event_idx, tau, severity (1=crash, 0=correction),
        proj_crash, proj_corr, magnitude
    """
    if tau_list is None:
        tau_list = [1, 5, 10, 20, 40, 60, 120]

    records = []
    for ticker, fp in fingerprints.items():
        grp    = df[df['ticker'] == ticker].sort_values('date').reset_index(drop=True)
        labels = grp[label_col].values
        valid  = grp[feat_cols].notna().all(axis=1).values
        n      = len(grp)

        PC = np.full((n, pca.n_components_), np.nan)
        if valid.sum() >= MIN_NORMAL:
            PC[valid] = pca.transform(
                scaler.transform(grp.loc[valid, feat_cols].values))

        for i in range(1, n):
            if labels[i] not in (CRASH_LABEL, CORR_LABEL):
                continue
            if labels[i - 1] != NORMAL_LABEL:
                continue

            sev = 1 if labels[i] == CRASH_LABEL else 0

            for tau in tau_list:
                idx = i - tau
                if idx < 0 or np.any(np.isnan(PC[idx])):
                    continue
                pc_, pr_ = fp.project(PC[idx])
                vec      = PC[idx] - fp.norm_medoid
                records.append({
                    'ticker':     ticker,
                    'event_idx':  i,
                    'event_date': grp['date'].iloc[i],
                    'tau':        tau,
                    'severity':   sev,
                    'proj_crash': pc_,
                    'proj_corr':  pr_,
                    'magnitude':  float(np.linalg.norm(vec)),
                })

    tri = pd.DataFrame(records)
    n_crash = (tri[tri.tau == tau_list[0]].severity == 1).sum()
    n_corr  = (tri[tri.tau == tau_list[0]].severity == 0).sum()
    print(f"build_triangulation: {len(tri)} rows  "
          f"(crash={n_crash}, correction={n_corr} at tau={tau_list[0]})")
    return tri


# ---------------------------------------------------------------------------
# Step 5: Classifier
# ---------------------------------------------------------------------------
def fit_classifier(
    tri: pd.DataFrame,
    tau: int = 10,
    n_splits: int = 10,
    feat_cols: list[str] | None = None,
) -> tuple[LinearDiscriminantAnalysis, float, dict]:
    """Fit LDA classifier and find Youden-optimal threshold.

    Parameters
    ----------
    tri : output of build_triangulation()
    tau : lead time to use for training
    n_splits : GroupKFold folds (ticker as group)
    feat_cols : projection columns to use. Default: ['proj_crash', 'proj_corr']

    Returns
    -------
    lda : fitted on full tau slice
    threshold : Youden-optimal operating point
    metrics : dict(auc, tpr, tnr, fpr, threshold)
    """
    if feat_cols is None:
        feat_cols = ['proj_crash', 'proj_corr']

    st  = tri[tri.tau == tau].dropna(subset=feat_cols)
    X   = StandardScaler().fit_transform(st[feat_cols].values)
    y   = st['severity'].values
    grp = st['ticker'].values

    # Out-of-sample probabilities via grouped CV
    oos_probs = np.zeros(len(y))
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, grp):
        lda = LinearDiscriminantAnalysis()
        lda.fit(X[tr], y[tr])
        oos_probs[te] = lda.predict_proba(X[te])[:, 1]

    auc = roc_auc_score(y, oos_probs)

    # Youden threshold
    fpr_arr, tpr_arr, thr_arr = roc_curve(y, oos_probs)
    opt_idx   = int(np.argmax(tpr_arr - fpr_arr))
    threshold = float(thr_arr[opt_idx])
    preds     = (oos_probs >= threshold).astype(int)

    from sklearn.metrics import confusion_matrix
    cm        = confusion_matrix(y, preds, labels=[1, 0])
    tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    fpr_val = fp / (fp + tn)

    # Refit on full data
    lda_full = LinearDiscriminantAnalysis()
    lda_full.fit(X, y)

    metrics = dict(
        auc=round(auc, 3),
        threshold=round(threshold, 3),
        tpr_crash=round(tpr, 3),
        tnr_corr=round(tnr, 3),
        fpr=round(fpr_val, 3),
        n_crash=int(y.sum()),
        n_corr=int((y == 0).sum()),
    )

    print(f"fit_classifier (tau={tau}, {n_splits}-fold):")
    print(f"  AUC={auc:.3f}  threshold={threshold:.3f}")
    print(f"  TPR(crash)={tpr:.1%}  TNR(corr)={tnr:.1%}  FPR={fpr_val:.1%}")

    return lda_full, threshold, metrics


def predict_proba_crash(
    PC_tau: np.ndarray,
    fingerprint: AssetFingerprint,
    lda: LinearDiscriminantAnalysis,
    proj_scaler: StandardScaler,
) -> float:
    """Predict P(crash) for a single PC-space observation.

    Parameters
    ----------
    PC_tau : PC coordinates at tau days before potential event
    fingerprint : AssetFingerprint for this asset
    lda : fitted classifier (from fit_classifier)
    proj_scaler : StandardScaler fitted on (proj_crash, proj_corr) training data

    Returns
    -------
    float : P(crash) in [0, 1]
    """
    pc_, pr_ = fingerprint.project(PC_tau)
    X = proj_scaler.transform([[pc_, pr_]])
    return float(lda.predict_proba(X)[0, 1])


# ---------------------------------------------------------------------------
# Step 6: AUC profile
# ---------------------------------------------------------------------------
def compute_auc_profile(
    tri: pd.DataFrame,
    tau_list: list[int] | None = None,
    n_splits: int = 10,
    feat_cols: list[str] | None = None,
) -> dict[int, tuple[float, float]]:
    """Compute AUC at each tau in tau_list.

    Returns
    -------
    dict mapping tau -> (mean_auc, std_auc)
    """
    if tau_list is None:
        tau_list = list(range(1, 21)) + [30, 40, 60, 90, 120]
    if feat_cols is None:
        feat_cols = ['proj_crash', 'proj_corr']

    gkf     = GroupKFold(n_splits=n_splits)
    results = {}

    for tau in tau_list:
        st = tri[tri.tau == tau].dropna(subset=feat_cols)
        if len(st) < 50:
            continue
        X   = StandardScaler().fit_transform(st[feat_cols].values)
        y   = st['severity'].values
        grp = st['ticker'].values
        sc  = [
            roc_auc_score(y[te],
                LinearDiscriminantAnalysis().fit(X[tr], y[tr])
                .predict_proba(X[te])[:, 1])
            for tr, te in gkf.split(X, y, grp)
        ]
        results[tau] = (float(np.mean(sc)), float(np.std(sc)))
        print(f"  tau={tau:3d}  AUC={np.mean(sc):.3f}  std={np.std(sc):.3f}  n={len(st)}")

    return results


# ---------------------------------------------------------------------------
# Step 7: Fingerprint diversity
# ---------------------------------------------------------------------------
def fingerprint_diversity(
    fingerprints: dict[str, AssetFingerprint],
    n_null: int = 5000,
    seed: int = 42,
) -> dict:
    """Compute pairwise angles between crash/correction direction vectors.

    Returns
    -------
    dict with keys:
        angles_crash_inter : pairwise angles between crash directions (degrees)
        angles_corr_inter  : pairwise angles between correction directions
        angles_intra       : intra-asset crash vs correction angles
        null_angles        : null distribution (random unit vectors in 10D)
        p_crash, p_corr, p_intra : one-sided Mann-Whitney p-values vs null
    """
    from itertools import combinations
    from scipy import stats

    tickers = list(fingerprints.keys())
    n_dim   = fingerprints[tickers[0]].dir_crash.shape[0]

    angles_crash = []
    angles_corr  = []
    angles_intra = []

    for t1, t2 in combinations(tickers, 2):
        fp1, fp2 = fingerprints[t1], fingerprints[t2]
        cos = np.clip(np.dot(fp1.dir_crash, fp2.dir_crash), -1, 1)
        angles_crash.append(np.degrees(np.arccos(cos)))
        cos = np.clip(np.dot(fp1.dir_corr, fp2.dir_corr), -1, 1)
        angles_corr.append(np.degrees(np.arccos(cos)))

    for t in tickers:
        fp  = fingerprints[t]
        cos = np.clip(np.dot(fp.dir_crash, fp.dir_corr), -1, 1)
        angles_intra.append(np.degrees(np.arccos(cos)))

    rng  = np.random.default_rng(seed)
    null = []
    for _ in range(n_null):
        v1 = rng.standard_normal(n_dim)
        v2 = rng.standard_normal(n_dim)
        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)
        null.append(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1, 1))))

    angles_crash = np.array(angles_crash)
    angles_corr  = np.array(angles_corr)
    angles_intra = np.array(angles_intra)
    null         = np.array(null)

    _, p_crash = stats.mannwhitneyu(angles_crash, null, alternative='less')
    _, p_corr  = stats.mannwhitneyu(angles_corr,  null, alternative='less')
    _, p_intra = stats.mannwhitneyu(angles_intra, null, alternative='less')

    print(f"Fingerprint diversity ({len(tickers)} assets):")
    print(f"  Crash inter-asset:  median={np.median(angles_crash):.1f}  p={p_crash:.4f}")
    print(f"  Corr  inter-asset:  median={np.median(angles_corr):.1f}  p={p_corr:.4f}")
    print(f"  Crash vs Corr intra: median={np.median(angles_intra):.1f} p={p_intra:.4f}")
    print(f"  Null (10D random):  median={np.median(null):.1f}")

    return dict(
        angles_crash_inter=angles_crash,
        angles_corr_inter=angles_corr,
        angles_intra=angles_intra,
        null_angles=null,
        p_crash=float(p_crash),
        p_corr=float(p_corr),
        p_intra=float(p_intra),
    )


# ---------------------------------------------------------------------------
# Quick smoke test (run as script)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')

    print("=== triangulation.py smoke test ===\n")

    # Synthetic data: 5 assets, 500 days, 20 features
    rng    = np.random.default_rng(0)
    n_days = 500
    tickers = [f'ASSET_{i}' for i in range(5)]
    rows   = []
    for tk in tickers:
        for d in range(n_days):
            feat_vals = rng.normal(size=20)
            # inject crash signal in last 20 days of each asset
            if d > n_days - 40 and d <= n_days - 20:
                label = 'pre_crash'
                feat_vals[0] += 2.0   # elevated rvol
            elif d > n_days - 20:
                label = 'pre_correction'
                feat_vals[1] += 1.0
            else:
                label = 'normal'
            rows.append({'ticker': tk,
                         'date':   pd.Timestamp('2000-01-01') +
                                   pd.Timedelta(days=d),
                         'event_label_v3': label,
                         **{f: v for f, v in zip(FEAT20, feat_vals)}})

    df_test = pd.DataFrame(rows)

    # Pipeline
    df_w              = winsorize(df_test, FEAT20)
    scaler, pca       = fit_scaler_pca(df_w, FEAT20, n_components=5)
    fps               = build_fingerprints(df_w, FEAT20, scaler, pca)
    tri               = build_triangulation(df_w, FEAT20, scaler, pca, fps,
                                            tau_list=[1, 5, 10])
    div               = fingerprint_diversity(fps, n_null=1000)

    if len(tri) >= 20:
        lda, thresh, met = fit_classifier(tri, tau=5, n_splits=3)
        auc_dict         = compute_auc_profile(tri, tau_list=[1, 5, 10],
                                               n_splits=3)
        print(f"\nSmoke test PASSED  AUC(tau=5)={met['auc']:.3f}")
    else:
        print("Smoke test: not enough events for CV -- synthetic data too small")

    print("\nDone.")
