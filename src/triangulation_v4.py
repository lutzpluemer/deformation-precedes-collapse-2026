"""
triangulation_v4.py  --  canonical v4 / LOEO directional pipeline
==================================================================

Replaces the v3fix directional classifier (triangulation.py, deprecated).

What changed versus the deprecated module
------------------------------------------
1. VALIDATION.  The old build_triangulation + fit_classifier used GroupKFold
   with the *pooled* triangulation table.  Every test event contributed to its
   own asset's fingerprint direction -> circular -> the reported AUC 0.742 was
   leakage-inflated (LOEO on the same design collapses to 0.502, chance).
   This module implements Leave-One-Event-Out (LOEO): each event's own
   pre-window days are subtracted from the crash/correction medoid BEFORE that
   event is projected.  Canonical result on v4 labels: AUC 0.702 [0.682,0.722].

2. LABELS.  The pipeline internally works on a two-class pre-window scheme
   (CRASH / CORR / NORM).  Real label files on disk carry this scheme under
   different column names and, in the newer FINAL scheme, in a different shape
   ('pre_signal' + a following crash/correction block instead of a direct
   'pre_crash'/'pre_correction' label).  `normalize_labels()` maps ANY of the
   known schemas onto the canonical three-value column so the same LOEO code
   runs regardless of which file is provided.  Run 00_inspect_labels.ipynb
   first to see which schema your parquet actually has.

This module deliberately does NOT redefine winsorize / fit_scaler_pca /
AssetFingerprint / build_fingerprints -- those are unchanged and imported from
the original module.  Only the event-projection and validation layer is new.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

# Reuse the unchanged building blocks from the original module.
from triangulation import (          # noqa: F401
    FEAT20,
    winsorize,
    fit_scaler_pca,
    AssetFingerprint,
    build_fingerprints,
    fingerprint_diversity,
)

# ---------------------------------------------------------------------------
# Canonical internal label values (the scheme the LOEO code operates on)
# ---------------------------------------------------------------------------
NORM_LABEL  = "normal"
CRASH_LABEL = "pre_crash"
CORR_LABEL  = "pre_correction"
CANON_COL   = "event_label_canon"     # column normalize_labels() writes

# Canonical reference numbers (v4, binding -- MEMO_KANON_FINAL_v4.md).
# GATE cells compare against these; deviation > tol => stop, do not report.
CANON = dict(
    loeo_auc_full   = 0.718,
    loeo_auc_pc1    = 0.707,
    loeo_auc_resid  = 0.577,
    loeo_auc_mag    = 0.681,
    pc1_var_share   = 0.350,
    crash_inter_deg = 35.2,
    pooled_ratio_crash = 1.26,
    pooled_ratio_corr  = 0.97,
    asset_ratio_crash  = 1.20,
    asset_ratio_corr   = 0.98,
)


# ---------------------------------------------------------------------------
# Label normalization: map any on-disk schema -> canonical three-value column
# ---------------------------------------------------------------------------
def normalize_labels(
    df: pd.DataFrame,
    *,
    schema: str | None = None,
    label_col: str | None = None,
) -> pd.DataFrame:
    """Write a canonical ``event_label_canon`` column with values in
    {normal, pre_crash, pre_correction, <other>}.

    Two known on-disk schemas are supported; ``schema='auto'`` (default)
    detects which one is present.

    ``'direct'`` schema
        A single column (e.g. ``event_label_v2`` / ``event_label_v4``) already
        carries ``pre_crash`` / ``pre_correction`` / ``normal`` directly.
        Values other than these three are passed through unchanged (they act
        as neither-class and are ignored by the event loop).

    ``'presignal'`` schema  (labels_v4_FINAL style)
        Column ``event_label`` carries {normal, correction, pre_signal, crash,
        pullback}.  Here the *pre-window* is the ``pre_signal`` block, and its
        class (crash vs. correction) is decided by the event block that
        immediately follows it.  A ``pre_signal`` run followed by a ``crash``
        run becomes ``pre_crash``; followed by ``correction`` becomes
        ``pre_correction``; anything else (e.g. followed by ``pullback``) is
        left as a non-class placeholder ``pre_other`` and ignored.

    Parameters
    ----------
    df : DataFrame with at least ['ticker','date', <label column>].
    schema : 'direct' | 'presignal' | 'auto' | None
        None is treated as 'auto'.
    label_col : name of the source label column.  If None, auto-detected in
        priority order for the chosen schema.

    Returns
    -------
    A copy of df with an added ``event_label_canon`` column.
    """
    df = df.copy()
    schema = schema or "auto"

    # -- detect schema if requested -----------------------------------------
    presignal_col = "event_label" if "event_label" in df.columns else None
    presignal_ok = (
        presignal_col is not None
        and df[presignal_col].isin(["pre_signal", "crash", "correction"]).any()
    )
    direct_candidates = [
        label_col,
        "event_label_v4",
        "event_label_v3",
        "event_label_v2",
    ]
    direct_col = next(
        (c for c in direct_candidates
         if c and c in df.columns
         and df[c].isin([CRASH_LABEL, CORR_LABEL]).any()),
        None,
    )

    if schema == "auto":
        if direct_col is not None:
            schema = "direct"
        elif presignal_ok:
            schema = "presignal"
        else:
            raise ValueError(
                "normalize_labels: could not auto-detect a label schema. "
                "Columns present: " + ", ".join(df.columns) + ". "
                "Pass schema= and label_col= explicitly, or run "
                "00_inspect_labels.ipynb to see the actual values."
            )

    # -- direct schema -------------------------------------------------------
    if schema == "direct":
        col = label_col or direct_col
        if col is None or col not in df.columns:
            raise ValueError(
                f"normalize_labels(schema='direct'): label column {col!r} "
                f"not found. Present: {list(df.columns)}"
            )
        df[CANON_COL] = df[col].where(
            df[col].isin([NORM_LABEL, CRASH_LABEL, CORR_LABEL]),
            other=df[col],           # pass through other values unchanged
        )
        return df

    # -- presignal schema (labels_v4_FINAL) ---------------------------------
    if schema == "presignal":
        col = label_col or presignal_col or "event_label"
        if col not in df.columns:
            raise ValueError(
                f"normalize_labels(schema='presignal'): column {col!r} not "
                f"found. Present: {list(df.columns)}"
            )
        out = np.array(df[col].values, dtype=object)
        # Resolve pre_signal blocks per ticker, in date order.
        for _tk, g in df.sort_values(["ticker", "date"]).groupby("ticker"):
            idx = g.index.values
            lab = g[col].values
            n = len(lab)
            i = 0
            while i < n:
                if lab[i] == "pre_signal":
                    j = i
                    while j < n and lab[j] == "pre_signal":
                        j += 1
                    # class = first non-pre_signal, non-normal block after j
                    follow = lab[j] if j < n else None
                    if follow == "crash":
                        val = CRASH_LABEL
                    elif follow == "correction":
                        val = CORR_LABEL
                    else:
                        val = "pre_other"
                    for k in range(i, j):
                        out[idx[k]] = val
                    i = j
                else:
                    if lab[i] == "normal":
                        out[idx[i]] = NORM_LABEL
                    i += 1
        df[CANON_COL] = out
        return df

    raise ValueError(f"normalize_labels: unknown schema {schema!r}")


# ---------------------------------------------------------------------------
# LOEO event records: leakage-safe per-event fingerprints
# ---------------------------------------------------------------------------
def loeo_records(
    df_w: pd.DataFrame,
    PCfull: np.ndarray,
    fps: dict[str, AssetFingerprint],
    *,
    label_col: str = CANON_COL,
    tau: int = 1,
) -> dict[str, np.ndarray]:
    """Build leave-one-event-out projection records.

    For every crash/correction episode, the direction toward that event class
    is re-estimated with the episode's OWN pre-window days removed from the
    medoid sum.  The test vector is the PC coordinate at ``tau`` days before
    onset.  This is the canonical port of cell 9 of
    03_v4_geometrie_dekomposition.ipynb.

    Parameters
    ----------
    df_w : winsorized frame, index-aligned with PCfull rows.
    PCfull : (n_rows, n_pc) PC coordinates for every row of df_w (NaN where the
        feature vector was incomplete).
    fps : per-asset fingerprints (for norm_medoid only).
    label_col : canonical label column (default event_label_canon).
    tau : lead time in trading days for the test vector (default 1).

    Returns
    -------
    dict with arrays: y, grp, vecs, dcs, drs
        y     : (m,) 1 = crash, 0 = correction
        grp   : (m,) ticker per event (LOEO group key)
        vecs  : (m, n_pc) test vector = PC[onset - tau] - norm_medoid
        dcs   : (m, n_pc) leave-one-out crash direction (un-normalized)
        drs   : (m, n_pc) leave-one-out correction direction (un-normalized)
    """
    y, grp, vecs, dcs, drs = [], [], [], [], []

    for tk, g in df_w.groupby("ticker"):
        if tk not in fps:
            continue
        g = g.sort_values("date")
        ii = g.index.values
        lab = g[label_col].values
        PCg = PCfull[ii]
        vv = ~np.isnan(PCg).any(axis=1)
        nmed = fps[tk].norm_medoid

        cmask = (lab == CRASH_LABEL) & vv
        rmask = (lab == CORR_LABEL) & vv
        sum_c = PCg[cmask].sum(0)
        n_c = int(cmask.sum())
        sum_r = PCg[rmask].sum(0)
        n_r = int(rmask.sum())

        for p in range(1, len(g)):
            if lab[p] not in (CRASH_LABEL, CORR_LABEL) or lab[p - 1] == lab[p]:
                continue
            sev = 1 if lab[p] == CRASH_LABEL else 0

            # extent of this episode (contiguous run of the same label)
            q = p
            while q < len(g) and lab[q] == lab[p]:
                q += 1
            epi = np.zeros(len(g), bool)
            epi[p:q] = True
            epi &= vv

            if sev == 1:
                w = (lab == CRASH_LABEL) & epi
                nc_ = n_c - int(w.sum())
                if nc_ < 1:
                    continue
                cmed = (sum_c - PCg[w].sum(0)) / nc_
                rmed = sum_r / max(n_r, 1)
            else:
                w = (lab == CORR_LABEL) & epi
                nr_ = n_r - int(w.sum())
                if nr_ < 1:
                    continue
                rmed = (sum_r - PCg[w].sum(0)) / nr_
                cmed = sum_c / max(n_c, 1)

            dc = cmed - nmed
            dr = rmed - nmed
            if np.linalg.norm(dc) < 1e-10 or np.linalg.norm(dr) < 1e-10:
                continue

            idx = p - tau
            if idx < 0 or np.isnan(PCg[idx]).any():
                continue

            y.append(sev)
            grp.append(tk)
            vecs.append(PCg[idx] - nmed)
            dcs.append(dc)
            drs.append(dr)

    return dict(
        y=np.asarray(y),
        grp=np.asarray(grp),
        vecs=np.asarray(vecs),
        dcs=np.asarray(dcs),
        drs=np.asarray(drs),
    )


def auc_ci(
    y: np.ndarray,
    score: np.ndarray,
    grp: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """AUC with a bootstrap 95% CI.

    ``score`` may be 1-D (used directly as the ranking score) or 2-D (an LDA
    is fit out-of-sample with GroupKFold on the ticker groups, mirroring cell 9
    of the geometry-decomposition notebook).
    """
    rng = np.random.default_rng(seed)
    if score.ndim == 1:
        oos = score
        auc = roc_auc_score(y, oos)
    else:
        ns = min(10, len(set(grp)))
        X = StandardScaler().fit_transform(score)
        oos = np.zeros(len(y))
        gkf = GroupKFold(ns)
        for tr, te in gkf.split(X, y, grp):
            if len(set(y[tr])) < 2:
                oos[te] = y[tr].mean()
                continue
            oos[te] = (
                LinearDiscriminantAnalysis()
                .fit(X[tr], y[tr])
                .predict_proba(X[te])[:, 1]
            )
        auc = roc_auc_score(y, oos)

    boot = []
    for _ in range(n_boot):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(set(y[idx])) < 2:
            continue
        boot.append(roc_auc_score(y[idx], oos[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def loeo_auc_decomposition(rec: dict[str, np.ndarray], *, seed: int = 0) -> dict:
    """Reproduce the six-way AUC decomposition (cell 9 of the geometry NB):
    full 10D, PC1-only test vector, residual PC2-10, proj_crash 1D,
    proj_corr 1D, magnitude-only.  Returns a dict of (auc, lo, hi) triples.
    """
    y, grp = rec["y"], rec["grp"]
    vecs, dcs, drs = rec["vecs"], rec["dcs"], rec["drs"]

    dcs_n = dcs / np.linalg.norm(dcs, axis=1, keepdims=True)
    drs_n = drs / np.linalg.norm(drs, axis=1, keepdims=True)
    proj_c = np.einsum("ij,ij->i", vecs, dcs_n)
    proj_r = np.einsum("ij,ij->i", vecs, drs_n)

    out = {}
    out["full_10d"] = auc_ci(y, np.c_[proj_c, proj_r], grp, seed=seed)
    out["pc1_only"] = auc_ci(y, vecs[:, 0], grp, seed=seed)

    vecs_r = vecs.copy(); vecs_r[:, 0] = 0
    dcs_r = dcs.copy(); dcs_r[:, 0] = 0
    drs_r = drs.copy(); drs_r[:, 0] = 0
    ok = (np.linalg.norm(dcs_r, axis=1) > 1e-8) & (np.linalg.norm(drs_r, axis=1) > 1e-8)
    dcs_rn = dcs_r[ok] / np.linalg.norm(dcs_r[ok], axis=1, keepdims=True)
    drs_rn = drs_r[ok] / np.linalg.norm(drs_r[ok], axis=1, keepdims=True)
    pc2 = np.einsum("ij,ij->i", vecs_r[ok], dcs_rn)
    pr2 = np.einsum("ij,ij->i", vecs_r[ok], drs_rn)
    out["residual_pc2_10"] = auc_ci(y[ok], np.c_[pc2, pr2], grp[ok], seed=seed)

    out["proj_crash_1d"] = auc_ci(y, proj_c, grp, seed=seed)
    out["proj_corr_1d"]  = auc_ci(y, proj_r, grp, seed=seed)
    out["magnitude"]     = auc_ci(y, np.linalg.norm(vecs, axis=1), grp, seed=seed)
    return out


def check_gate(observed: dict, *, tol: float = 0.03, verbose: bool = True) -> bool:
    """Compare observed AUC decomposition against CANON.  Returns True if every
    reproduced key is within ``tol``; prints a per-key report.  Mirrors the
    'GATE' cell convention: if this returns False, do NOT report the run.
    """
    checks = [
        ("full_10d", "loeo_auc_full"),
        ("pc1_only", "loeo_auc_pc1"),
        ("residual_pc2_10", "loeo_auc_resid"),
        ("magnitude", "loeo_auc_mag"),
    ]
    ok_all = True
    for obs_key, canon_key in checks:
        if obs_key not in observed:
            continue
        obs = observed[obs_key][0]
        ref = CANON[canon_key]
        d = abs(obs - ref)
        ok = d <= tol
        ok_all &= ok
        if verbose:
            flag = "OK " if ok else "!! "
            print(f"  {flag}{obs_key:18s} obs={obs:.3f}  canon={ref:.3f}  |d|={d:.3f}")
    if verbose:
        print("  GATE:", "PASS" if ok_all else "FAIL -- do not report this run")
    return ok_all


if __name__ == "__main__":
    print("triangulation_v4.py -- import module, no standalone run.")
    print("Canonical references:", CANON)


# ---------------------------------------------------------------------------
# Per-day deformation distance (for lead-time detection, notebook 02)
# ---------------------------------------------------------------------------
def mahalanobis_per_day(normal, X, *, robust=True, support_fraction=None):
    """Per-row Mahalanobis distance of each row of X to the NORMAL cloud.
    Location/scatter estimated ONCE (MCD if robust else mean/cov), applied to
    every row of X. Stable point-estimator use of MCD. NaN rows -> NaN."""
    import numpy as np
    normal = np.asarray(normal, float); X = np.asarray(X, float)
    if robust:
        from sklearn.covariance import MinCovDet
        mcd = MinCovDet(support_fraction=support_fraction, random_state=42).fit(normal)
        loc, cov = mcd.location_, mcd.covariance_
    else:
        loc = normal.mean(0); cov = np.cov(normal, rowvar=False)
    inv = np.linalg.pinv(cov)
    out = np.full(len(X), np.nan)
    ok = ~np.isnan(X).any(axis=1)
    diff = X[ok] - loc
    out[ok] = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv, diff))
    return out


def empirical_null_rate(measure_arr, normal_mask, valid_mask, tau, thr, *, n_windows=500, seed=0):
    """Empirical chance hit-rate; null windows share event-window autocorrelation."""
    import numpy as np
    rng = np.random.default_rng(seed)
    cand = np.where(normal_mask & valid_mask)[0]
    cand = cand[cand >= tau]
    if len(cand) < 10:
        return float("nan"), np.array([])
    picks = rng.choice(cand, size=min(n_windows, len(cand)), replace=False)
    hits = []
    for p in picks:
        seg = measure_arr[p - tau:p]; seg = seg[~np.isnan(seg)]
        hits.append(bool((seg > thr).any()) if len(seg) else False)
    return float(np.mean(hits)), np.array(hits)


def _midrank(x):
    import numpy as np
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def _delong_components(y, score):
    import numpy as np
    y = np.asarray(y); score = np.asarray(score)
    pos = score[y == 1]; neg = score[y == 0]
    m = len(pos); n = len(neg)
    tx = _midrank(pos); ty = _midrank(neg); tz = _midrank(np.r_[pos, neg])
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1 - (tz[m:] - ty) / m
    return auc, v01, v10, m, n


def delong_test(y, score1, score2):
    """Paired DeLong test: is AUC(score1) != AUC(score2) on the same cases?
    Returns (auc1, auc2, p_value)."""
    import numpy as np
    from scipy import stats
    a1, v01_1, v10_1, m, n = _delong_components(y, score1)
    a2, v01_2, v10_2, _, _ = _delong_components(y, score2)
    var1 = np.var(v01_1, ddof=1) / m + np.var(v10_1, ddof=1) / n
    var2 = np.var(v01_2, ddof=1) / m + np.var(v10_2, ddof=1) / n
    cov = np.cov(v01_1, v01_2, ddof=1)[0, 1] / m + np.cov(v10_1, v10_2, ddof=1)[0, 1] / n
    var_diff = var1 + var2 - 2 * cov
    if var_diff <= 0:
        return float(a1), float(a2), 1.0
    z = (a1 - a2) / np.sqrt(var_diff)
    return float(a1), float(a2), float(2 * stats.norm.sf(abs(z)))


def residualize(score, baseline_X):
    """Return the part of `score` orthogonal to `baseline_X` (OLS residual)."""
    import numpy as np
    from sklearn.linear_model import LinearRegression
    X = np.asarray(baseline_X, float)
    s = np.asarray(score, float)
    ok = ~(np.isnan(X).any(axis=1) | np.isnan(s))
    resid = np.full(len(s), np.nan)
    lr = LinearRegression().fit(X[ok], s[ok])
    resid[ok] = s[ok] - lr.predict(X[ok])
    return resid


def loeo_records_with_baseline(df_w, PCfull, fps, baseline_cols, *, label_col=None, tau=1):
    """Wie loeo_records(), gibt zusätzlich die Baseline-Features am selben
    Testtag zurück (gleiche Episoden, gleiche Reihenfolge -> sichere Ausrichtung
    fürs Residuum). Extra Rückgabe: base (m, len(baseline_cols))."""
    import numpy as np
    if label_col is None:
        label_col = CANON_COL
    y, grp, vecs, dcs, drs, base = [], [], [], [], [], []
    for tk, g in df_w.groupby("ticker"):
        if tk not in fps: continue
        g = g.sort_values("date"); ii = g.index.values
        lab = g[label_col].values; PCg = PCfull[ii]; Bg = g[baseline_cols].values
        vv = ~np.isnan(PCg).any(axis=1); nmed = fps[tk].norm_medoid
        cmask = (lab == CRASH_LABEL) & vv; rmask = (lab == CORR_LABEL) & vv
        sum_c = PCg[cmask].sum(0); n_c = int(cmask.sum())
        sum_r = PCg[rmask].sum(0); n_r = int(rmask.sum())
        for p in range(1, len(g)):
            if lab[p] not in (CRASH_LABEL, CORR_LABEL) or lab[p-1] == lab[p]: continue
            sev = 1 if lab[p] == CRASH_LABEL else 0
            q = p
            while q < len(g) and lab[q] == lab[p]: q += 1
            epi = np.zeros(len(g), bool); epi[p:q] = True; epi &= vv
            if sev == 1:
                w = (lab == CRASH_LABEL) & epi; nc_ = n_c - int(w.sum())
                if nc_ < 1: continue
                cmed = (sum_c - PCg[w].sum(0)) / nc_; rmed = sum_r / max(n_r, 1)
            else:
                w = (lab == CORR_LABEL) & epi; nr_ = n_r - int(w.sum())
                if nr_ < 1: continue
                rmed = (sum_r - PCg[w].sum(0)) / nr_; cmed = sum_c / max(n_c, 1)
            dc = cmed - nmed; dr = rmed - nmed
            if np.linalg.norm(dc) < 1e-10 or np.linalg.norm(dr) < 1e-10: continue
            idx = p - tau
            if idx < 0 or np.isnan(PCg[idx]).any(): continue
            y.append(sev); grp.append(tk); vecs.append(PCg[idx] - nmed)
            dcs.append(dc); drs.append(dr); base.append(Bg[idx])
    return dict(y=np.asarray(y), grp=np.asarray(grp), vecs=np.asarray(vecs),
                dcs=np.asarray(dcs), drs=np.asarray(drs), base=np.asarray(base))
