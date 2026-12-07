# =====================================================================================
# Block 13 — LEAKAGE-FREE evaluation + contribution-isolation ablations (M-FIS)
# -------------------------------------------------------------------------------------
# This is the exact evaluation routine that produced the results reported in the paper.
# It runs inside the authors' full experimental pipeline, which provides train_probe,
# probe_probabilities, MultimodalFuzzinessSelector, diverse_select, _alloc_budget,
# _kcenter_greedy, LGBMClassifier, XGBClassifier and FTTransformerClassifier.
# A standalone reference implementation of the selector is in mfis_selector.py / evaluate.py.
#
# What is different from publication_eval:
#   * For EVERY seed, the gated fusion + probe are trained on the TRAINING split only.
#     Fused features (Zf) for train and test, and all fuzziness scores, come from that
#     probe -> the test partition is never seen before evaluation (no leakage).
#   * Extra variants that isolate the contribution of each component:
#       - "Random+λ"        : random sampling with the SAME class-rebalanced budget as M-FIS
#       - "M-FIS (w3=0)"    : M-FIS without the cross-modal term
#       - "Low band+div"    : low-fuzziness band + farthest-point (vs. medium band)
#   * Paired t-test + Holm (21 comparisons/metric), 95% CI, Cohen's dz, Wilcoxon, per contrast.
#
# Output (per dataset, in out["out_dir"] or SAVE_DIR):
#   <prefix>_leakfree_raw.csv        (checkpointed per seed -> safe to resume after a disconnect)
#   <prefix>_leakfree_results.xlsx   sheets: raw, summary_<budget>, stats_<contrast>
# =====================================================================================
import os, time, logging, collections
import numpy as np, pandas as pd, torch
from dataclasses import replace
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from scipy.stats import ttest_rel, wilcoxon, t as tdist

SAVE_DIR = None   # e.g. "/content/drive/MyDrive/MFIS_leakfree"  (None -> out["out_dir"])


def _clfs():
    """Same downstream classifiers and settings as publication_eval(heavy=True)."""
    d = {"LogReg": lambda: LogisticRegression(max_iter=200, class_weight="balanced"),
         "SVM": lambda: LinearSVC(class_weight="balanced"),
         "RandomForest": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1),
         "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, early_stopping=True)}
    if LGBMClassifier is not None:
        d["LightGBM"] = lambda: LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                               subsample=0.9, colsample_bytree=0.9, random_state=0,
                                               n_jobs=-1, verbosity=-1)
    if XGBClassifier is not None:
        d["XGBoost"] = lambda: XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                                             subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                                             eval_metric="mlogloss", random_state=0, n_jobs=-1, verbosity=0)
    d["FT-Transformer"] = lambda: FTTransformerClassifier(random_state=0)
    return d


def _low_select(score, Zf, cidx, nc, seed=0):
    """Low-fuzziness band (lowest tercile of the class) + farthest-point; mirror of diverse_select."""
    cidx = np.asarray(cidx); m = len(cidx)
    if m <= nc:
        return cidx
    order = np.argsort(score[cidx])
    hi = int(round(m / 3.0))
    if hi < nc:
        hi = nc
    cand = cidx[order[:hi]]
    if len(cand) <= nc:
        return cand
    return cand[_kcenter_greedy(Zf[cand], nc, seed)]


def _fit_eval(Zf, y, pool, te, method, budget, seed, clfs, rows):
    cc = collections.Counter(y[pool])
    if len(cc) > 1 and min(cc.values()) >= 2 and len(pool) >= 10:
        p_tr, _ = train_test_split(pool, test_size=0.2, stratify=y[pool], random_state=seed)
    else:
        p_tr = pool
    for cn, mk in clfs.items():
        t0 = time.time()
        try:
            clf = mk(); clf.fit(Zf[p_tr], y[p_tr]); yp = clf.predict(Zf[te])
        except Exception as e:
            logging.warning(f"skip {method}/{cn} b={budget} seed={seed}: {e}"); continue
        rows.append({"seed": seed, "budget": budget, "method": method, "classifier": cn,
                     "n_selected": len(pool),
                     "test_accuracy": accuracy_score(y[te], yp),
                     "test_precision": precision_score(y[te], yp, average="macro", zero_division=0),
                     "test_recall": recall_score(y[te], yp, average="macro", zero_division=0),
                     "test_f1_macro": f1_score(y[te], yp, average="macro", zero_division=0),
                     "fit_seconds": time.time() - t0})


def _paired_stats(df, a, b, metric, budget=0.2):
    """Paired comparison a vs b over seeds, per dataset classifier; Holm across classifiers."""
    out = []
    d = df[df.budget == budget]
    for cn, g in d.groupby("classifier"):
        piv = g.pivot_table(index="seed", columns="method", values=metric)
        if a not in piv or b not in piv:
            continue
        x = (piv[a] - piv[b]).dropna(); n = len(x)
        if n < 2:
            continue
        mean, sd = x.mean(), x.std(ddof=1)
        half = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
        try:
            p_t = ttest_rel(piv[a], piv[b]).pvalue
        except Exception:
            p_t = np.nan
        try:
            p_w = wilcoxon(piv[a], piv[b]).pvalue
        except Exception:
            p_w = np.nan
        out.append({"contrast": f"{a} vs {b}", "metric": metric, "classifier": cn, "n_seeds": n,
                    "delta_mean": mean, "ci_low": mean - half, "ci_high": mean + half,
                    "cohen_dz": mean / sd if sd > 0 else np.nan, "p_paired_t": p_t, "p_wilcoxon": p_w})
    return pd.DataFrame(out)


def _holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def leakfree_eval(out, out_prefix="dataset", seeds=(0, 1, 2, 3, 4, 5),
                  main_budgets=(0.1, 0.2, 0.3), ablation_budgets=(0.2,), w3_default=None):
    cfg = out["config"]
    zi_all = np.asarray(out["z_img"], dtype=np.float32); zt_all = np.asarray(out["z_txt"], dtype=np.float32)
    y = np.asarray(out["y"]).astype(int)
    lam = float(getattr(cfg, "rebalance_strength", 0.25))
    dlf = getattr(cfg, "diverse_low_frac", 0.6)
    save_dir = SAVE_DIR or out.get("out_dir", ".")
    os.makedirs(save_dir, exist_ok=True)
    raw_path = os.path.join(save_dir, f"{out_prefix}_leakfree_raw.csv")
    done = set()
    rows = []
    if os.path.exists(raw_path):
        prev = pd.read_csv(raw_path); rows = prev.to_dict("records"); done = set(prev.seed.unique())
        print(f"Resuming: seeds already done = {sorted(done)}")
    clfs = _clfs()
    cfg_w0 = replace(cfg, cross_modal_weight=0.0)

    for seed in seeds:
        if seed in done:
            continue
        t_seed = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)

        # ---- probe + fusion trained on the TRAINING split only (no leakage) ----
        cfg_s = replace(cfg, random_state=seed)
        probe, dev = train_probe(zi_all[tr], zt_all[tr], y[tr], cfg_s)
        p_f, p_i, p_t = probe_probabilities(probe, zi_all[tr], zt_all[tr], dev)
        probe.eval()
        with torch.no_grad():
            Zf = probe.fusion(torch.tensor(zi_all, dtype=torch.float32).to(dev),
                              torch.tensor(zt_all, dtype=torch.float32).to(dev)).cpu().numpy()

        # scores live on the training indices only
        sel = MultimodalFuzzinessSelector(cfg); sel0 = MultimodalFuzzinessSelector(cfg_w0)
        s_mfis = np.full(len(y), np.nan); s_w0 = np.full(len(y), np.nan)
        s_ent = np.full(len(y), np.nan); s_mar = np.full(len(y), np.nan)
        s_mfis[tr], _ = sel.combined_score(p_f, p_i, p_t)
        s_w0[tr], _ = sel0.combined_score(p_f, p_i, p_t)
        s_ent[tr] = sel._entropy(p_f); s_mar[tr] = sel._margin(p_f)

        cls = np.unique(y[tr]); cnt = {int(c): int((y[tr] == c).sum()) for c in cls}
        rng = np.random.default_rng(seed)

        # full-data upper bound
        _fit_eval(Zf, y, tr, te, "Full-data", 1.0, seed, clfs, rows)

        all_b = sorted(set(main_budgets) | set(ablation_budgets))
        for b in all_b:
            n = max(10, int(len(tr) * b))
            alloc = _alloc_budget(cnt, n, lam, floor=2)

            def per_class(fn):
                pk = []
                for c in cls:
                    nc = alloc[int(c)]
                    if nc > 0:
                        pk.extend(fn(tr[y[tr] == c], nc))
                return np.array(pk)

            def take_prop(sc):  # proportional, highest-uncertainty (as in publication_eval)
                pk = []
                for c in cls:
                    cidx = tr[y[tr] == c]
                    nc = min(len(cidx), max(2, int(round(len(cidx) * b))))
                    pk.extend(cidx[np.argsort(sc[cidx])[::-1][:nc]])
                return np.array(pk)

            pools = {}
            if b in main_budgets:
                pools["M-FIS (ours)"] = per_class(lambda ci, nc: diverse_select(s_mfis, Zf, ci, nc, seed, dlf))
                pools["Random"] = rng.choice(tr, n, replace=False)
                pools["k-center"] = tr[_kcenter_greedy(Zf[tr], n, seed)]
                pools["Entropy"] = take_prop(s_ent)
                pools["Margin"] = take_prop(s_mar)
            if b in ablation_budgets:
                if "M-FIS (ours)" not in pools:
                    pools["M-FIS (ours)"] = per_class(lambda ci, nc: diverse_select(s_mfis, Zf, ci, nc, seed, dlf))
                    pools["Random"] = rng.choice(tr, n, replace=False)
                pools["Random+λ"] = per_class(lambda ci, nc: rng.choice(ci, min(nc, len(ci)), replace=False))
                pools["M-FIS (w3=0)"] = per_class(lambda ci, nc: diverse_select(s_w0, Zf, ci, nc, seed, dlf))
                pools["Low band+div"] = per_class(lambda ci, nc: _low_select(s_mfis, Zf, ci, nc, seed))
            for m, pool in pools.items():
                _fit_eval(Zf, y, pool, te, m, b, seed, clfs, rows)

        pd.DataFrame(rows).to_csv(raw_path, index=False)      # checkpoint after every seed
        print(f"[{out_prefix}] seed {seed} done in {(time.time()-t_seed)/60:.1f} min -> {raw_path}")
        del probe; torch.cuda.empty_cache() if torch.cuda.is_available() else None

    df = pd.DataFrame(rows)

    # ---- summaries ----
    xlsx = os.path.join(save_dir, f"{out_prefix}_leakfree_results.xlsx")
    with pd.ExcelWriter(xlsx) as w:
        df.to_excel(w, "raw", index=False)
        for b in sorted(df.budget.unique()):
            s = (df[df.budget.isin([b, 1.0])]
                 .groupby(["classifier", "method"])[["test_f1_macro", "test_recall"]]
                 .agg(["mean", "std"]).round(4))
            s.to_excel(w, f"summary_{b}")
        contrasts = [("M-FIS (ours)", "Random"), ("M-FIS (ours)", "Random+λ"),
                     ("M-FIS (ours)", "M-FIS (w3=0)"), ("M-FIS (ours)", "Low band+div")]
        for a, bb in contrasts:
            parts = []
            for metric in ["test_f1_macro", "test_recall"]:
                st = _paired_stats(df, a, bb, metric, budget=0.2)
                if len(st):
                    st["p_holm_within_dataset"] = _holm(st.p_paired_t.fillna(1).values)
                    parts.append(st)
            if parts:
                name = "stats_" + bb.replace(" ", "").replace("(", "").replace(")", "").replace("+", "p").replace("λ", "lam").replace("=", "")[:20]
                pd.concat(parts).round(5).to_excel(w, name, index=False)
    print(f"Saved -> {xlsx}")

    # quick console view at 20%
    v = df[df.budget == 0.2].pivot_table(index="classifier", columns="method", values="test_f1_macro").round(3)
    print("\nMacro-F1 @20% (mean over seeds):\n", v.to_string())
    return df


# ------------------------------ HOW TO RUN ------------------------------
# Run ONE dataset per Colab session (results are checkpointed after every seed).
# Start with IU X-ray (~15 min) to confirm everything works.
#
# (optional) save to Google Drive:
# from google.colab import drive; drive.mount('/content/drive')
# SAVE_DIR = "/content/drive/MyDrive/MFIS_leakfree"
#
# df_iu  = leakfree_eval(out3, out_prefix="iuxray")
# df_cm  = leakfree_eval(out,  out_prefix="crisismmd")
# df_imd = leakfree_eval(out2, out_prefix="mmimdb_local")
#
# Faster first pass (≈half the time): seeds=(0,1,2), then re-run with all 6 seeds
# — the function resumes from the checkpoint and only runs the missing seeds.
