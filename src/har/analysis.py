"""Sonuç özetleri + istatistiksel karşılaştırma + şekiller."""
import json
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon

def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Sıralama ve seçim DOĞRULAMA (CV) skoruna göre yapılır; test metrikleri yalnızca raporlanır."""
    g = df.groupby(["reducer", "model", "n_components"])
    cols = [c for c in ["cv_score", "accuracy", "f1_macro", "fit_time_s", "predict_time_s", "subject_acc_min"] if c in df]
    s = g[cols].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    return s.reset_index().sort_values("cv_score_mean", ascending=False)

def best_per_reducer_model(df):
    """Her (indirgeyici, model) için n_components'ı CV skoruna göre seçer (test setine bakmadan)."""
    s = summary(df)
    return s.loc[s.groupby(["reducer", "model"])["cv_score_mean"].idxmax()]

def _holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def _subject_matrix(df, selected):
    rows = []
    for _, r in selected.iterrows():
        sub = df[(df.reducer == r.reducer) & (df.model == r.model) & (df.n_components == r.n_components)]
        accs = pd.DataFrame([json.loads(x) for x in sub.subject_accs]).astype(float).mean()   # seed ortalaması
        rows += [{"reducer": r.reducer, "model": r.model, "subject": sid, "acc": a} for sid, a in accs.items()]
    return pd.DataFrame(rows)

def subject_level_tests(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """Birim = TEST DENEĞİ (seed değil). Her indirgeyici 'none' ile eşleştirilmiş Wilcoxon + denekler üzerinde
    bootstrap %95 GA. Birincil analiz: model-ortalamalı denek doğruluğu (ALL), Holm düzeltmeli. Model bazlı
    satırlar keşifsel (kendi aralarında Holm). Ayrıca denek bloklu Friedman. Not: n=9 denekle asgari p ≈ 0.004."""
    from scipy.stats import friedmanchisquare, wilcoxon
    if "subject_accs" not in df or df.subject_accs.isna().all():
        return pd.DataFrame(), {}
    sm = _subject_matrix(df, best_per_reducer_model(df))
    piv = sm.pivot_table(index=["model", "subject"], columns="reducer", values="acc")
    rng = np.random.RandomState(seed); rows = []
    blocks = {m: piv.xs(m, level="model") for m in piv.index.get_level_values("model").unique()}
    blocks["ALL"] = piv.groupby(level="subject").mean()
    for name, blk in blocks.items():
        for red in [c for c in blk.columns if c != "none"]:
            d = (blk[red] - blk["none"]).dropna().values
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            boots = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
            rows.append({"model": name, "reducer": red, "n_subjects": len(d), "mean_diff": d.mean(),
                         "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5), "p_value": p})
    res = pd.DataFrame(rows)
    # ALL = birincil analiz (7 karşılaştırma). Model bazlı satırlar keşifsel: 9 denekle en küçük Wilcoxon
    # p'si 0.0039 olduğundan 42 karşılaştırmada Holm sonrası 0.05'in altına inemez.
    res["analysis"] = np.where(res.model == "ALL", "birincil", "kesifsel")
    res["p_holm"] = np.nan
    for key, idx in res.groupby(res.model == "ALL").groups.items():
        res.loc[idx, "p_holm"] = _holm(res.loc[idx, "p_value"])
    allb = blocks["ALL"].dropna()
    fr = friedmanchisquare(*[allb[c] for c in allb.columns])
    return res, {"statistic": float(fr.statistic), "p_value": float(fr.pvalue), "n_subjects": len(allb),
                 "reducers": list(allb.columns)}

def reduction_vs_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Orijinal (none) ile her indirgeyicinin (CV ile seçilen k) karşılaştırması: test F1 farkı ve eğitim süresi oranı."""
    s = summary(df)
    base = s[s.reducer == "none"].set_index("model")[["f1_macro_mean", "fit_time_s_mean"]]
    best = best_per_reducer_model(df)
    best = best[best.reducer != "none"].join(base, on="model", rsuffix="_none")
    best["f1_delta"] = best["f1_macro_mean"] - best["f1_macro_mean_none"]
    best["fit_time_ratio"] = best["fit_time_s_mean"] / best["fit_time_s_mean_none"]
    return best[["reducer", "model", "n_components", "f1_macro_mean", "f1_macro_mean_none", "f1_delta", "fit_time_ratio"]]

def grid_edge_check(df: pd.DataFrame) -> pd.DataFrame:
    """Seçilen hiperparametre / bileşen sayısı ızgaranın ucunda mı? Uçta sık seçiliyorsa ızgara genişletilmeli."""
    import ast
    from .models import MODELS
    rows = []
    bp = df.best_params.map(ast.literal_eval)
    for m in df.model.unique():
        for key, values in MODELS[m][1].items():
            num = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(num) < 2:
                continue
            chosen = bp[df.model == m].map(lambda d: d.get(key))
            # None (örn. max_depth=None, sınırsız) ızgaradaysa üst uç odur; seçilmesi sınır sorunu değildir
            at_max = 0.0 if None in values else float((chosen == max(num)).mean())
            rows.append({"what": f"{m}:{key}", "grid": str(values), "n_runs": len(chosen),
                         "share_at_max": at_max,
                         "share_at_min": float((chosen == min(num)).mean())})
    b = best_per_reducer_model(df)
    for red, g in df[~df.reducer.isin(["none", "lda", "lda_shrinkage", "tsne", "tsne_transductive"])].groupby("reducer"):
        if g.n_components.nunique() < 2:                  # tek k değeri (örn. hızlı config): uç kavramı anlamsız
            continue
        kmax = g.n_components.max()
        sel = b[b.reducer == red].n_components
        rows.append({"what": f"{red}:n_components", "grid": str(sorted(int(v) for v in g.n_components.unique())), "n_runs": len(sel),
                     "share_at_max": float((sel == kmax).mean()), "share_at_min": float((sel == g.n_components.min()).mean())})
    out = pd.DataFrame(rows)
    out["warning"] = np.where(out.share_at_max >= 0.5, "ust sinirda - izgarayi genislet", "")
    return out

def heatmap(df, path, metric="f1_macro"):
    piv = best_per_reducer_model(df).pivot(index="model", columns="reducer", values=f"{metric}_mean")
    order = ["none"] + [c for c in ["pca", "ica", "lda", "lda_shrinkage", "lle", "autoencoder", "tsne", "tsne_transductive"] if c in piv.columns]
    piv = piv[[c for c in order if c in piv.columns] + [c for c in piv.columns if c not in order]]
    plt.figure(figsize=(8, 4)); sns.heatmap(piv, annot=True, fmt=".3f", cmap="viridis")
    plt.title(f"{metric} (test, seed ortalaması)"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def components_curve(df, path, model="svm"):
    d = df[(df.model == model) & df.reducer.isin(["pca", "ica", "lle", "autoencoder"])]
    if d.empty: return
    plt.figure(figsize=(6, 4))
    sns.lineplot(data=d, x="n_components", y="f1_macro", hue="reducer", marker="o", errorbar="sd")
    base = df[(df.model == model) & (df.reducer == "none")].f1_macro
    if len(base):
        plt.axhline(base.mean(), color="k", ls="--", lw=1, label="orijinal (561)"); plt.legend()
    plt.title(f"Bileşen sayısı etkisi ({model})"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
