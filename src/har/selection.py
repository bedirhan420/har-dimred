"""Dağıtım için iki ölçütlü model seçimi (yalnızca EĞİTİM verisi kullanılır; test kümesine bakılmaz).

1) Aday kümesi: ortalama ÇD skoru, en iyi dağıtılabilir konfigürasyonun en fazla `cv_tolerance` altında olanlar.
2) Her aday, aynı denek-ayrık ÇD katlarında (seed 0) yeniden eğitilir; doğrulama katına bağımsız Gauss gürültüsü
   (σ = `noise_sigma`, [-1, 1] aralığına kırpılır) eklenerek makro F1 ölçülür ("gürültülü ÇD skoru").
3) Gürültülü ÇD skoru en yüksek aday seçilir; eşitlikte temiz ÇD skoru belirleyicidir.

Gerekçe: ÇD skoru yalnızca temiz veride ölçer. Standart LDA gibi kötü koşullu (neredeyse tekil kovaryanslı) modeller
temiz veride çok iyi, küçük ölçüm gürültüsünde ise çok kötü olabilir. Dağıtılacak model için bu ikinci özellik de
önemlidir. `noise_sigma: 0` verilirse yalnızca ÇD skoru kullanılır (eski davranış)."""
import ast
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from .evaluate import make_cv
from .pipelines import build_pipeline


def _params(results: pd.DataFrame, reducer, model, k, seed=0) -> dict:
    r = results[(results.reducer == reducer) & (results.model == model) & (results.n_components == k) & (results.seed == seed)]
    return ast.literal_eval(r.best_params.iloc[0]) if len(r) else {}


def cv_scores_with_noise(ds, reducer, model, k, params, cv_folds, sigma, repeats, seed=0):
    """Aynı katlarda temiz ve gürültülü doğrulama makro F1 (kat ortalaması)."""
    n_classes = len(np.unique(ds.y_train))
    clean, noisy = [], []
    for tr, va in make_cv(cv_folds, seed, ds.groups_train).split(ds.X_train, ds.y_train, ds.groups_train):
        pipe = build_pipeline(reducer, model, k, seed, n_classes).set_params(**params)
        pipe.fit(ds.X_train[tr], ds.y_train[tr])
        Xv, yv = ds.X_train[va], ds.y_train[va]
        clean.append(f1_score(yv, pipe.predict(Xv), average="macro"))
        for r in range(repeats):
            rng = np.random.default_rng(10_000 + r)
            Xn = np.clip(Xv + rng.normal(0, sigma, Xv.shape), -1, 1)
            noisy.append(f1_score(yv, pipe.predict(Xn), average="macro"))
    return float(np.mean(clean)), float(np.mean(noisy))


def select_champion(cfg, summary: pd.DataFrame, results: pd.DataFrame, ds):
    """(seçilen satır, aday tablosu) döndürür. summary: ÇD skoruna göre azalan sıralı summary.csv."""
    sel = cfg.get("selection") or {}
    tol, sigma, reps = sel.get("cv_tolerance", 0.01), sel.get("noise_sigma", 0.0), sel.get("noise_repeats", 3)
    deploy = summary[summary.reducer != "tsne_transductive"].sort_values("cv_score_mean", ascending=False)
    if not sigma:
        return deploy.iloc[0], deploy.head(1).assign(noisy_cv=np.nan)
    best_cv = deploy.cv_score_mean.iloc[0]
    cands = deploy[deploy.cv_score_mean >= best_cv - tol].copy()
    rows = []
    for _, c in cands.iterrows():
        k = int(c.n_components)
        clean, noisy = cv_scores_with_noise(ds, c.reducer, c.model, k, _params(results, c.reducer, c.model, k),
                                            cfg["experiment"]["cv_folds"], sigma, reps)
        rows.append({"reducer": c.reducer, "model": c.model, "n_components": k, "cv_score_mean": c.cv_score_mean,
                     "cv_seed0_clean": clean, f"cv_seed0_noisy_sigma{sigma:g}": noisy})
        print(f"  aday {c.reducer:>14s} + {c.model:<20s} ÇD={c.cv_score_mean:.4f}  "
              f"temiz(seed0)={clean:.4f}  gürültülü(σ={sigma:g})={noisy:.4f}", flush=True)
    tab = pd.DataFrame(rows)
    noisy_col = f"cv_seed0_noisy_sigma{sigma:g}"
    tab = tab.sort_values([noisy_col, "cv_score_mean"], ascending=False).reset_index(drop=True)
    tab["secildi"] = [True] + [False] * (len(tab) - 1)
    win = tab.iloc[0]
    chosen = deploy[(deploy.reducer == win.reducer) & (deploy.model == win.model) & (deploy.n_components == win.n_components)].iloc[0]
    return chosen, tab
