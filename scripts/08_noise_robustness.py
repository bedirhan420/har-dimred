"""ADIM 8 - Gürültü dayanıklılığı (stres testi; makale için).
Her indirgeyici için SVM'nin ÇD ile seçilmiş konfigürasyonu (bileşen sayısı + hiperparametreler, seed 0) tüm eğitim
verisiyle yeniden eğitilir; test özniteliklerine artan bağımsız Gauss gürültüsü eklenip [-1, 1] aralığına kırpılır ve
doğruluk ölçülür. Ayrıca kayıtlı şampiyon model de aynı testten geçirilir.
Not: Gürültü her özniteliğe BAĞIMSIZ eklenir; gerçek sensör gürültüsü öznitelikler arasında ilişkilidir. Bu nedenle
sonuç bir stres testidir, gerçek ortam doğruluğu değildir.
Çıktılar (results_dir): noise_robustness.csv, noise_robustness.png
transdüktif t-SNE dışarıda bırakılır (gürültülü yeni veri için gömmenin baştan hesaplanması gerekir)."""
import argparse, ast
from pathlib import Path
import _common  # noqa: F401
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from har.config import load_config
from har.deploy import model_path
from har.experiment import prepare
from har.pipelines import build_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--model", default="svm", help="karşılaştırmada kullanılacak sınıflandırıcı")
ap.add_argument("--sigmas", default="0,0.01,0.02,0.05,0.1,0.2")
ap.add_argument("--repeats", type=int, default=3, help="her σ için farklı gürültü tohumu sayısı")
a = ap.parse_args()
cfg = load_config(a.config); out = Path(cfg["experiment"]["results_dir"])
sigmas = [float(x) for x in a.sigmas.split(",")]
df = pd.read_csv(out / "results.csv")
best = pd.read_csv(out / "best_per_reducer_model.csv")
ds, _ = prepare(cfg)
n_classes = len(np.unique(ds.y_train))


def evaluate(pipe, name, extra=None):
    rows = []
    for s in sigmas:
        for r in range(a.repeats if s > 0 else 1):
            rng = np.random.default_rng(1000 + r)
            Xn = np.clip(ds.X_test + rng.normal(0, s, ds.X_test.shape), -1, 1) if s > 0 else ds.X_test
            rows.append({"model": name, "sigma": s, "repeat": r, "accuracy": float((pipe.predict(Xn) == ds.y_test).mean()),
                         **(extra or {})})
    res = pd.DataFrame(rows)
    print(f"{name:32s}", " ".join(f"σ={s:<5g}%{100 * v:5.1f}" for s, v in res.groupby("sigma").accuracy.mean().items()),
          flush=True)
    return res


def lda_weight(pipe):
    red = pipe.named_steps.get("reducer")
    sc = getattr(red, "scalings_", None)
    return {"max_abs_weight": float(np.abs(sc[:, : red.n_components or sc.shape[1]]).max())} if sc is not None else {}


parts = []
for red in [r for r in cfg["reducers"] if r != "tsne_transductive"]:
    row = best[(best.reducer == red) & (best.model == a.model)]
    if row.empty:
        continue
    k = int(row.n_components.iloc[0])
    run = df[(df.reducer == red) & (df.model == a.model) & (df.n_components == k) & (df.seed == 0)]
    params = ast.literal_eval(run.best_params.iloc[0]) if len(run) else {}
    pipe = build_pipeline(red, a.model, k, 0, n_classes).set_params(**params).fit(ds.X_train, ds.y_train)
    parts.append(evaluate(pipe, f"{red} (k={k}) + {a.model}", {"reducer": red, "n_components": k, **lda_weight(pipe)}))

champ = Path(model_path(cfg))
if champ.exists():
    cp = joblib.load(champ)["pipeline"]
    r, c = cp.named_steps.get("reducer"), cp.named_steps["clf"]
    rname = "orijinal" if r in (None, "passthrough") else type(r).__name__ + (" (büzülmeli)" if getattr(r, "shrinkage", None) else "")
    parts.append(evaluate(cp, f"ŞAMPİYON: {rname} + {type(c).__name__}", {"reducer": "champion", **lda_weight(cp)}))

res = pd.concat(parts, ignore_index=True)
res.to_csv(out / "noise_robustness.csv", index=False)
summ = res.groupby(["model", "sigma"]).accuracy.agg(["mean", "std"]).reset_index()

fig, ax = plt.subplots(figsize=(7, 4.2))
for name, g in summ.groupby("model", sort=False):
    style = dict(lw=2.6, color="k", ls="--") if name.startswith("ŞAMPİYON") else dict(lw=1.6)
    ax.plot(g["sigma"], 100 * g["mean"], marker="o", ms=4, label=name, **style)
ax.set_xlabel("Gürültü standart sapması σ (öznitelik birimi; öznitelikler [-1, 1] aralığında)")
ax.set_ylabel("Test doğruluğu (%)"); ax.set_ylim(0, 100); ax.grid(alpha=0.3)
ax.set_title(f"Gürültü dayanıklılığı ({a.model.upper()}, {a.repeats} gürültü tekrarı ortalaması)", fontsize=10)
ax.legend(fontsize=7, loc="lower left"); fig.tight_layout()
fig.savefig(out / "noise_robustness.png", dpi=200); plt.close(fig)
print("Kaydedildi:", out / "noise_robustness.csv", "|", out / "noise_robustness.png")
