"""ADIM 7 - Şampiyon modelin test raporu (makale için).
Kaydedilmiş joblib modelini yükler; yeniden eğitim YAPMAZ. Çıktılar (results_dir altında):
  champion_confusion_matrix.png   - sayı ve satır-yüzdesi (duyarlılık) olarak karışıklık matrisi
  champion_class_report.csv       - sınıf bazlı kesinlik / duyarlılık / F1 / destek
  champion_top_confusions.csv     - en sık karıştırılan sınıf çiftleri
"""
import argparse
from pathlib import Path
import _common  # noqa: F401
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from har.config import load_config
from har.deploy import model_path
from har.experiment import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--model", default=None, help="joblib yolu (varsayılan: config'e ait model)")
a = ap.parse_args()
cfg = load_config(a.config); out = Path(cfg["experiment"]["results_dir"]); out.mkdir(parents=True, exist_ok=True)
path = a.model or model_path(cfg)
bundle = joblib.load(path); pipe = bundle["pipeline"]
labels = bundle.get("labels") or cfg["data"]["labels"]

ds, _ = prepare(cfg)                                   # 05 ile aynı temizleme; test seti yalnızca burada kullanılır
y_pred = pipe.predict(ds.X_test)
classes = np.unique(ds.y_test)
cm = confusion_matrix(ds.y_test, y_pred, labels=classes)

rep = pd.DataFrame(classification_report(ds.y_test, y_pred, labels=classes, target_names=labels,
                                         output_dict=True, digits=4)).T
rep.to_csv(out / "champion_class_report.csv")

pairs = [{"gercek": labels[i], "tahmin": labels[j], "adet": int(cm[i, j]),
          "gercek_sinifin_yuzdesi": round(100 * cm[i, j] / cm[i].sum(), 2)}
         for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
pd.DataFrame(pairs).sort_values("adet", ascending=False).to_csv(out / "champion_top_confusions.csv", index=False)

pct = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, f"{cm[i, j]}\n{100 * pct[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                color="white" if pct[i, j] > 0.5 else "black")
ax.set_xticks(range(len(classes)), labels, rotation=35, ha="right"); ax.set_yticks(range(len(classes)), labels)
ax.set_xlabel("Tahmin edilen"); ax.set_ylabel("Gerçek")
red, clf = pipe.named_steps.get("reducer"), pipe.named_steps["clf"]
k = getattr(red, "n_components", None)
shr = " büzülmeli" if getattr(red, "shrinkage", None) else ""
steps = ("Orijinal öznitelikler" if red in (None, "passthrough") else f"{type(red).__name__}(k={k}{shr})") + f" + {type(clf).__name__}"
ax.set_title(f"Şampiyon model karışıklık matrisi (test)\n{steps}", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.046, label="Satır oranı (duyarlılık)")
fig.tight_layout(); fig.savefig(out / "champion_confusion_matrix.png", dpi=200); plt.close(fig)

acc = (y_pred == ds.y_test).mean()
print(f"Model: {path} | test doğruluğu {acc:.4f} | makro F1 {rep.loc['macro avg', 'f1-score']:.4f}")
print(rep.round(4).to_string())
print("\nEn sık karışıklıklar:\n", pd.read_csv(out / "champion_top_confusions.csv").head(5).to_string(index=False))
print("Kaydedildi:", out / "champion_confusion_matrix.png")
