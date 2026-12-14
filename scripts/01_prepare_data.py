"""ADIM 1 - Veri doğrulama, kalite raporu ve (config'e göre) temizleme önizlemesi."""
import argparse, json
from pathlib import Path
import _common  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from har.clean import clean_dataset, quality_report
from har.config import load_config
from har.data import load_dataset

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
cfg = load_config(a.config); d = cfg["data"]
out = Path(cfg["experiment"]["results_dir"]); out.mkdir(exist_ok=True, parents=True)
ds = load_dataset(d["dir"], d.get("subject_train"), d.get("subject_test"))   # şekil/NaN/denek kesişimi doğrulanır
rep = quality_report(ds, cfg.get("cleaning", {}).get("corr_threshold", 0.99))
_, info = clean_dataset(ds, cfg.get("cleaning"))
rep["cleaning_effect"] = info
(out / "data_report.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(rep, indent=2))

labels = d["labels"]; fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, y in [("train", ds.y_train), ("test", ds.y_test)]:
    ax[0].bar(np.arange(6) + (0.4 if name == "test" else 0), np.bincount(y)[1:], width=0.4, label=name)
ax[0].set_xticks(np.arange(6) + 0.2); ax[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
ax[0].set_title("Sınıf dağılımı"); ax[0].legend()
if ds.groups_train is not None:
    u, c = np.unique(ds.groups_train, return_counts=True); ax[1].bar(u.astype(str), c)
    ax[1].set_title("Eğitimde denek başına örnek"); ax[1].tick_params(axis="x", labelsize=6)
plt.tight_layout(); plt.savefig(out / "data_overview.png", dpi=200)
print("Rapor:", out / "data_report.json")
