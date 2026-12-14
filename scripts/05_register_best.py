"""ADIM 5 - En iyi DAĞITILABİLİR konfigürasyonu seç, eğit, MLflow Model Registry'ye 'champion' olarak kaydet.
Seçim iki ölçütlüdür (har/selection.py): ÇD skoru en iyinin `cv_tolerance` yakınındaki adaylar arasından, doğrulama katına
gürültü eklenerek ölçülen ÇD skoru en yüksek olan. Yalnızca eğitim verisi kullanılır. Aday tablosu: selection_candidates.csv
'tsne' (inductive, kNN eşlemeli) dağıtılabilir; yalnızca 'tsne_transductive' (eğitim+test birlikte gömme) aday değildir."""
import argparse
from pathlib import Path
import _common  # noqa: F401
import pandas as pd
from har.config import load_config
from har.deploy import model_path, train_final
from har.experiment import prepare
from har.selection import select_champion
from har.tracking import Tracker

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
cfg = load_config(a.config); out = Path(cfg["experiment"]["results_dir"])
summ = pd.read_csv(out / "summary.csv")                           # ÇD skoruna göre azalan sıralı (test ile seçim YOK)
ds, _ = prepare(cfg)
print("Şampiyon seçimi (yalnızca eğitim verisi):")
cand, table = select_champion(cfg, summ, pd.read_csv(out / "results.csv"), ds)
table.to_csv(out / "selection_candidates.csv", index=False)
print("Seçilen:", dict(cand))
tracker = Tracker(cfg)
with tracker.parent_run("deploy"):
    _, m, uri = train_final(ds, cand.reducer, cand.model, int(cand.n_components), 0,
                            cfg["experiment"]["cv_folds"], tracker, labels=cfg["data"]["labels"],
                            path=model_path(cfg))
print("Test metrikleri:", m); print("Model URI:", uri or "(MLflow kapalı)", "| joblib yedeği:", model_path(cfg))
