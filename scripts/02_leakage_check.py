"""ADIM 2 (isteğe bağlı) - Denek sızıntısı kanıtı: klasik CV vs denek-ayrık CV vs test."""
import argparse
import _common  # noqa: F401
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from har.evaluate import make_cv
from har.config import load_config
from har.experiment import prepare
from har.pipelines import build_pipeline

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
cfg = load_config(a.config); ds, _ = prepare(cfg); rows = []
for model in ["knn", "logistic_regression", "svm"]:
    for seed in cfg["experiment"]["seeds"][:3]:
        pipe = build_pipeline("none", model, ds.X_train.shape[1], seed, 6)
        mixed = cross_val_score(pipe, ds.X_train, ds.y_train, scoring="f1_macro", n_jobs=-1,
                                cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
        grouped = cross_val_score(pipe, ds.X_train, ds.y_train, groups=ds.groups_train, scoring="f1_macro", n_jobs=-1,
                                  cv=make_cv(5, seed, ds.groups_train)).mean()   # deneylerle aynı denek-ayrık bölücü
        test = pipe.fit(ds.X_train, ds.y_train).score(ds.X_test, ds.y_test)
        rows.append({"model": model, "seed": seed, "cv_subject_mixed": mixed, "cv_subject_disjoint": grouped, "test_acc": test})
df = pd.DataFrame(rows); out = Path(cfg["experiment"]["results_dir"]); out.mkdir(exist_ok=True, parents=True)
df.to_csv(out / "leakage_check.csv", index=False)
print(df.groupby("model").mean(numeric_only=True).round(4))
