"""ADIM 4 - Özet tablolar, orijinal-vs-indirgenmiş karşılaştırma, istatistiksel testler, şekiller."""
import argparse
from pathlib import Path
import _common  # noqa: F401
import pandas as pd
from har import analysis
from har.config import load_config
from har.tracking import Tracker

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
cfg = load_config(a.config); out = Path(cfg["experiment"]["results_dir"])
df = pd.read_csv(out / "results.csv")
analysis.summary(df).to_csv(out / "summary.csv", index=False)
analysis.best_per_reducer_model(df).to_csv(out / "best_per_reducer_model.csv", index=False)
analysis.reduction_vs_baseline(df).to_csv(out / "reduction_vs_baseline.csv", index=False)
edge = analysis.grid_edge_check(df); edge.to_csv(out / "grid_edge_check.csv", index=False)
if (edge.warning != "").any():
    print("\nUYARI - izgara ucunda secimler:\n", edge[edge.warning != ""].round(2).to_string(index=False))
analysis.heatmap(df, out / "heatmap_f1.png"); analysis.components_curve(df, out / "components_curve.png")
files = ["summary.csv", "best_per_reducer_model.csv", "reduction_vs_baseline.csv", "grid_edge_check.csv", "heatmap_f1.png"]
res, fr = analysis.subject_level_tests(df)
if len(res):
    res.to_csv(out / "subject_level_tests.csv", index=False); files.append("subject_level_tests.csv")
    print("\nDenek-bazlı Friedman (model-ortalamalı, 9 test deneği):", fr)
    print(res[res.model == "ALL"].round(4).to_string(index=False))
print(analysis.reduction_vs_baseline(df).round(4).to_string(index=False))
t = Tracker(cfg)
with t.run("analysis"):
    for f in files:
        t.log_artifact(out / f)
