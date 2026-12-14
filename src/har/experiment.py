"""Deney ızgarası: reducer x model x n_components x seed. Her kombinasyon bir MLflow alt-run'ı;
sonuçlar ayrıca results.csv'ye yazılır (kaldığı yerden devam eder)."""
import itertools, json, logging
from pathlib import Path
import numpy as np
import pandas as pd
from .clean import clean_dataset, quality_report
from .data import Dataset, load_dataset
from .embeddings import tsne_dataset
from .evaluate import fit_and_score
from .pipelines import build_pipeline
from .tracking import Tracker

log = logging.getLogger(__name__)


def prepare(cfg: dict):
    d, ex = cfg["data"], cfg["experiment"]
    ds = load_dataset(d["dir"], d.get("subject_train"), d.get("subject_test"))
    ds, clean_info = clean_dataset(ds, cfg.get("cleaning"))
    if ex.get("subsample_train"):                       # hızlı duman testi
        idx = np.random.RandomState(0).permutation(len(ds.y_train))[: ex["subsample_train"]]
        ds = Dataset(ds.X_train[idx], ds.y_train[idx], ds.X_test, ds.y_test,
                     None if ds.groups_train is None else ds.groups_train[idx], ds.groups_test)
    return ds, clean_info


def _components(red, cfg, n_features, n_classes):
    ex = cfg["experiment"]
    if red == "none": return [n_features]
    if red in ("lda", "lda_shrinkage"): return [n_classes - 1]
    if red in ("tsne", "tsne_transductive"): return list(ex["tsne_components"])
    per = ex.get("n_components_by_reducer") or {}      # isteğe bağlı: indirgeyiciye özel k listesi
    return [k for k in per.get(red, ex["n_components"]) if k < n_features]


def run(cfg: dict, tracker: Tracker | None = None) -> pd.DataFrame:
    ex = cfg["experiment"]
    ds, clean_info = prepare(cfg)
    n_classes, n_feat = len(np.unique(ds.y_train)), ds.X_train.shape[1]
    out = Path(ex["results_dir"]); out.mkdir(exist_ok=True, parents=True)
    csv = out / "results.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["reducer"], r["model"], int(r["n_components"]), int(r["seed"])) for r in rows}
    tracker = tracker or Tracker(cfg)

    with tracker.parent_run(ex.get("name", "har-dimred")):
        tracker.log_params({"seeds": ex["seeds"], "cv_folds": ex["cv_folds"], "scoring": ex["scoring"],
                            "reducers": cfg["reducers"], "models": cfg["models"],
                            "grouped_cv": ds.groups_train is not None, **clean_info})
        tracker.log_dict(quality_report(ds, cfg.get("cleaning", {}).get("corr_threshold", 0.99)), "data_report.json")

        emb_cache = {}
        for red in cfg["reducers"]:
            for k in _components(red, cfg, n_feat, n_classes):
                for seed in ex["seeds"]:
                    if red == "tsne_transductive":                  # gömme (reducer,k,seed) başına bir kez
                        if (k, seed) not in emb_cache:
                            emb_cache[(k, seed)] = tsne_dataset(ds, k, seed, ex.get("tsne_perplexity", 30),
                                                                str(out / "cache"), tag=f"{len(ds.y_train)}_")
                        (ds_run, embed_t), pipe_red, kk = emb_cache[(k, seed)], "none", k
                    else:
                        ds_run, pipe_red, kk, embed_t = ds, red, k, 0.0
                    for mod in cfg["models"]:
                        key = (red, mod, int(k), int(seed))
                        if key in done:
                            continue
                        done.add(key)
                        log.info("reducer=%s model=%s k=%s seed=%s", *key)
                        pipe = build_pipeline(pipe_red, mod, kk, seed, n_classes, memory=str(out / ".pipeline_cache"),
                                              reducer_opts=(cfg.get("reducer_options") or {}).get(pipe_red))
                        params = {"reducer": red, "model": mod, "n_components": k, "seed": seed}
                        with tracker.run(f"{red}-{mod}-k{k}-s{seed}", params, {"reducer": red, "model": mod}):
                            metrics, _, cm = fit_and_score(pipe, mod, ds_run, seed, ex["cv_folds"],
                                                           ex["scoring"], ex["n_jobs"], extra_fit_time=embed_t)
                            tracker.log_metrics(metrics)
                            tracker.log_params({"best_params": metrics["best_params"]})
                            tracker.log_dict({"confusion_matrix": cm.tolist()}, "confusion_matrix.json")
                        rows.append({**params, **metrics})
                        pd.DataFrame(rows).to_csv(csv, index=False)
        (out / "clean_info.json").write_text(json.dumps(clean_info))
    return pd.DataFrame(rows)
