"""Veri kalite raporu + temizleme. Kurallar eğitim verisinden öğrenilir, teste aynen uygulanır."""
import numpy as np
from .data import Dataset


def _hashes(X):
    return [hash(r.tobytes()) for r in np.ascontiguousarray(X)]


def quality_report(ds: Dataset, corr_threshold: float = 0.99) -> dict:
    Xtr, Xte = ds.X_train, ds.X_test
    h_tr, h_te = _hashes(Xtr), _hashes(Xte)
    corr = np.corrcoef(Xtr, rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    rep = {
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "n_features": int(Xtr.shape[1]),
        "nan_train": int(np.isnan(Xtr).sum()), "nan_test": int(np.isnan(Xte).sum()),
        "value_min": float(Xtr.min()), "value_max": float(Xtr.max()),
        "constant_features": int((Xtr.std(0) == 0).sum()),
        "duplicate_rows_train": int(len(h_tr) - len(set(h_tr))),
        "rows_shared_train_test": int(len(set(h_tr) & set(h_te))),
        "feature_pairs_abs_corr_gt_threshold": int((np.abs(np.nan_to_num(corr[iu])) > corr_threshold).sum()),
        "class_counts_train": {int(k): int(v) for k, v in zip(*np.unique(ds.y_train, return_counts=True))},
        "class_counts_test": {int(k): int(v) for k, v in zip(*np.unique(ds.y_test, return_counts=True))},
    }
    if ds.groups_train is not None:
        rep["n_subjects_train"] = int(len(np.unique(ds.groups_train)))
    if ds.groups_test is not None:
        rep["n_subjects_test"] = int(len(np.unique(ds.groups_test)))
    return rep


def clean_dataset(ds: Dataset, cfg: dict | None = None):
    cfg = cfg or {}
    keep_cols = np.ones(ds.X_train.shape[1], dtype=bool)
    if cfg.get("drop_constant", True):
        keep_cols = ds.X_train.std(0) > 0
    Xtr, Xte = ds.X_train[:, keep_cols], ds.X_test[:, keep_cols]
    ytr, gtr = ds.y_train, ds.groups_train
    n_dup = 0
    if cfg.get("drop_duplicates", True):
        _, first = np.unique(np.ascontiguousarray(Xtr), axis=0, return_index=True)
        mask = np.zeros(len(Xtr), dtype=bool); mask[first] = True
        n_dup = int((~mask).sum())
        Xtr, ytr = Xtr[mask], ytr[mask]
        gtr = None if gtr is None else gtr[mask]
    out = Dataset(Xtr, ytr, Xte, ds.y_test, gtr, ds.groups_test)
    return out, {"dropped_constant_features": int((~keep_cols).sum()), "dropped_duplicate_rows": n_dup}
