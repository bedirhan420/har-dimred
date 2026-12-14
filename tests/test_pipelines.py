import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pytest
from har.pipelines import build_pipeline
from har.reducers import REDUCERS
from har.models import MODELS

rng = np.random.RandomState(0)
X = rng.randn(120, 30); y = np.repeat(np.arange(1, 7), 20)

@pytest.mark.parametrize("red", list(REDUCERS))
def test_every_reducer_runs(red):
    k = 2 if red == "tsne" else 5
    assert build_pipeline(red, "logistic_regression", k, 0, 6).fit(X, y).predict(X).shape == y.shape

@pytest.mark.parametrize("m", list(MODELS))
def test_every_model_runs(m):
    assert build_pipeline("pca", m, 5, 0, 6).fit(X, y).predict(X).shape == y.shape

def test_reproducible():
    a = build_pipeline("pca", "svm", 5, 0, 6).fit(X, y).predict(X)
    b = build_pipeline("pca", "svm", 5, 0, 6).fit(X, y).predict(X)
    assert (a == b).all()


def test_tsne_dataset_shapes():
    from har.data import Dataset
    from har.embeddings import tsne_dataset
    ds = Dataset(rng.randn(90, 30), np.repeat(np.arange(1, 4), 30), rng.randn(30, 30), np.repeat(np.arange(1, 4), 10))
    e, secs = tsne_dataset(ds, 2, 0, perplexity=10)
    assert e.X_train.shape == (90, 2) and e.X_test.shape == (30, 2) and secs > 0

def test_clean_drops_duplicates_and_reports():
    from har.data import Dataset
    from har.clean import clean_dataset, quality_report
    Xtr = np.vstack([rng.randn(20, 5), np.zeros((1, 5))]); Xtr = np.vstack([Xtr, Xtr[:3]])
    ds = Dataset(Xtr, np.ones(len(Xtr), int), rng.randn(4, 5), np.ones(4, int))
    out, info = clean_dataset(ds, {"drop_duplicates": True})
    assert info["dropped_duplicate_rows"] == 3 and len(out.X_train) == len(Xtr) - 3
    assert quality_report(ds)["duplicate_rows_train"] == 3


def test_grouped_cv_folds_change_with_seed():
    """Eski hata: StratifiedGroupKFold(shuffle=True) her seed'de aynı katları veriyordu."""
    from har.evaluate import make_cv
    g = np.repeat(np.arange(20), 12); yy = np.tile(np.arange(1, 7), 40); XX = np.zeros((len(g), 1))
    folds = lambda s: sorted(tuple(sorted(set(g[te]))) for _, te in make_cv(5, s, g).split(XX, yy, g))
    assert folds(0) != folds(1)
    for _, te in make_cv(5, 0, g).split(XX, yy, g):          # denek-ayrık
        tr = np.setdiff1d(np.arange(len(g)), te); assert not set(g[tr]) & set(g[te])

def test_tsne_train_embedding_uses_same_mapping_as_test():
    """Eğitim gömmesi gerçek t-SNE koordinatı değil, kendisi hariç kNN eşlemesi olmalı."""
    from har.reducers import TSNEReducer
    r = TSNEReducer(n_components=2, perplexity=10, n_neighbors=5)
    Ztr = r.fit_transform(X)
    assert Ztr.shape == (len(X), 2) and not np.allclose(Ztr, r.embedding_)
    assert r.transform(X[:7]).shape == (7, 2)

def test_autoencoder_hidden_wider_than_bottleneck():
    from har.reducers import AutoencoderReducer
    ae = AutoencoderReducer(n_components=80, hidden=128, max_iter=5).fit(X[:, :30] if X.shape[1] > 30 else X)
    assert ae.ae_.hidden_layer_sizes == (160, 80, 160)

def test_fit_and_score_adds_external_time():
    from har.data import Dataset
    from har.evaluate import fit_and_score
    g = np.repeat(np.arange(10), 12)
    ds = Dataset(X, y, X[:30], y[:30], g, np.repeat(np.arange(100, 103), 10))
    m, est, cm = fit_and_score(build_pipeline("none", "knn", 30, 0, 6), "knn", ds, 0, 3, "f1_macro", 1, extra_fit_time=5.0)
    assert m["fit_time_s"] >= 5.0 and m["embed_time_s"] == 5.0 and cm.shape == (6, 6)

def test_grid_edge_check_flags_upper_edge():
    import pandas as pd
    from har.analysis import grid_edge_check
    df = pd.DataFrame({"reducer": ["none"] * 4, "model": ["knn"] * 4, "n_components": [30] * 4, "seed": range(4),
                       "cv_score": .9, "accuracy": .9, "f1_macro": .9, "fit_time_s": 1., "predict_time_s": .1,
                       "best_params": ["{'clf__n_neighbors': 41}"] * 4})
    out = grid_edge_check(df)
    assert out.loc[out.what == "knn:clf__n_neighbors", "warning"].str.len().iloc[0] > 0

def test_model_path_differs_per_config():
    from har.deploy import model_path
    assert model_path({"mlflow": {"registered_model_name": "a"}}) != model_path({"mlflow": {"registered_model_name": "b"}})


def test_demo_synthetic_generator_shapes_and_range():
    """Sunum demosundaki sentetik üretici: plan sırasını, etiketleri ve [-1, 1] aralığını korumalı."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from demo_tab import make_synthetic
    Xr = np.random.default_rng(0).uniform(-1, 1, (60, 561)); yr = np.repeat(np.arange(1, 7), 10)
    Xs, ys = make_synthetic(Xr, yr, [(5, 4), (1, 3)], sigma=0.3, seed=1)
    assert Xs.shape == (7, 561) and list(ys) == [5] * 4 + [1] * 3
    assert Xs.min() >= -1 and Xs.max() <= 1


def test_select_champion_prefers_noise_robust_candidate():
    """İki ölçütlü seçim: ÇD toleransı içindeki adaylardan gürültülü ÇD skoru yüksek olan seçilmeli."""
    import pandas as pd
    from har.data import Dataset
    from har.selection import select_champion
    g = np.repeat(np.arange(10), 12); yt = np.tile(np.arange(1, 7), 20)   # gerçek veride olduğu gibi her denekte 6 sınıf
    ds = Dataset(X, yt, X[:30], yt[:30], g, np.repeat(np.arange(100, 103), 10))
    summ = pd.DataFrame({"reducer": ["lda", "lda_shrinkage", "pca"], "model": ["knn"] * 3, "n_components": [5, 5, 5],
                         "cv_score_mean": [0.95, 0.945, 0.80]})
    res = pd.DataFrame({"reducer": ["lda", "lda_shrinkage"], "model": ["knn"] * 2, "n_components": [5, 5], "seed": [0, 0],
                        "best_params": ["{'clf__n_neighbors': 5}"] * 2})
    cfg = {"experiment": {"cv_folds": 3}, "selection": {"cv_tolerance": 0.01, "noise_sigma": 0.05, "noise_repeats": 1}}
    chosen, tab = select_champion(cfg, summ, res, ds)
    assert set(tab.reducer) == {"lda", "lda_shrinkage"} and tab.secildi.sum() == 1   # pca tolerans dışında
    assert chosen.reducer == tab.loc[tab.secildi, "reducer"].iloc[0]
    cfg["selection"]["noise_sigma"] = 0                                                # eski davranış: yalnızca ÇD
    assert select_champion(cfg, summ, res, ds)[0].reducer == "lda"
