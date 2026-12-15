import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sklearn.model_selection import ParameterGrid

from har.models import MODELS
from har.pipelines import build_pipeline


def test_ensemble_models_fit_with_every_grid_point():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 12)); y = np.repeat(np.arange(6), 20)
    X[np.arange(120), y] += 3.0                                  # sınıflar ayrılabilir olsun
    for name in ("random_forest", "adaboost"):
        for params in ParameterGrid(MODELS[name][1]):
            pipe = build_pipeline("pca", name, 5, 0, 6).set_params(**params)
            assert pipe.fit(X, y).score(X, y) > 0.5, (name, params)


def test_ensembles_are_deterministic_per_seed():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 8)); y = np.repeat(np.arange(3), 30)
    for name in ("random_forest", "adaboost"):
        a = build_pipeline("none", name, 8, 3, 3).fit(X, y).predict(X)
        b = build_pipeline("none", name, 8, 3, 3).fit(X, y).predict(X)
        assert (a == b).all()
