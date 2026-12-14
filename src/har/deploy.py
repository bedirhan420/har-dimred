"""En iyi (dağıtılabilir) konfigürasyonu tüm eğitim verisiyle yeniden eğitir;
MLflow Model Registry'ye 'champion' olarak kaydeder ve joblib yedeği bırakır."""
import joblib
from pathlib import Path
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score
from .evaluate import make_cv
from .models import param_grid
from .pipelines import build_pipeline


def model_path(cfg: dict) -> str:
    """Her config kendi joblib yedeğini yazar; hızlı deneme tam koşunun modelinin üzerine yazmaz."""
    return f"models/{(cfg.get('mlflow') or {}).get('registered_model_name', 'har-best-model')}.joblib"


def train_final(ds, reducer, model, k, seed, cv_folds, tracker, labels=None, path="models/har-best-model.joblib"):
    pipe = build_pipeline(reducer, model, k, seed, len(set(ds.y_train)))
    gs = GridSearchCV(pipe, param_grid(model), cv=make_cv(cv_folds, seed, ds.groups_train),
                      scoring="f1_macro", n_jobs=-1).fit(ds.X_train, ds.y_train, groups=ds.groups_train)
    best = gs.best_estimator_
    pred = best.predict(ds.X_test)
    metrics = {"test_accuracy": accuracy_score(ds.y_test, pred),
               "test_f1_macro": f1_score(ds.y_test, pred, average="macro"), "cv_score": gs.best_score_}
    with tracker.run(f"final-{reducer}-{model}-k{k}",
                     {"reducer": reducer, "model": model, "n_components": k, "seed": seed,
                      "best_params": gs.best_params_}, {"stage": "final"}):
        tracker.log_metrics(metrics)
        uri = tracker.log_model_and_register(best, input_example=ds.X_train[:5])
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    joblib.dump({"pipeline": best, "labels": labels, "n_features": ds.X_train.shape[1]}, path)
    return best, metrics, uri
