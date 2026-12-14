"""MLflow sarmalayıcı. mlflow kurulu değilse veya config'de kapalıysa hiçbir şey yapmaz (no-op),
böylece deney kodu MLflow'dan bağımsız çalışır."""
import logging, math
from contextlib import contextmanager

log = logging.getLogger(__name__)

_SKOPS_TRUSTED = ["sklearn.metrics._dist_metrics.EuclideanDistance64", "sklearn.neighbors._kd_tree.KDTree"]


class Tracker:
    def __init__(self, cfg: dict):
        m = (cfg.get("mlflow") or {})
        self.cfg, self.enabled, self.mlflow = m, bool(m.get("enabled", False)), None
        if self.enabled:
            try:
                import mlflow
                import mlflow.sklearn  # noqa: F401
            except ImportError:
                log.warning("mlflow kurulu değil; izleme kapalı. `pip install mlflow`")
                self.enabled = False
                return
            mlflow.set_tracking_uri(m.get("tracking_uri", "sqlite:///mlflow.db"))
            mlflow.set_experiment(m.get("experiment_name", "har-dimred"))
            self.mlflow = mlflow

    @contextmanager
    def parent_run(self, name):
        if not self.enabled:
            yield None; return
        with self.mlflow.start_run(run_name=name) as r:
            yield r

    @contextmanager
    def run(self, name, params=None, tags=None):
        if not self.enabled:
            yield None; return
        with self.mlflow.start_run(run_name=name, nested=True) as r:
            self.mlflow.log_params({k: str(v)[:250] for k, v in (params or {}).items()})
            if tags:
                self.mlflow.set_tags({k: str(v) for k, v in tags.items()})
            yield r

    def log_params(self, params):
        if self.enabled:
            self.mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log_metrics(self, metrics: dict):
        if self.enabled:
            ok = {k: float(v) for k, v in metrics.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
            self.mlflow.log_metrics(ok)

    def log_dict(self, d, name):
        if self.enabled:
            self.mlflow.log_dict(d, name)

    def log_artifact(self, path, artifact_path=None):
        if self.enabled:
            self.mlflow.log_artifact(str(path), artifact_path)

    def log_model_and_register(self, pipe, input_example=None):
        """Modeli çalıştırmaya yazar, Model Registry'ye kaydeder, 'champion' takma adını atar."""
        if not self.enabled:
            return None
        # skops serileştirmesi kullanan MLflow sürümlerinde KNN (KDTree) gibi tipler için güvenilir-tip listesi gerekir.
        trusted = list(_SKOPS_TRUSTED)
        try:                                     # eğer skops kuruluysa bu pipeline'ın tiplerini otomatik de ekle
            from skops.io import dumps, get_untrusted_types
            trusted = sorted(set(trusted) | set(get_untrusted_types(data=dumps(pipe))))
        except Exception:
            pass
        info = None
        # sırayla dene: (MLflow 3 name= | MLflow 2 artifact_path) x (skops_trusted_types var | yok)
        for kw in ({"name": "model", "skops_trusted_types": trusted}, {"artifact_path": "model", "skops_trusted_types": trusted},
                   {"name": "model"}, {"artifact_path": "model"}):
            try:
                info = self.mlflow.sklearn.log_model(pipe, input_example=input_example, **kw)
                break
            except TypeError as e:               # bu sürümde desteklenmeyen argüman
                last = e
        if info is None:
            raise last
        run_id = self.mlflow.active_run().info.run_id
        name = self.cfg.get("registered_model_name", "har-best-model")
        uri = getattr(info, "model_uri", None) or f"runs:/{run_id}/model"
        mv = self.mlflow.register_model(uri, name)
        try:
            from mlflow.tracking import MlflowClient
            MlflowClient().set_registered_model_alias(name, self.cfg.get("alias", "champion"), mv.version)
        except Exception as e:  # eski MLflow sürümleri
            log.warning("alias atanamadı: %s", e)
        return f"models:/{name}@{self.cfg.get('alias', 'champion')}"
