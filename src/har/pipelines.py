"""sabit-öznitelik filtresi -> scaler -> reducer -> classifier. Hepsi Pipeline içinde olduğundan ölçekleyici ve
indirgeyici CV'nin her katında SADECE eğitim kısmına fit edilir (veri sızıntısı yok)."""
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from .models import make_model
from .reducers import make_reducer

def build_pipeline(reducer: str, model: str, n_components: int, seed: int, n_classes: int, memory=None, reducer_opts=None) -> Pipeline:
    # memory: indirgeyici/ölçekleyici fit sonuçları katman başına önbelleğe alınır; aynı CV katında
    # farklı sınıflandırıcı hiperparametreleri için indirgeyici yeniden eğitilmez (AE/LLE/ICA'da büyük hız kazancı).
    return Pipeline([
        ("constant_filter", VarianceThreshold(0.0)),   # sabit öznitelikler pipeline içinde atılır
        ("scaler", StandardScaler()),
        ("reducer", make_reducer(reducer, n_components, seed, n_classes, **(reducer_opts or {}))),
        ("clf", make_model(model, seed)),
    ], memory=memory)
