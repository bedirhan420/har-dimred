"""Boyut indirgeyiciler: hepsi sklearn Transformer arayüzünde (fit/transform).
Registry deseni: yeni yöntem = bir fonksiyon + sözlüğe bir satır."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor


class AutoencoderReducer(BaseEstimator, TransformerMixin):
    """Bağımlılıksız (sklearn) autoencoder: X -> h -> k -> h -> X,  h = max(hidden, 2k).
    Darboğaz (k) her zaman gizli katmandan dar kalsın diye h büyük k'lerde otomatik büyür.
    Kodlayıcı katmanlarının ağırlıklarıyla transform yapılır."""
    def __init__(self, n_components=20, hidden=128, max_iter=200, n_iter_no_change=10, random_state=0):
        self.n_components, self.hidden = n_components, hidden
        self.max_iter, self.n_iter_no_change, self.random_state = max_iter, n_iter_no_change, random_state

    def fit(self, X, y=None):
        h = max(self.hidden, 2 * self.n_components)
        self.ae_ = MLPRegressor(
            hidden_layer_sizes=(h, self.n_components, h),
            activation="relu", max_iter=self.max_iter, early_stopping=True, n_iter_no_change=self.n_iter_no_change,
            random_state=self.random_state)
        self.ae_.fit(X, X)
        return self

    def transform(self, X):
        h = X
        for W, b in list(zip(self.ae_.coefs_, self.ae_.intercepts_))[:2]:  # encoder
            h = np.maximum(h @ W + b, 0)
        return h


class TSNEReducer(BaseEstimator, TransformerMixin):
    """Dağıtılabilir (inductive) t-SNE: t-SNE yalnızca EĞİTİM verisine uygulanır; ham öznitelik ->
    t-SNE koordinatı eşlemesi mesafe-ağırlıklı kNN regresyonu ile öğrenilir. Yeni örnekler bu
    eşleme ile gömülür (out-of-sample extension).

    Eğitim/test tutarlılığı: eğitim noktalarına gerçek t-SNE koordinatı verilirse sınıflandırıcı
    test noktalarından (kNN ile yumuşatılmış koordinat) farklı bir dağılım görür. Bu yüzden
    fit_transform, eğitim noktalarını da AYNI eşlemeyle ama noktanın kendisini dışarıda bırakarak
    (leave-one-out kNN) gömer. transform() yeni veriler içindir."""
    def __init__(self, n_components=2, perplexity=30, pca_dim=50, n_neighbors=10, random_state=0):
        self.n_components, self.perplexity, self.pca_dim = n_components, perplexity, pca_dim
        self.n_neighbors, self.random_state = n_neighbors, random_state

    def _fit(self, X):
        self.pca_ = PCA(n_components=min(self.pca_dim, X.shape[1]), random_state=self.random_state)
        Xp = self.pca_.fit_transform(X)
        Z = TSNE(n_components=self.n_components, perplexity=min(self.perplexity, max(5, (len(X) - 1) / 3)),
                 init="pca", random_state=self.random_state).fit_transform(Xp)
        self.embedding_ = Z
        self.mapper_ = KNeighborsRegressor(n_neighbors=self.n_neighbors, weights="distance").fit(Xp, Z)
        return Xp

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        Xp = self._fit(X)
        k = min(self.n_neighbors, len(Xp) - 1)
        dist, idx = self.mapper_.kneighbors(Xp, n_neighbors=k + 1)
        dist, idx = dist[:, 1:], idx[:, 1:]                      # ilk komşu noktanın kendisi
        w = 1.0 / np.maximum(dist, 1e-12)
        return (self.embedding_[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)

    def transform(self, X):
        return self.mapper_.predict(self.pca_.transform(X))


REDUCERS = {
    "none":        lambda k, s, c, **o: "passthrough",
    "pca":         lambda k, s, c, **o: PCA(n_components=k, random_state=s),
    "ica":         lambda k, s, c, **o: FastICA(n_components=k, random_state=s, max_iter=2000, tol=1e-3, whiten="unit-variance"),
    "lda":         lambda k, s, c, **o: LinearDiscriminantAnalysis(n_components=min(k, c - 1)),
    # Büzülmeli (Ledoit-Wolf) LDA: 561 özniteliğin çoğu birbirine çok yakın olduğundan kovaryans matrisi neredeyse
    # tekildir; standart LDA ayırtaç ağırlıklarını çok büyütür ve küçük gürültüye aşırı duyarlı olur. Büzülme
    # kovaryansı köşegene doğru düzenleyerek ağırlıkları sınırlar.
    "lda_shrinkage": lambda k, s, c, **o: LinearDiscriminantAnalysis(n_components=min(k, c - 1), solver="eigen",
                                                                     shrinkage="auto"),
    "lle":         lambda k, s, c, **o: LocallyLinearEmbedding(n_components=k, n_neighbors=max(k + 1, 15), random_state=s, n_jobs=1),
    "autoencoder": lambda k, s, c, **o: AutoencoderReducer(n_components=k, random_state=s, **o),
    "tsne":        lambda k, s, c, **o: TSNEReducer(n_components=k, random_state=s, **o),   # dağıtılabilir (inductive)
}

def make_reducer(name: str, n_components: int, seed: int, n_classes: int, **opts):
    return REDUCERS[name](n_components, seed, n_classes, **opts)
