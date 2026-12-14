"""t-SNE'nin transform() metodu yoktur. Ödevde t-SNE ile eğitim/test istendiği için
TRANSDUKTİF yaklaşım kullanılır: etiket kullanmadan eğitim+test özniteliklerine birlikte
fit_transform uygulanır, sonra eğitim gömmesiyle model eğitilip test gömmesiyle test edilir.
Bu yöntem dağıtıma (deploy) uygun değildir; makalede sınırlılık olarak belirtilmelidir.

Gömme pipeline DIŞINDA yapıldığı için süresi ayrıca ölçülür ve döndürülür; deney kodu bu süreyi
fit_time_s'e ekler (aksi halde yöntem olduğundan çok daha hızlı görünür)."""
import json, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from .data import Dataset


def tsne_dataset(ds: Dataset, k: int, seed: int, perplexity: float = 30, cache_dir: str | None = None,
                 tag: str = "") -> tuple[Dataset, float]:
    """(gömülmüş veri seti, gömme süresi sn) döndürür. Süre önbellekle birlikte saklanır."""
    cache = Path(cache_dir) / f"tsne_{tag}k{k}_s{seed}_n{len(ds.X_train)}.npy" if cache_dir else None
    meta = cache.with_suffix(".json") if cache is not None else None
    if cache is not None and cache.exists() and meta.exists():
        Z = np.load(cache)
        secs = json.loads(meta.read_text())["embed_time_s"]
    else:
        t0 = time.perf_counter()
        sc = StandardScaler().fit(ds.X_train)                  # ölçekleyici yalnızca eğitime fit edilir
        X = sc.transform(np.vstack([ds.X_train, ds.X_test]))
        X = PCA(n_components=min(50, X.shape[1]), random_state=seed).fit_transform(X)   # hız için ön indirgeme
        Z = TSNE(n_components=k, perplexity=perplexity, init="pca", random_state=seed).fit_transform(X)
        secs = time.perf_counter() - t0
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True); np.save(cache, Z)
            meta.write_text(json.dumps({"embed_time_s": secs}))
    n = len(ds.X_train)
    return Dataset(Z[:n], ds.y_train, Z[n:], ds.y_test, ds.groups_train, ds.groups_test), secs
