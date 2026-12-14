"""6 boyut indirgeme yönteminin 2B karşılaştırmalı görselleştirmesi."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def _fit_autoencoder_2d(X: np.ndarray, seed: int, ae_opts: dict | None = None) -> np.ndarray:
    opts = ae_opts or {}
    hidden = int(opts.get("hidden", 128))
    max_iter = int(opts.get("max_iter", 500))
    n_iter_no_change = int(opts.get("n_iter_no_change", 15))
    ae = MLPRegressor(
        hidden_layer_sizes=(hidden, 2, hidden),
        activation="relu",
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=n_iter_no_change,
        random_state=seed,
    ).fit(X, X)
    h1 = np.maximum(0.0, X @ ae.coefs_[0] + ae.intercepts_[0])
    return np.maximum(0.0, h1 @ ae.coefs_[1] + ae.intercepts_[1])


def embed_plots(X, y, labels, path, seed=0, max_n=3000, perplexity=30, ae_opts=None):
    X = np.asarray(X)
    y = np.asarray(y)

    # İlk max_n satırı kesmek yerine sınıflara göre dengeli alt örneklem al
    if max_n is not None and len(X) > max_n:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_n, random_state=seed)
        idx, _ = next(splitter.split(X, y))
        X, y = X[idx], y[idx]

    X = StandardScaler().fit_transform(X)
    Xp = PCA(n_components=min(50, X.shape[1]), random_state=seed).fit_transform(X)

    embs = {
        "PCA (Doğrusal)": PCA(n_components=2, random_state=seed).fit_transform(X),
        "ICA (Doğrusal)": FastICA(
            n_components=2, whiten="unit-variance", max_iter=1000, random_state=seed
        ).fit_transform(X),
        "LDA (Denetimli)": LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y),
        "LLE (Manifold)": LocallyLinearEmbedding(
            n_components=2, n_neighbors=15, random_state=seed, n_jobs=-1
        ).fit_transform(X),
        "Autoencoder (Darboğaz)": _fit_autoencoder_2d(X, seed=seed, ae_opts=ae_opts),
        "t-SNE (Komşuluk)": TSNE(
            n_components=2, perplexity=perplexity, init="pca", random_state=seed
        ).fit_transform(Xp),
    }

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (title, emb) in zip(axes.ravel(), embs.items()):
        for c, lab in enumerate(labels, 1):
            mask = y == c
            ax.scatter(emb[mask, 0], emb[mask, 1], s=6, alpha=0.7, edgecolors="none", label=lab)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25, linestyle="--")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        ncol=len(labels),
        markerscale=3,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(path, dpi=200)
    plt.close(fig)