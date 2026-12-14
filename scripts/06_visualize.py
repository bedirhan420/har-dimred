"""ADIM 6 - 6 boyut indirgeme yönteminin (PCA, ICA, LDA, LLE, AE, t-SNE) 2B karşılaştırması."""
import argparse
from pathlib import Path
import _common  # noqa: F401
from har.config import load_config
from har.experiment import prepare
from har.viz import embed_plots

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
a = ap.parse_args()

cfg = load_config(a.config)
ds, _ = prepare(cfg)
out = Path(cfg["experiment"]["results_dir"])
out.mkdir(exist_ok=True, parents=True)

embed_plots(
    ds.X_train,
    ds.y_train,
    cfg["data"]["labels"],
    out / "embeddings_2d.png",
    perplexity=cfg["experiment"].get("tsne_perplexity", 30),
    ae_opts=cfg.get("reducer_options", {}).get("autoencoder"),
)
print("Kaydedildi:", out / "embeddings_2d.png")