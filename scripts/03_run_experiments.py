"""ADIM 3 - Tüm ızgara: {orijinal + 6 indirgeyici} x {6 algoritma} x k x seed. MLflow'a kaydeder."""
import argparse, logging
import _common  # noqa: F401
from har.config import load_config
from har.experiment import run

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
df = run(load_config(a.config))
print(f"{len(df)} deney tamamlandı.")
