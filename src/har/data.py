"""Veri yükleme + doğrulama. Tek sorumluluk: ham veriyi güvenli şekilde sağlamak."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    groups_train: np.ndarray | None = None   # denek (subject) kimlikleri
    groups_test: np.ndarray | None = None

def _find(d: Path, split: str, name: str) -> Path:
    """Önce orijinal UCI düzeni (data_dir/train/X_train.txt), yoksa düz düzen (data_dir/X_train.txt)."""
    for p in (d / split / name, d / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} bulunamadı: {d / split / name} veya {d / name}")


def _subject_path(d: Path, spec: str, split: str) -> Path:
    """config'deki yol (örn. train/subject_train.txt) data_dir'e göre; bulunamazsa dosya adıyla alternatifleri dener."""
    for p in (d / spec, d / split / Path(spec).name, d / Path(spec).name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{spec} bulunamadı ({d} altında)")


def load_dataset(data_dir: str, subject_train: str | None = None, subject_test: str | None = None) -> Dataset:
    d = Path(data_dir)
    ds = Dataset(
        np.loadtxt(_find(d, "train", "X_train.txt")), np.loadtxt(_find(d, "train", "y_train.txt"), dtype=int),
        np.loadtxt(_find(d, "test", "X_test.txt")), np.loadtxt(_find(d, "test", "y_test.txt"), dtype=int),
        np.loadtxt(_subject_path(d, subject_train, "train"), dtype=int) if subject_train else None,
        np.loadtxt(_subject_path(d, subject_test, "test"), dtype=int) if subject_test else None)
    validate(ds)
    return ds

def validate(ds: Dataset) -> None:
    assert ds.X_train.shape[1] == ds.X_test.shape[1], "Öznitelik sayısı uyuşmuyor"
    assert len(ds.X_train) == len(ds.y_train) and len(ds.X_test) == len(ds.y_test)
    assert not np.isnan(ds.X_train).any() and not np.isnan(ds.X_test).any(), "NaN var"
    assert set(np.unique(ds.y_train)) == set(np.unique(ds.y_test)), "Sınıf kümeleri farklı"
    if ds.groups_train is not None:
        assert len(ds.groups_train) == len(ds.y_train)
    if ds.groups_test is not None:
        assert len(ds.groups_test) == len(ds.y_test)
    if ds.groups_train is not None and ds.groups_test is not None:
        assert not set(ds.groups_train) & set(ds.groups_test), "Train/test denekleri çakışıyor"

