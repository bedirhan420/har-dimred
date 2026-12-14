"""Streamlit sürümleri arası uyumluluk."""
import streamlit as _st_ver


def _stretch() -> dict:
    """Streamlit >= 1.46: width="stretch"; daha eski sürümler: use_container_width=True (sonraki sürümlerde kaldırıldı)."""
    try:
        major, minor = (int(x) for x in _st_ver.__version__.split(".")[:2])
    except Exception:
        return {"width": "stretch"}
    return {"width": "stretch"} if (major, minor) >= (1, 46) else {"use_container_width": True}


STRETCH = _stretch()
