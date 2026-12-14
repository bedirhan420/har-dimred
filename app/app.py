"""streamlit run app/app.py
Model, MLflow Model Registry'den ('champion' takma adı) yüklenir; erişilemezse models/<registered_model_name>.joblib kullanılır.
Girdi: başlıksız CSV/TXT, 561 sütun (UCI HAR öznitelikleri)."""
import io, os, sys
from pathlib import Path
import pandas as pd
import streamlit as st
from st_compat import STRETCH
import yaml
from results_tab import render_results_tab
from demo_tab import render_demo_tab, TR
import altair as alt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = os.environ.get("HAR_CONFIG", "config.yaml")   # tam koşu modeli için: HAR_CONFIG=config.yaml streamlit run app/app.py
cfg = yaml.safe_load(open(ROOT / CONFIG, encoding="utf-8"))
os.chdir(ROOT)                                        # göreli yollar (results/, mlflow.db) proje kökünden çözülsün
labels = cfg["data"]["labels"]

st.set_page_config(page_title="HAR Boyut İndirgeme & Tahmin", layout="wide")

tab_pred, tab_demo, tab_results = st.tabs(["Canlı Tahmin", "Sunum Demosu", "Deney Sonuçları"])

with tab_pred:
    @st.cache_resource
    def load_model():
        m = cfg.get("mlflow", {})
        uri_cfg = os.environ.get("MLFLOW_TRACKING_URI", m.get("tracking_uri", ""))
        use_mlflow = m.get("enabled") and os.environ.get("HAR_NO_MLFLOW") != "1"
        if use_mlflow and uri_cfg.startswith("sqlite:///") and not (ROOT / uri_cfg[len("sqlite:///"):]).exists():
            use_mlflow = False                     # bulut dağıtımı: mlflow.db yok → sessizce joblib'e geç
        if use_mlflow:
            try:
                import mlflow  # noqa: F401
            except ImportError:
                use_mlflow = False                 # dağıtım ortamında mlflow kurulu değil
        if use_mlflow:
            try:
                import mlflow, mlflow.sklearn
                mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", m.get("tracking_uri")))
                uri = f"models:/{m['registered_model_name']}@{m.get('alias', 'champion')}"
                return mlflow.sklearn.load_model(uri), f"MLflow Registry ({uri})"
            except Exception as e:
                st.warning(f"MLflow'dan yüklenemedi, joblib kullanılıyor: {e}")
        import joblib
        name = m.get("registered_model_name", "har-best-model")
        cands = [ROOT / "models" / f"{name}.joblib"]
        if name == "har-best-model":
            cands.append(ROOT / "models" / "best_pipeline.joblib")   # eski sürümün dosya adı (yalnızca tam koşu)
        for p in cands:
            if p.exists():
                return joblib.load(p)["pipeline"], str(p.relative_to(ROOT))
        st.error("Kayıtlı model yok. Önce scripts/05_register_best.py çalıştırın."); st.stop()


    st.title("İnsan Aktivitesi Tanıma (HAR)")
    pipe, source = load_model()
    st.caption(f"Model kaynağı: {source}  |  config: {CONFIG}")
    f = st.file_uploader("561 öznitelikli CSV/TXT (başlıksız)", type=["csv", "txt"])
    if f:
        raw = f.getvalue()                      # UCI .txt: boşlukla ayrık; .csv: virgülle ayrık
        X = pd.read_csv(io.BytesIO(raw), header=None, sep="," if b"," in raw[:5000] else r"\s+").values
        if X.shape[1] != 561:
            st.error(f"561 sütun bekleniyor, {X.shape[1]} geldi")
        else:
            pred = [TR[labels[p - 1]] for p in pipe.predict(X)]
            c1, c2 = st.columns([1, 2])
            c1.dataframe(pd.DataFrame({"pencere": range(len(pred)), "tahmin": pred}), hide_index=True, height=320)
            counts = pd.Series(pred).value_counts().rename_axis("etkinlik").reset_index(name="pencere")
            c2.altair_chart(alt.Chart(counts).mark_bar().encode(
                x=alt.X("pencere:Q", title="Pencere sayısı"), y=alt.Y("etkinlik:N", sort="-x", title=None),
                tooltip=["etkinlik", "pencere"]).properties(height=320), **STRETCH)

with tab_demo:
    render_demo_tab(load_model()[0], labels, cfg["data"]["dir"], model_key=load_model()[1])

with tab_results:
    render_results_tab(cfg["experiment"]["results_dir"])