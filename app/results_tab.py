"""Streamlit 'Deney Sonuçları' sekmesi: results/ altındaki CSV, JSON ve görselleri canlı sunar."""
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from st_compat import STRETCH

METRIC_LABELS = {
    "f1_macro_mean": "Test F1-Macro",
    "cv_score_mean": "Eğitim CV Skoru (F1-Macro)",
    "accuracy_mean": "Test Doğruluğu",
    "subject_acc_min_mean": "En Zorlu Denek Doğruluğu",
}


REDUCER_NAMES = {"none": "Orijinal veri", "pca": "PCA", "ica": "ICA", "lda": "LDA", "lda_shrinkage": "Büzülmeli LDA",
                 "lle": "LLE", "autoencoder": "Otokodlayıcı", "tsne": "t-SNE", "tsne_transductive": "t-SNE (transdüktif)"}
MODEL_NAMES = {"knn": "KNN", "naive_bayes": "Naive Bayes", "decision_tree": "Karar ağacı", "logistic_regression": "Lojistik regresyon",
               "ann": "Yapay sinir ağı (YSA)", "svm": "SVM", "random_forest": "Rastgele orman", "adaboost": "AdaBoost"}


@st.cache_data
def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _find_wilcoxon_df(res_dir: Path) -> pd.DataFrame | None:
    for p in sorted(res_dir.glob("*.csv")):
        try:
            cols = set(pd.read_csv(p, nrows=0).columns)
        except Exception:
            continue
        if {"reducer", "mean_diff", "p_holm"}.issubset(cols) or {
            "reducer", "mean_diff", "ci_low", "ci_high"
        }.issubset(cols):
            return _load_csv(str(p))
    return None

def _available_dirs(default_dir: str) -> list[str]:
    candidates = [default_dir, "results_v2", "results_fast_v2", "results", "results_fast"]
    seen, found = set(), []
    for c in candidates:
        p = Path(c)
        if c not in seen and (p / "summary.csv").exists():
            seen.add(c)
            found.append(c)
    return found


def _best_by_cv(df: pd.DataFrame) -> pd.DataFrame:
    pick = "cv_score_mean" if "cv_score_mean" in df.columns else "f1_macro_mean"
    idx = df.groupby(["reducer", "model"])[pick].idxmax()
    return df.loc[idx].copy()


def render_results_tab(default_results_dir: str = "results") -> None:
    dirs = _available_dirs(default_results_dir)
    if not dirs:
        st.warning("Sonuç klasöründe (`results/summary.csv`) analiz çıktısı bulunamadı. Önce `04_analyze.py` çalıştırın.")
        return

    c_dir, c_info = st.columns([1.2, 3])
    selected_dir = c_dir.selectbox("Sonuç Klasörü", dirs, index=0)
    res_dir = Path(selected_dir)

    summary_df = _load_csv(str(res_dir / "summary.csv"))
    best_df = _best_by_cv(summary_df)
    raw_csv = res_dir / "results.csv"
    n_runs = len(_load_csv(str(raw_csv))) if raw_csv.exists() else len(summary_df)
    c_info.caption(f"Kaynak: `{res_dir}/summary.csv` • Toplam deney kaydı: **{n_runs}** • Konfigürasyon satırı: **{len(summary_df)}**")

    # --- 1. Üst Özet Kartları (KPI) ---
    deployable = best_df[best_df["reducer"] != "tsne_transductive"]
    pick_col = "cv_score_mean" if "cv_score_mean" in deployable.columns else "f1_macro_mean"
    champ = deployable.sort_values(pick_col, ascending=False).iloc[0]
    champ_label = "Şampiyon (CV Seçimi)"
    sel_csv = res_dir / "selection_candidates.csv"          # 05_register_best: iki ölçütlü seçim (ÇD + gürültülü ÇD)
    if sel_csv.exists():
        win = _load_csv(str(sel_csv))
        win = win[win["secildi"]] if "secildi" in win.columns else win.head(1)
        m = best_df[(best_df.reducer == win.reducer.iloc[0]) & (best_df.model == win.model.iloc[0])]
        if len(m):
            champ, champ_label = m.iloc[0], "Şampiyon (ÇD + gürültü)"

    # Şampiyonun adı ayrı bir satırda: metrik kartına sığmayıp "LDA_SHRINK…" diye kesiliyordu
    red_name = REDUCER_NAMES.get(champ["reducer"], champ["reducer"])
    mod_name = MODEL_NAMES.get(champ["model"], champ["model"])
    st.caption(champ_label)
    st.markdown(f"### {red_name} ({int(champ['n_components'])} bileşen) + {mod_name}")

    k2, k3, k4, k5 = st.columns(4)
    if "cv_score_mean" in champ:
        k2.metric("Eğitim ÇD (makro F1)", f"{champ['cv_score_mean']:.4f}")
    k3.metric("Test makro F1", f"{champ['f1_macro_mean']:.4f}")
    k4.metric("Test doğruluğu", f"%{champ['accuracy_mean'] * 100:.2f}")
    if "subject_acc_min_mean" in champ:
        k5.metric("En zorlu denek", f"%{champ['subject_acc_min_mean'] * 100:.2f}", f"Eğitim: {champ['fit_time_s_mean']:.2f} sn",
                  delta_color="off")

    st.divider()

    # --- 2. Filtre Çubuğu ---
    all_reducers = sorted(summary_df["reducer"].unique().tolist())
    all_models = sorted(summary_df["model"].unique().tolist())
    available_metrics = [m for m in METRIC_LABELS if m in summary_df.columns]

    f1, f2, f3 = st.columns([2, 2, 1.5])
    sel_reducers = f1.multiselect("İndirgeyiciler", all_reducers, default=all_reducers)
    sel_models = f2.multiselect("Sınıflandırıcılar", all_models, default=all_models)
    metric = f3.selectbox("Isı Haritası / Eksen Metriği", available_metrics, format_func=lambda m: METRIC_LABELS[m])

    filt_best = best_df[best_df["reducer"].isin(sel_reducers) & best_df["model"].isin(sel_models)]
    filt_all = summary_df[summary_df["reducer"].isin(sel_reducers) & summary_df["model"].isin(sel_models)]

    if filt_best.empty:
        st.info("Seçilen filtrelere uyan kayıt yok.")
        return

    # --- 3. İndirgeyici × Model Isı Haritası ---
    st.subheader("İndirgeyici × Sınıflandırıcı Isı Haritası (CV ile Seçilen En İyi k)")
    base_heat = alt.Chart(filt_best).encode(
        x=alt.X("reducer:N", title="İndirgeyici"),
        y=alt.Y("model:N", title="Sınıflandırıcı"),
        tooltip=[
            alt.Tooltip("reducer:N", title="İndirgeyici"),
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("n_components:Q", title="Bileşen (k)"),
            alt.Tooltip("cv_score_mean:Q", title="CV Skoru", format=".4f"),
            alt.Tooltip("f1_macro_mean:Q", title="Test F1", format=".4f"),
            alt.Tooltip("accuracy_mean:Q", title="Test Doğruluk", format=".4f"),
            alt.Tooltip("fit_time_s_mean:Q", title="Eğitim Süresi (s)", format=".3f"),
        ],
    )
    rects = base_heat.mark_rect().encode(
        color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="viridis"), title=METRIC_LABELS[metric])
    )
    texts = base_heat.mark_text(fontSize=12, fontWeight="bold").encode(
        text=alt.Text(f"{metric}:Q", format=".3f"),
        color=alt.condition(
            alt.datum[metric] > float(filt_best[metric].median()),
            alt.value("black"),
            alt.value("white"),
        ),
    )
    st.altair_chart((rects + texts).properties(height=340), **STRETCH)

    # --- 4. Bileşen Sayısı (k) Etkisi & Hız-Başarı (Pareto) ---
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Bileşen Sayısı (k) Etkisi")
        curve_model = st.selectbox("Eğri için sınıflandırıcı seçin", sel_models, index=sel_models.index("svm") if "svm" in sel_models else 0)
        multi_k = summary_df[
            (summary_df["model"] == curve_model)
            & (summary_df["reducer"].isin(["pca", "ica", "lle", "autoencoder"]))
            & (summary_df["reducer"].isin(sel_reducers))
        ]
        if multi_k["n_components"].nunique() > 1:
            line = (
                alt.Chart(multi_k)
                .mark_line(point=True)
                .encode(
                    x=alt.X("n_components:Q", title="Bileşen Sayısı (k)"),
                    y=alt.Y(f"{metric}:Q", title=METRIC_LABELS[metric], scale=alt.Scale(zero=False)),
                    color=alt.Color("reducer:N", title="İndirgeyici"),
                    tooltip=["reducer:N", "n_components:Q", alt.Tooltip(f"{metric}:Q", format=".4f"), alt.Tooltip("fit_time_s_mean:Q", title="Süre (s)", format=".2f")],
                )
            )
            layers = [line]
            for ref_name, ref_color in [("none", "#888888"), ("lda", "#e45756"), ("lda_shrinkage", "#2ca02c")]:
                ref_row = summary_df[(summary_df["model"] == curve_model) & (summary_df["reducer"] == ref_name)]
                if not ref_row.empty:
                    ref_val = float(ref_row[metric].iloc[0])
                    rule = alt.Chart(pd.DataFrame({"y": [ref_val], "label": [f"{ref_name.upper()} ({ref_val:.3f})"]})).mark_rule(
                        strokeDash=[5, 5], color=ref_color
                    ).encode(y="y:Q", tooltip="label:N")
                    layers.append(rule)
            st.altair_chart(alt.layer(*layers).properties(height=340), **STRETCH)
            st.caption("Kesikli çizgiler: Gri = indirgemesiz (`none`), Kırmızı = denetimli `LDA` (k=5), Yeşil = büzülmeli LDA (`lda_shrinkage`, k=5).")
        else:
            st.info("Bileşen eğrisi için birden fazla `k` değeri gereklidir (tam koşuda görünür).")

    with col_right:
        st.subheader("Hız – Başarı Dengesi (Pareto)")
        time_col = st.radio("Süre ekseni", ["fit_time_s_mean", "predict_time_s_mean"], horizontal=True, format_func=lambda c: "Eğitim Süresi (s)" if "fit" in c else "Tahmin Süresi (s)")
        pareto_df = filt_best[filt_best[time_col] > 0].copy()
        scatter = (
            alt.Chart(pareto_df)
            .mark_circle(size=110)
            .encode(
                x=alt.X(f"{time_col}:Q", scale=alt.Scale(type="log"), title="Süre (saniye, log ölçek)"),
                y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=METRIC_LABELS[metric]),
                color=alt.Color("reducer:N", title="İndirgeyici"),
                tooltip=[
                    "reducer:N",
                    "model:N",
                    "n_components:Q",
                    alt.Tooltip(f"{metric}:Q", format=".4f"),
                    alt.Tooltip("fit_time_s_mean:Q", title="Eğitim (s)", format=".3f"),
                    alt.Tooltip("predict_time_s_mean:Q", title="Tahmin (s)", format=".4f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(scatter, **STRETCH)
        st.caption("Sol üst köşeye en yakın noktalar hem en hızlı hem en başarılı modellerdir.")

    # --- 5. Eşit Boyutta (k=5) Kıyaslama & Denek-Bazlı Wilcoxon ---
    col_k5, col_stat = st.columns(2)

    with col_k5:
        st.subheader("Eşit Boyutta Adil Karşılaştırma (k = 5)")
        k5_df = filt_all[filt_all["n_components"] == 5]
        if k5_df["reducer"].nunique() > 1:
            bar_k5 = (
                alt.Chart(k5_df)
                .mark_bar()
                .encode(
                    x=alt.X("model:N", title="Sınıflandırıcı"),
                    xOffset="reducer:N",
                    y=alt.Y(f"{metric}:Q", title=METRIC_LABELS[metric]),
                    color=alt.Color("reducer:N", title="İndirgeyici"),
                    tooltip=["reducer:N", "model:N", alt.Tooltip(f"{metric}:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(bar_k5, **STRETCH)
        else:
            st.info("`k = 5` kıyaslaması için tam koşu (`results/`) sonuçları gereklidir.")

    with col_stat:
        st.subheader("Denek-Bazlı Wilcoxon Testi (vs. `none`)")
        w_df = _find_wilcoxon_df(res_dir)
        if w_df is not None and not w_df.empty:
            if "model" in w_df.columns and w_df["model"].nunique() > 1:
                w_models = sorted(w_df["model"].unique().tolist(), key=lambda x: (x != "ALL", x))
                sel_wm = st.selectbox("Test kapsamı", w_models, index=0)
                w_plot = w_df[w_df["model"] == sel_wm].copy()
            else:
                w_plot = w_df.copy()

            if {"ci_low", "ci_high", "mean_diff"}.issubset(w_plot.columns):
                order = w_plot.sort_values("mean_diff", ascending=False)["reducer"].tolist()
                zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="#999999").encode(x="x:Q")
                err = alt.Chart(w_plot).mark_errorbar(ticks=True,color="#cbd5e1").encode(
                    y=alt.Y("reducer:N", sort=order, title="İndirgeyici"),
                    x=alt.X("ci_low:Q", title="Ortalama Fark (%95 Güven Aralığı)"),
                    x2="ci_high:Q",
                )
                pts = alt.Chart(w_plot).mark_point(filled=True, size=80).encode(
                    y=alt.Y("reducer:N", sort=order),
                    x="mean_diff:Q",
                    color=alt.condition(alt.datum.mean_diff > 0, alt.value("#2ca02c"), alt.value("#d62728")),
                    tooltip=[
                        "reducer:N",
                        alt.Tooltip("mean_diff:Q", format="+.4f"),
                        alt.Tooltip("ci_low:Q", format="+.4f"),
                        alt.Tooltip("ci_high:Q", format="+.4f"),
                        "p_holm:Q",
                    ],
                )
                st.altair_chart((zero_line + err + pts).properties(height=300), **STRETCH)
            else:
                st.dataframe(w_plot, **STRETCH, hide_index=True)
        else:
            st.info("Wilcoxon sonuç dosyası bulunamadı.")

    # --- 6. 2B Görselleştirme ve Veri Raporu ---
    emb_png = res_dir / "embeddings_2d.png"
    report_json = res_dir / "data_report.json"
    if emb_png.exists() or report_json.exists():
        with st.expander("6 Yöntemin 2B Gömmeleri ve Veri Kalite Raporu", expanded=False):
            if emb_png.exists():
                st.image(str(emb_png), caption="PCA ve t-SNE 2B Uzay Projeksiyonu", **STRETCH)
            if report_json.exists():
                st.json(_load_json(str(report_json)))

    # --- 7. Filtrelenmiş Özet Tablo + İndirme ---
    st.subheader("Tüm Konfigürasyonlar")
    show_cols = [c for c in ["reducer", "model", "n_components", "cv_score_mean", "f1_macro_mean", "f1_macro_std", "accuracy_mean", "subject_acc_min_mean", "fit_time_s_mean", "predict_time_s_mean"] if c in filt_all.columns]
    st.dataframe(
        filt_all[show_cols].sort_values(metric, ascending=False),
        **STRETCH,
        hide_index=True,
    )
    st.download_button(
        "Filtrelenmiş Tabloyu CSV İndir",
        data=filt_all.to_csv(index=False).encode("utf-8"),
        file_name=f"har_summary_{selected_dir}.csv",
        mime="text/csv",
    )