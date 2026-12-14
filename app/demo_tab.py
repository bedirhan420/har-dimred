"""Streamlit 'Sunum Demosu' sekmesi.

1) Canlı senaryo   : Modelin HİÇ GÖRMEDİĞİ bir test deneğinin kaydı, gerçek zaman sırasıyla oynatılır.
                     UCI-HAR test satırları her denek için kayıt sırasındadır; ardışık pencereler 1,28 sn
                     kaydırmalıdır (2,56 sn pencere, %50 örtüşme). Ham ivme sinyali 'Inertial Signals'tan çizilir.
2) Sentetik senaryo: Kullanıcının kurduğu etkinlik akışı için yapay öznitelik vektörleri üretilir.
                     Her yapay pencere, AYNI etkinliğe ait iki gerçek test penceresinin rastgele karışımıdır
                     (x = λ·a + (1-λ)·b, λ ~ U(0,1)) + isteğe bağlı Gauss gürültüsü; [-1, 1] aralığına kırpılır.
                     Ebeveyn pencereler test deneklerinden alındığı için model bunları eğitimde görmemiştir.
3) Gürültü testi   : Tüm test kümesine artan Gauss gürültüsü eklenerek modelin dayanıklılığı ölçülür.
Uyarı: Sentetik veriler gerçek sensör kaydı değildir; yalnızca gösterim ve dayanıklılık testi içindir.
"""
import time
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from st_compat import STRETCH

STEP_S = 1.28          # ardışık pencereler arası süre (sn)
FS = 50                # örnekleme frekansı (Hz)

TR = {"WALKING": "Yürüme", "WALKING_UPSTAIRS": "Merdiven çıkma", "WALKING_DOWNSTAIRS": "Merdiven inme",
      "SITTING": "Oturma", "STANDING": "Ayakta durma", "LAYING": "Yatma"}
ICON = {"WALKING": "🚶", "WALKING_UPSTAIRS": "⬆️", "WALKING_DOWNSTAIRS": "⬇️",
        "SITTING": "🪑", "STANDING": "🧍", "LAYING": "🛌"}
COLOR = {"Yürüme": "#1f77b4", "Merdiven çıkma": "#2ca02c", "Merdiven inme": "#17becf",
         "Oturma": "#ff7f0e", "Ayakta durma": "#d62728", "Yatma": "#9467bd"}
SCALE = alt.Scale(domain=list(COLOR), range=list(COLOR.values()))


# ----------------------------------------------------------------------------- veri
def _find(root: Path, *names) -> Path:
    for n in names:
        p = root / n
        if p.exists():
            return p
    raise FileNotFoundError(f"Bulunamadı: {names} ({root})")


@st.cache_data(show_spinner="Test verisi yükleniyor...")
def load_test(data_dir: str):
    d = Path(data_dir)
    X = np.loadtxt(_find(d, "test/X_test.txt", "X_test.txt"))
    y = np.loadtxt(_find(d, "test/y_test.txt", "y_test.txt"), dtype=int)
    s = np.loadtxt(_find(d, "test/subject_test.txt", "subject_test.txt"), dtype=int)
    acc = None
    try:                                    # ham toplam ivme (g); yoksa sinyal grafiği atlanır
        sig = d / "test" / "Inertial Signals"
        acc = np.stack([np.loadtxt(sig / f"total_acc_{a}_test.txt") for a in "xyz"], axis=-1)   # (n, 128, 3)
    except Exception:
        pass
    return X, y, s, acc


def _continuous_signal(acc_windows: np.ndarray) -> np.ndarray:
    """%50 örtüşmeli pencerelerden sürekli sinyal: her pencerenin ilk 64 örneği (+ sonuncunun tamamı)."""
    half = acc_windows.shape[1] // 2
    return np.concatenate([acc_windows[:-1, :half].reshape(-1, 3), acc_windows[-1]])


def _names(codes, labels):
    return [TR[labels[c - 1]] for c in codes]


# ----------------------------------------------------------------------------- grafikler
def _timeline(true_codes, pred_codes, labels, height=150):
    n = len(pred_codes)
    t0 = np.arange(n) * STEP_S
    rows = []
    for name, codes in (("Gerçek", true_codes), ("Tahmin", pred_codes)):
        if codes is None:
            continue
        for i, c in enumerate(codes):
            rows.append({"satır": name, "başlangıç": t0[i], "bitiş": t0[i] + STEP_S, "etkinlik": TR[labels[c - 1]],
                         "doğru": "✓" if true_codes is None or true_codes[i] == pred_codes[i] else "✗"})
    df = pd.DataFrame(rows)
    bars = alt.Chart(df).mark_rect().encode(
        x=alt.X("başlangıç:Q", title="Zaman (sn)"), x2="bitiş:Q",
        y=alt.Y("satır:N", title=None, sort=["Gerçek", "Tahmin"]),
        color=alt.Color("etkinlik:N", scale=SCALE, legend=alt.Legend(title="Etkinlik", orient="bottom")),
        tooltip=["satır", "etkinlik", alt.Tooltip("başlangıç:Q", format=".1f"), "doğru"])
    layers = [bars]
    if true_codes is not None:
        err = df[(df["satır"] == "Tahmin") & (df["doğru"] == "✗")]
        if len(err):
            layers.append(alt.Chart(err).mark_tick(color="black", thickness=2, size=18).encode(
                x="başlangıç:Q", y=alt.Y("satır:N", sort=["Gerçek", "Tahmin"])))
    return alt.layer(*layers).properties(height=height)


def _signal_chart(acc_windows, pred_codes, labels, height=220):
    sig = _continuous_signal(acc_windows)
    mag = np.linalg.norm(sig, axis=1)
    t = np.arange(len(mag)) / FS
    win = np.minimum((t / STEP_S).astype(int), len(pred_codes) - 1)
    df = pd.DataFrame({"zaman": t, "ivme": mag, "tahmin": _names(np.asarray(pred_codes)[win], labels)})
    df["parça"] = (df["tahmin"] != df["tahmin"].shift()).cumsum()   # renk değişince çizgi kopsun
    df = df.iloc[::2]                                           # çizim hızı için 25 Hz'e seyrelt
    return alt.Chart(df).mark_line(strokeWidth=1).encode(
        x=alt.X("zaman:Q", title="Zaman (sn)"),
        y=alt.Y("ivme:Q", title="|ivme| (g)", scale=alt.Scale(zero=False)),
        color=alt.Color("tahmin:N", scale=SCALE, legend=None),
        detail="parça:N").properties(height=height)


def _durations(true_codes, pred_codes, labels):
    out = pd.DataFrame({"Etkinlik": [TR[l] for l in labels]})
    for name, codes in (("Gerçek süre (sn)", true_codes), ("Tahmin süre (sn)", pred_codes)):
        if codes is not None:
            cnt = np.bincount(np.asarray(codes), minlength=len(labels) + 1)[1:]
            out[name] = np.round(cnt * STEP_S, 1)
    return out


# ----------------------------------------------------------------------------- sentetik veri
def make_synthetic(X, y, plan, sigma, seed):
    """plan: [(etiket_kodu, pencere_sayısı), ...] sırasıyla. Aynı sınıftan iki gerçek pencerenin karışımı + gürültü."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for code, n in plan:
        pool = np.where(y == code)[0]
        a, b = rng.choice(pool, n), rng.choice(pool, n)
        lam = rng.uniform(0, 1, (n, 1))
        x = lam * X[a] + (1 - lam) * X[b] + rng.normal(0, sigma, (n, X.shape[1]))
        Xs.append(np.clip(x, -1, 1)); ys.append(np.full(n, code))
    return np.vstack(Xs), np.concatenate(ys)


@st.cache_data(show_spinner="Gürültü testi hesaplanıyor...")
def noise_curve(_pipe, model_key, X, y, sigmas, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in sigmas:
        Xn = np.clip(X + rng.normal(0, s, X.shape), -1, 1) if s > 0 else X
        rows.append({"σ": s, "doğruluk": float((_pipe.predict(Xn) == y).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- arayüz
def render_demo_tab(pipe, labels, data_dir, model_key="model"):
    try:
        X, y, s, acc = load_test(data_dir)
    except Exception as e:
        st.error(f"Test verisi okunamadı ({e}). Demo için data/raw/test/ klasörü gerekir."); return

    st.header("🎬 Canlı senaryo: modelin hiç görmediği bir kişi")
    st.caption("UCI-HAR test kümesindeki 9 denek eğitimde hiç kullanılmadı. Seçilen deneğin kaydı gerçek zaman "
               "sırasıyla oynatılır; her pencere 2,56 sn'dir ve pencereler 1,28 sn kaydırmalıdır.")
    subjects = list(dict.fromkeys(s.tolist()))
    c1, c2 = st.columns([1, 3])
    subj = c1.selectbox("Test deneği", subjects, index=subjects.index(9) if 9 in subjects else 0)
    idx = np.where(s == subj)[0]
    Xs, ys = X[idx], y[idx]
    pred = pipe.predict(Xs)
    acc_s = (pred == ys).mean()

    m = st.columns(4)
    m[0].metric("Pencere", len(idx))
    m[1].metric("Kayıt süresi", f"{len(idx) * STEP_S / 60:.1f} dk")
    m[2].metric("Doğruluk", f"%{100 * acc_s:.1f}")
    m[3].metric("Hatalı pencere", int((pred != ys).sum()))

    st.altair_chart(_timeline(ys, pred, labels), **STRETCH)
    st.caption("Üst şerit gerçek etkinlik, alt şerit modelin tahmini; siyah çizgiler hatalı pencereleri gösterir.")
    if acc is not None:
        st.altair_chart(_signal_chart(acc[idx], pred, labels), **STRETCH)
        st.caption("Telefonun ham ivme büyüklüğü (|a|), tahmin edilen etkinliğin rengiyle. "
                   "Yürüme türlerinde sinyal salınır, durağan etkinliklerde düzdür.")
    with st.expander("Etkinlik süreleri (gerçek ve tahmin)"):
        st.dataframe(_durations(ys, pred, labels), hide_index=True, **STRETCH)

    st.subheader("▶ Canlı oynatma")
    p1, p2, p3 = st.columns(3)
    start = p1.number_input("Başlangıç penceresi", 0, len(idx) - 1, 0, step=10)
    length = p2.slider("Oynatılacak pencere", 10, min(150, len(idx)), min(60, len(idx)))
    speed = p3.slider("Hız (pencere/sn)", 1, 20, 8)
    if st.button("▶ Oynat", type="primary"):
        end = min(start + length, len(idx))
        now, bar, chart = st.empty(), st.progress(0.0), st.empty()
        hits = 0
        for k, i in enumerate(range(start, end)):
            p, t = pred[i], ys[i]
            hits += int(p == t)
            lp, lt = labels[p - 1], labels[t - 1]
            mark = "✅" if p == t else "❌"
            now.markdown(
                f"<div style='font-size:2.2rem;font-weight:600'>{ICON[lp]} {TR[lp]} {mark}</div>"
                f"<div style='font-size:1.05rem'>Gerçek: {ICON[lt]} {TR[lt]} &nbsp;|&nbsp; "
                f"t = {i * STEP_S:.1f} sn &nbsp;|&nbsp; anlık doğruluk: %{100 * hits / (k + 1):.1f}</div>",
                unsafe_allow_html=True)
            bar.progress((k + 1) / (end - start))
            if k % 3 == 0 or i == end - 1:                     # grafiği her 3 pencerede bir güncelle
                chart.altair_chart(_timeline(ys[start:i + 1], pred[start:i + 1], labels, height=110),
                                   **STRETCH)
            time.sleep(1.0 / speed)

    st.download_button("⬇ Bu deneğin verisini indir (Canlı Tahmin sekmesine yüklemek için)",
                       pd.DataFrame(Xs).to_csv(header=False, index=False).encode(),
                       file_name=f"denek_{subj}_561oznitelik.csv", mime="text/csv")

    # ------------------------------------------------------------------ sentetik
    st.divider()
    st.header("🧪 Sentetik senaryo üretici")
    st.caption("Kendi etkinlik akışınızı kurun. Her yapay pencere, aynı etkinliğe ait iki gerçek test penceresinin "
               "rastgele karışımıdır (x = λ·a + (1−λ)·b) ve isteğe bağlı gürültü içerir. "
               "**Bu veriler gerçek sensör kaydı değildir; yalnızca gösterim ve dayanıklılık testi içindir.**")
    default = pd.DataFrame({"Etkinlik": ["Ayakta durma", "Yürüme", "Merdiven çıkma", "Yürüme", "Oturma", "Yatma"],
                            "Süre (sn)": [15, 30, 15, 20, 30, 20]})
    plan_df = st.data_editor(default, num_rows="dynamic", hide_index=True, **STRETCH,
                             column_config={"Etkinlik": st.column_config.SelectboxColumn(options=list(COLOR), required=True),
                                            "Süre (sn)": st.column_config.NumberColumn(min_value=3, max_value=300, step=1)})
    g1, g2 = st.columns(2)
    sigma = g1.slider("Gürültü (σ, öznitelik birimi)", 0.0, 0.5, 0.0, 0.02,
                      help="Öznitelikler [-1, 1] aralığındadır; σ = 0,1 her özniteliğe ortalama ±0,1 sapma ekler.")
    seed = g2.number_input("Rastgelelik tohumu", 0, 9999, 42)
    inv = {v: labels.index(k) + 1 for k, v in TR.items()}
    plan = [(inv[r["Etkinlik"]], max(1, int(round(float(r["Süre (sn)"]) / STEP_S))))
            for _, r in plan_df.dropna().iterrows() if r["Etkinlik"] in inv]
    if plan and st.button("🧪 Üret ve tahmin et"):
        Xg, yg = make_synthetic(X, y, plan, sigma, int(seed))
        pg = pipe.predict(Xg)
        a = st.columns(3)
        a[0].metric("Yapay pencere", len(yg))
        a[1].metric("Süre", f"{len(yg) * STEP_S:.0f} sn")
        a[2].metric("Doğruluk", f"%{100 * (pg == yg).mean():.1f}")
        st.altair_chart(_timeline(yg, pg, labels), **STRETCH)
        st.dataframe(_durations(yg, pg, labels), hide_index=True, **STRETCH)
        st.download_button("⬇ Sentetik veriyi indir (561 sütun, başlıksız)",
                           pd.DataFrame(Xg).to_csv(header=False, index=False).encode(),
                           file_name="sentetik_senaryo.csv", mime="text/csv")

    # ------------------------------------------------------------------ gürültü
    st.divider()
    st.header("🛡️ Gürültü dayanıklılığı")
    st.caption("Tüm test kümesine (2.947 pencere) artan Gauss gürültüsü eklendiğinde doğruluk nasıl değişiyor?")
    if st.button("Testi çalıştır"):
        sig = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
        nc = noise_curve(pipe, model_key, X, y, sig)
        st.altair_chart(alt.Chart(nc).mark_line(point=True).encode(
            x=alt.X("σ:Q", title="Gürültü (σ)"),
            y=alt.Y("doğruluk:Q", title="Test doğruluğu", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("σ:Q"), alt.Tooltip("doğruluk:Q", format=".1%")]).properties(height=260),
            **STRETCH)
        st.dataframe(nc.assign(doğruluk=(100 * nc["doğruluk"]).round(1)).rename(columns={"doğruluk": "doğruluk (%)"}),
                     hide_index=True)
