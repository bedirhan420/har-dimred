# HAR – Boyut İndirgeme Karşılaştırma Projesi (MLflow'lu)

Ödev gereksinimleri → kod eşleşmesi

| Ödev maddesi | Karşılığı |
|---|---|
| Veri temizleme/doğrulama | `scripts/01_prepare_data.py`, `src/har/clean.py` (+ pipeline içinde `VarianceThreshold`) |
| PCA, ICA, LDA, Autoencoder, LLE, t-SNE | `src/har/reducers.py`, t-SNE: `src/har/embeddings.py` (transdüktif) |
| Orijinal (indirgemesiz) veri | reducer `none` |
| KNN, NB, DT, LR, ANN, SVM | `src/har/models.py` |
| Hepsini birbiriyle karşılaştırma | `scripts/03`, `04` → `results_v2/*.csv, *.png`, Friedman ve Wilcoxon testleri |
| En iyi modeli uygulamaya dönüştürme | `scripts/05` (MLflow Registry, alias `champion`) + `app/app.py` (Streamlit) |
| MLOps / izleme | MLflow: her deney bir run, model kaydı, alias |

## Kurulum
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # deneyler + testler (uygulama için yalnızca requirements.txt yeterli)
# Orijinal UCI düzeni (düz düzen de çalışır):
#   data/raw/train/{X_train,y_train,subject_train}.txt
#   data/raw/test/{X_test,y_test,subject_test}.txt
```

## Çalıştırma sırası
```bash
# Terminal 1 (izleme arayüzü, deneyler sürerken açık kalabilir)
mlflow ui --backend-store-uri sqlite:///mlflow.db        # http://127.0.0.1:5000

# Terminal 2
python scripts/01_prepare_data.py --config config_fast.yaml    # veri raporu
python scripts/03_run_experiments.py --config config_fast.yaml # HIZLI deneme (dakikalar)
python scripts/04_analyze.py --config config_fast.yaml
python scripts/05_register_best.py --config config_fast.yaml
HAR_CONFIG=config_fast.yaml streamlit run app/app.py          # hızlı deneme modeli; varsayılan (HAR_CONFIG verilmezse) config.yaml = tam koşu
```
Tam koşu bittiyse, deneyleri yeniden çalıştırmadan yalnızca şampiyon raporu için: `python scripts/07_champion_report.py` → `results_v2/champion_confusion_matrix.png`, `champion_class_report.csv`, `champion_top_confusions.csv`.

Hızlı deneme sorunsuzsa tam koşu: `bash run_all.sh` (config.yaml; saatler sürebilir, kesilirse aynı komutla devam eder).

> **v2 notu:** CV bölücüsü, t-SNE eşlemesi ve hiperparametre ızgaraları değiştiği için eski `results/` sonuçları yeni kodla karşılaştırılamaz. Yeni koşu `results_v2/` (hızlı: `results_fast_v2/`) klasörüne yazılır; eski klasörler arşiv olarak kalabilir. Ayrıntı: `CHANGELOG.md`.

## Notlar
- Seçim kuralı: her (indirgeyici, model) için n_components ve şampiyon model **CV skoruna göre** seçilir; test metrikleri yalnızca raporlanır.
- İstatistik: `results_v2/subject_level_tests.csv` — birim 9 test deneği (seed değil); eşleştirilmiş Wilcoxon + bootstrap %95 GA + Holm. `ALL` satırları birincil analizdir (`analysis=birincil`), model bazlı satırlar keşifseldir: n=9 ile en küçük p ≈ 0,0039 olduğundan 42 karşılaştırmada Holm sonrası hiçbiri anlamlı çıkamaz.
- Seed'ler: her seed farklı denek-ayrık CV katları üretir (`GroupKFold(shuffle=True)`, sklearn ≥ 1.6) ve stokastik bileşenlerin (ICA, AE, t-SNE, ANN, DT) başlangıcını değiştirir. Eski sürümdeki `StratifiedGroupKFold(shuffle=True)` bu veride seed'den bağımsız olarak hep aynı katları üretiyordu.
- Izgara kontrolü: `04_analyze.py` `grid_edge_check.csv` yazar; seçimlerin yarısından fazlası ızgara ucundaysa uyarı verir.
- Autoencoder: `config.yaml > reducer_options > autoencoder` (max_iter, n_iter_no_change). `results.csv` içindeki `ae_converged` sütununun hep 1 olduğunu kontrol edin; 0 varsa max_iter'ı artırın.
- Her config kendi modelini yazar: joblib yedeği `models/<registered_model_name>.joblib` (tam: `har-best-model.joblib`, hızlı: `har-best-model-fast.joblib`). Uygulama `HAR_CONFIG`'e göre doğru modeli yükler.
- Süre karşılaştırması için yalnızca `fit_time_s` ve `predict_time_s` kullanın. `search_time_s` önbellek etkisi içerir. `tsne_transductive` için `fit_time_s` pipeline dışındaki gömme süresini (`embed_time_s`, eğitim+test birlikte) de içerir.
- t-SNE iki biçimde var: `tsne` (yalnızca eğitime uygulanır, yeni örnekler kNN eşlemesiyle gömülür; pipeline içinde, dağıtılabilir) ve `tsne_transductive` (eğitim+test birlikte gömülür, dağıtılamaz; yalnızca karşılaştırma için). `tsne`'de sınıflandırıcı, eğitim noktalarının da aynı kNN eşlemesiyle (noktanın kendisi hariç) gömülmüş koordinatlarıyla eğitilir; böylece eğitim ve test aynı dağılımdan gelir. Makalede kNN eşlemesinin bir yaklaşıklık olduğunu belirtin.
- Autoencoder mimarisi X → h → k → h → X, h = max(128, 2k): büyük k'lerde darboğaz gizli katmandan geniş olmasın diye h büyür.
- REST servisi isteyenler için: `mlflow models serve -m "models:/har-best-model@champion" -p 5001 --env-manager local`
- Denek-ayrık CV: `subject_train.txt` verildiğinde otomatik.

## Klasör yapısı
```
app/            Streamlit uygulaması (app.py: giriş noktası)
src/har/        kütüphane kodu (indirgeyiciler, modeller, değerlendirme, analiz)
scripts/        01–08 numaralı adım betikleri
tests/          pytest testleri
data/raw/       UCI-HAR (repoda yalnızca test/ ve açıklama dosyaları; train/ yereldedir)
models/         har-best-model.joblib (kayıtlı şampiyon)
results_v2/     tam koşu sonuçları (CSV, PNG); .pipeline_cache/ ve cache/ repoya girmez
arsiv/, logs/   yerel: eski sonuçlar ve koşu logları (git'e girmez)
```
Veri kaynağı: Anguita vd. (2013), UCI Machine Learning Repository, "Human Activity Recognition Using Smartphones", CC BY 4.0.

## Streamlit Community Cloud'a dağıtım
Uygulama bulutta hiçbir şey eğitmez; yalnızca repodaki hazır dosyaları okur (`models/har-best-model.joblib`,
`results_v2/*.csv|png|json`, `data/raw/test/`). `mlflow.db` bulunmadığında model uyarısız olarak joblib dosyasından yüklenir.

1. share.streamlit.io → *Create app* → bu repo, dal `main`, **Main file path: `app/app.py`**
2. *Advanced settings* → **Python 3.11** (modelin eğitildiği sürüm)
3. `requirements.txt` sürümleri eğitim ortamıyla birebir aynıdır; modeli yeniden eğitirseniz bu dosyayı da güncelleyin.
