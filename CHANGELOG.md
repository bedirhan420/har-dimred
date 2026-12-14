# CHANGELOG

## v2.4: bulut dağıtımı ve repo düzeni
- `app/app.py`: `mlflow.db` yoksa, `mlflow` kurulu değilse ya da `HAR_NO_MLFLOW=1` ise model uyarısız olarak `models/*.joblib` dosyasından yüklenir.
- `requirements.txt` yalnızca uygulama bağımlılıklarını, eğitim ortamıyla aynı sabit sürümlerle içerir; geliştirme listesi `requirements-dev.txt`.
- `.gitignore` eklendi; eski sonuçlar `arsiv/`, koşu logları `logs/` altına taşındı (ikisi de git dışı).
- README: klasör yapısı ve Streamlit Community Cloud dağıtım adımları.

## v2.3 (05.12.2026): büzülmeli LDA ve dayanıklı şampiyon seçimi
- Yeni indirgeyici `lda_shrinkage`: Ledoit-Wolf büzülmeli LDA (5 bileşen). Standart LDA, neredeyse tekil kovaryans
  nedeniyle çok büyük ayırtaç ağırlıkları üretir ve küçük öznitelik gürültüsünde çöker (σ=0,02'de %96 → %58);
  büzülmeli LDA aynı gürültüde %96'da kalır. `config.yaml` → `reducers` listesine eklendi (30 yeni deney).
- Şampiyon seçimi iki ölçütlü (`src/har/selection.py`, `config.yaml` → `selection`): ÇD skoru en iyinin 1 puan
  yakınındaki adaylar arasından, doğrulama katına σ=0,05 gürültü eklenerek ölçülen ÇD skoru en yüksek olan seçilir.
  Yalnızca eğitim verisi kullanılır. Aday tablosu: `selection_candidates.csv`.
- `scripts/08_noise_robustness.py`: her indirgeyici (SVM ile) ve şampiyon için gürültü stres testi →
  `noise_robustness.csv/png`. `run_all.sh` sonuna eklendi.
- Uygulama: "Deney Sonuçları" sekmesi iki ölçütlü seçilen şampiyonu gösterir; bileşen eğrisinde büzülmeli LDA çizgisi.

## v2.2 (05.12.2026): sunum demosu
- Uygulamaya **Sunum Demosu** sekmesi (`app/demo_tab.py`):
  - *Canlı senaryo*: modelin hiç görmediği test deneklerinden birinin kaydı gerçek zaman sırasıyla gösterilir
    (gerçek/tahmin zaman çizelgesi, ham ivme sinyali, etkinlik süreleri, adım adım "canlı oynatma").
  - *Sentetik senaryo üretici*: kullanıcının kurduğu etkinlik akışı için, aynı etkinliğe ait iki gerçek test penceresinin
    rastgele karışımıyla (+ isteğe bağlı gürültü) yapay veri üretir; indirilebilir CSV.
  - *Gürültü dayanıklılığı*: test kümesine artan Gauss gürültüsü eklenerek doğruluk eğrisi.
- Canlı Tahmin sekmesinde tahmin dağılımı grafiği; etkinlik adları Türkçe.
- `app/st_compat.py`: yeni Streamlit sürümlerinde kaldırılan `use_container_width` yerine sürüme göre `width="stretch"`.

## v2.1 (28.11.2026)
- `scripts/07_champion_report.py`: kayıtlı şampiyon modelin test karışıklık matrisi (PNG), sınıf bazlı rapor ve en sık karışıklıklar (CSV). Yeniden eğitim yapmaz; `run_all.sh` sonuna eklendi.

## v2 (27.11.2026): kod incelemesi sonrası düzeltmeler

Eski `results/` sonuçları bu sürümle **karşılaştırılamaz** (CV katları, t-SNE eşlemesi ve ızgaralar değişti).
Yeni tam koşu `results_v2/`, hızlı koşu `results_fast_v2/` altına yazılır.

### Sonuçları etkileyen düzeltmeler
1. **Seed'ler artık gerçekten farklı CV katları üretiyor** (`src/har/evaluate.py`).
   `StratifiedGroupKFold(shuffle=True, random_state=seed)` UCI-HAR'da grupları sınıf dağılımına göre deterministik
   sıraladığı için 5 seed'in hepsinde aynı denek katlarını veriyordu: deterministik kombinasyonlarda "5 tekrar"
   aslında aynı deneydi (std = 0). Yerine `GroupKFold(shuffle=True, random_state=seed)` (sklearn ≥ 1.6) kullanılıyor.
   Her denek 6 etkinliğin hepsini yaptığından katlar sınıf açısından dengeli kalıyor (her katta en küçük sınıf ≥ %12).
2. **Dağıtılabilir t-SNE'de eğitim/test tutarlılığı** (`src/har/reducers.py`, `TSNEReducer.fit_transform`).
   Sınıflandırıcı eğitimde gerçek t-SNE koordinatlarını, testte kNN ile yumuşatılmış koordinatları görüyordu.
   Artık eğitim noktaları da aynı kNN eşlemesiyle (noktanın kendisi hariç) gömülüyor. Ön denemede SVM test F1:
   0,803 → 0,829 (k=3, seed 0).
3. **Transdüktif t-SNE süresi** (`src/har/embeddings.py`, `experiment.py`). Gömme pipeline dışında yapıldığı için
   `fit_time_s`'e girmiyordu; yöntem orijinal veriden ~200 kat hızlı görünüyordu. Gömme süresi ölçülüp
   (`embed_time_s`, önbellekle birlikte saklanır) `fit_time_s`'e ekleniyor.
4. **Izgaralar genişletildi** (`src/har/models.py`, `config.yaml`). İlk koşuda seçimler ızgara ucundaydı:
   KNN k=11 (%88), SVM C=10 (%73), PCA/ICA/LLE/AE k=100 (PCA'da 100 bileşen = varyansın %94,9'u).
   Yeni değerler: KNN k ∈ {3, 5, 11, 21, 41}; SVM C ∈ {1, 10, 100}; LR C ∈ {0.01 … 100}; NB var_smoothing 1e-9 … 1e-1;
   DT max_depth ∈ {5, 10, 20, None}; ANN alpha ∈ {1e-4, 1e-2, 1e-1}; n_components ∈ {5, 10, 20, 50, 100, 150, 200}.
5. **Autoencoder darboğazı** gizli katmandan geniş olamaz: h = max(128, 2k).

### Hata düzeltmeleri
- `05_register_best.py` her config'de aynı `models/best_pipeline.joblib` dosyasına yazıyordu: hızlı deneme tam koşunun
  modelinin üzerine yazıyordu. Artık `models/<registered_model_name>.joblib`; uygulama `HAR_CONFIG`'e göre doğru dosyayı yükler.
- Çöken/yinelenen eski betikler silindi: `scripts/run_experiments.py` (olmayan `friedman_over_reducers`),
  `scripts/train_best.py` (`tracker` argümanı eksik), `scripts/leakage_check.py` (`02_leakage_check.py`'nin kopyası).
- `02_leakage_check.py` artık `--config` alıyor ve deneylerle aynı denek-ayrık bölücüyü kullanıyor; `run_all.sh` config'i iletiyor.
- `evaluate.py`: en iyi model iki kez eğitiliyordu; artık bir kez (önbelleksiz) eğitilip hem süre hem tahmin için kullanılıyor.
- Uygulama göreli yolları proje kökünden çözüyor (`os.chdir(ROOT)`), başka klasörden başlatılınca da çalışır.

### Analiz ve belgeler
- `04_analyze.py` → `grid_edge_check.csv`: seçimlerin yarısından fazlası ızgara ucundaysa uyarı.
- `subject_level_tests.csv`'ye `analysis` sütunu (birincil / keşifsel). Model bazlı satırlar 9 denekle Holm sonrası anlamlı çıkamaz.
- Isı haritasında `none` ilk sütunda; bileşen eğrisinde orijinal (561) taban çizgisi.
- `requirements.txt`: alt sınırlar (sklearn ≥ 1.6 şart) ve `pip freeze > requirements.lock.txt` notu.
- README güncellendi; testler 17 → 23.
