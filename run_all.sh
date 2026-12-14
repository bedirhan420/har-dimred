#!/usr/bin/env bash
# Tüm adımlar sırayla. Kullanım:  bash run_all.sh [config.yaml]
set -euo pipefail
CFG="${1:-config.yaml}"
python scripts/01_prepare_data.py   --config "$CFG"
python scripts/02_leakage_check.py  --config "$CFG"      # (isteğe bağlı)
python scripts/03_run_experiments.py --config "$CFG"      # uzun sürer; kesilirse aynı komutla devam eder
python scripts/04_analyze.py        --config "$CFG"
python scripts/05_register_best.py  --config "$CFG"
python scripts/06_visualize.py      --config "$CFG"      # (isteğe bağlı)
python scripts/07_champion_report.py --config "$CFG"      # şampiyon karışıklık matrisi + sınıf raporu (makale için)
python scripts/08_noise_robustness.py --config "$CFG"     # gürültü stres testi (makale için)
echo "Bitti. MLflow arayüzü: mlflow ui --backend-store-uri sqlite:///mlflow.db   |   Uygulama: streamlit run app/app.py"
