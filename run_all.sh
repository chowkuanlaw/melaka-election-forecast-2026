#!/usr/bin/env bash
# Rebuild every output from the raw data, in order. Takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")/simulation"
python prep_data.py            > prep_log.txt
python melaka_2026_model.py    > run_log.txt
python backtest_2021.py        > backtest_2021_log.txt
python backtest_checks.py      > backtest_checks_log.txt
cd ../ml
python build_training_data.py  > build_log.txt
python train_evaluate.py       > train_log.txt
python predict_2026.py         > predict_log.txt
python candidate_features.py   > candidate_log.txt
python predict_2026_candidates.py > predict_v4_log.txt
echo "Done. Forecasts: simulation/melaka_2026_seat_forecast.csv and ml/melaka_2026_ml_forecast_v4.csv"
