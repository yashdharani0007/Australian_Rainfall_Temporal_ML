# Temporal Benchmarking of Seven Machine-Learning Classifiers for Next-Day Rainfall Forecasting in Australia

**Authors:** Yash Dharani, Hari Barot, Harsh Dakare, Suhana Desai, Khwaish Patel  
**Affiliation:** Department of Computer Science (AI & ML), Unitedworld Institute of Technology, Karnavati University, Gandhinagar, Gujarat, India  
**Repository:** `https://github.com/yashdharani/Australian-Rainfall-Temporal-ML`

---

## Overview

This repository provides a fully reproducible, leakage-controlled machine-learning benchmarking pipeline for next-day rainfall classification (`RainTomorrow`) using 142,193 cleaned daily meteorological records across 49 Australian weather stations (`weatherAUS.csv`). Every preprocessing step is confined strictly inside training folds, hyperparameters are tuned via five expanding date-grouped chronological validation folds, and final evaluation is performed once on a later-period temporal holdout (32,891 observations; 21.92% rainy).

## Project Structure

```text
Australian_Rainfall_Temporal_ML/
├── raw_data/weatherAUS.csv                     # Immutable raw dataset (SHA-256 verified)
├── cleaned_data/weatherAUS_clean.csv           # Sanitized chronological dataset
├── cleaned_data/cleaning_log.json              # Integrity & cleaning audit log
├── src/clean_data.py                           # Dataset sanitization & SHA-256 verification
├── src/eda.py                                  # Exploratory data analysis & themed visuals
├── src/train.py                                # 7-family temporal CV tuning & holdout scoring
├── src/ablation.py                             # Single-component ablation on selected CatBoost
├── outputs/eda/                                # EDA charts, tables, and summary JSON
├── outputs/modeling/                           # CV trials, benchmark tables, ROC & CM plots
├── outputs/ablation/                           # Ablation results CSV & ΔAP chart
├── paper/Temporal_Benchmarking_of_Seven_ML_Classifiers_for_Next_Day_Rainfall_Forecasting.pdf
├── Rainfall_Forecasting_Presentation.pptx      # Rethemed 10-slide research presentation
└── docs/                                       # Pipeline diagram & dataset notes
```

## Quick Reproduction

```bash
python -m pip install -r requirements.txt
python src/clean_data.py --input raw_data/weatherAUS.csv --output-dir cleaned_data
python src/eda.py --input cleaned_data/weatherAUS_clean.csv --output-dir outputs/eda
python src/train.py --data cleaned_data/weatherAUS_clean.csv --output-dir outputs/modeling --test-fraction 0.20 --cv-rows 8000 --knn-fit-rows 20000
python src/ablation.py --data cleaned_data/weatherAUS_clean.csv --output-dir outputs/ablation
```

## Key Results

| Model Family | Mean CV AP | Holdout AP | Holdout ROC-AUC | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost (Selected)** | **0.6837** | **0.7068** | **0.8735** | 0.8041 | 0.5376 | 0.7622 | 0.6305 |
| Random Forest | 0.6700 | 0.7043 | 0.8723 | **0.8417** | 0.6440 | 0.6218 | **0.6327** |
| Histogram Gradient Boosting | 0.6769 | 0.6908 | 0.8645 | 0.7944 | 0.5213 | 0.7608 | 0.6187 |
| Logistic Regression | 0.6759 | 0.6842 | 0.8646 | 0.7900 | 0.5143 | 0.7622 | 0.6141 |
| Linear SVM | 0.6676 | 0.6842 | 0.8643 | 0.7904 | 0.5148 | 0.7627 | 0.6147 |
| Decision Tree | 0.5942 | 0.6379 | 0.8429 | 0.7635 | 0.4756 | **0.7679** | 0.5874 |
| K-Nearest Neighbors | 0.6395 | 0.6363 | 0.8404 | 0.8290 | **0.7586** | 0.3224 | 0.4525 |
