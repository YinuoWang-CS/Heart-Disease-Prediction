# Clinical Heart Disease Risk Screening System (CDC BRFSS · 445K Records)

An auxiliary clinical risk-screening pipeline and **Streamlit** web application trained on the **2022 CDC Behavioral Risk Factor Surveillance System (BRFSS)** dataset (**445,132 records**, 40 initial features).

---

## Headline Results

5-fold cross-validation + `GridSearchCV` hyperparameter tuning on held-out test data:

| Model | Accuracy | Recall | F1-Score | AUC-ROC | Clinical Trade-off |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Decision Tree | **91.24%** | — | — | — | High accuracy dominated by majority negative class |
| Artificial Neural Network (ANN) | — | **0.5300** | — | — | Highest raw sensitivity, higher false-alarm rate |
| **Support Vector Machine (SVM)** | — | 0.5087 | **0.4683** | **0.8456 (~0.85)** | **Best precision–recall balance & discrimination (deployed)** |

---

## System Architecture

```text
445,132 Raw CDC BRFSS Records (40 features)
   │
   ▼  1. Hybrid Two-Stage Feature Selection (40 → 16 clinically relevant features)
   │     ├─ Stage A: Pearson correlation filter (drop |r| < 0.05)
   │     └─ Stage B: Decision Tree feature importance (keep score > 0.01, e.g. HadAngina, HadStroke, AgeCategory)
   │
   ▼  2. Mixed-Type Class Imbalance Handling
   │     └─ SMOTENC oversampling on training folds only (preserves categorical + continuous feature distributions)
   │
   ▼  3. Model Selection & Calibration
   │     └─ 5-Fold CV + GridSearchCV across ANN, Decision Tree, and SVM → Select SVM (AUC-ROC 0.8456)
   │
   ▼  4. Real-Time Screening App
         └─ Streamlit Web UI (`app.py`) + serialized `scaler.pkl` & `heart_disease_model.pkl`
```

---

## Why Do This & Why Use This Method

- **Why Do This:** Manual preliminary screening across 40 patient questionnaire variables is slow, while naive accuracy-optimized classifiers predict "Low Risk" for nearly everyone on severely imbalanced public-health cohorts (~91% negative base rate) and miss true high-risk patients.
- **Why Hybrid Feature Selection (40 → 16):** Dropping low-signal variables reduces patient intake friction in the Streamlit app by 60% and speeds up SVM kernel training on large tabular cohorts without sacrificing discrimination.
- **Why `SMOTENC` + AUC-ROC / F1 instead of Raw Accuracy:** BRFSS mixes binary clinical history flags (`HadAngina`, `HadStroke`) with continuous vitals (BMI, physical/mental health days). Standard SMOTE corrupts categorical flags with fractional interpolations; `SMOTENC` respects nominal categories, and selecting by **AUC-ROC (0.85)** and **F1 (0.47)** avoids the majority-class accuracy trap.

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author

**Wang Yinuo (王艺诺)** — MSc Computer Science, Universiti Putra Malaysia  
- Portfolio: [yinuowang-cs.github.io](https://yinuowang-cs.github.io/) · GitHub: [YinuoWang-CS](https://github.com/YinuoWang-CS) · LinkedIn: [in/wangyenak](https://www.linkedin.com/in/wangyenak/)
