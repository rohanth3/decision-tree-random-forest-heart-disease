# 🌲 Heart Disease Classification Pipeline

A robust, production-grade end-to-end Machine Learning pipeline utilizing **Decision Trees** and **Random Forests** to classify heart disease based on clinical parameters. Built to demonstrate best practices in model architecture, overfitting control, and reproducible execution.

---

## 🎯 Project Overview

This repository contains a dynamic classification pipeline that pre-processes tabular dataset records related to heart conditions to build two diverse tree-based models. 
It explores fundamentally critical ML concepts:
- **Decision Tree Logic:** Uses splits based on entropy/impurity thresholds.
- **Overfitting:** Highlights the failure of unconstrained Decision Trees to generalize well.
- **Bagging (Random Forest):** Combines bootstrap-aggregated predictions from multiple random trees to drastically improve robustness.
- **Feature Importance:** Emphasizes interpretability by exposing the most significant feature weights.

---

## 📋 Dataset Description

The pipeline utilizes a single CSV file: `heart.csv`.
- **Target Variable (`target`):** The final column indicates the presence (1) or absence (0) of heart disease.
- **Pre-processing Requirements:**
  - Automated detection of categorical features vs. numerical features.
  - Null value handling utilizing explicit `SimpleImputers`.
  - Encoding via `OneHotEncoder` where applicable. (Tree algorithms explicitly don't require external feature scaling).
- Target variable auto-inferred (preferring `target` or falling back to the last right-aligned column).

---

## ⚙️ Installation & Setup

Locally clone or extract the files and assure Python 3.8+ is installed.

1. **Install Virtual Environment (Optional but recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Install Dependencies:**
   Install required packages via single command.
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Execution Command

Run the entire pipeline via a single script execution. Ensure `heart.csv` resides in the same directory.

```bash
python main.py
```

*The script executes dataset loading, distribution evaluation, target modeling, performance comparisons, and cross-validation sequentially.*

---

## 📊 Model Architecture & Comparison

**1. Default Decision Tree:**
- Tended toward deep recursive splits to satisfy the exact training distribution. 
- Usually generates accuracy near ~1.00 on Train data but fails explicitly on the Test data gap (Overfitting logic demonstrated).

**2. Tuned Decision Tree:**
- Hyperparameter constrained (`max_depth=5`, `min_samples_split=5`). 
- Limits recursive nodes, enforcing simpler, more observable rules with better validation generalization.

**3. Random Forest (Ensemble):**
- Operates on 100 base DT estimators evaluating feature subsets. 
- Generalizes significantly better while handling inherent internal variance implicitly.

---

## 💡 Key Insights

- Random Forests substantially enhance generalization capability over isolated Decision Trees.
- Feature parameters prominently shaping accuracy metrics are reliably extracted, rendering opaque models highly interpretable. 
- Handling class imbalance (though minor in the current dataset context) was thoroughly incorporated to guide future robust pipeline iterations.

---

## 🖼️ Outputs Standard

Generated assets are placed inside the `outputs/` directory dynamically executed:

1. **`outputs/tree.png`**
   - The tree decision split nodes are visualized. Uses `Graphviz` natively optionally degrading seamlessly to Scikit-Learn's natively integrated visualizer if missing.
2. **`outputs/feature_importance.png`**
   - An explicitly sorted barplot signifying the top determinant features the Random Forest weights upon predicting.

> Designed adhering to strict PEP8 formatting and modular engineering patterns.

