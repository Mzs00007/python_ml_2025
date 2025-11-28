# Project Directory Structure & Documentation

## 📁 Project Overview
**Project Name:** Forest Fire Classification - Machine Learning Assignment  
**Course:** CSCU9M5 - Introduction to Machine Learning (2025)  
**Student:** 3359098  
**Date:** 2025-11-28  

## 🗂️ Complete Directory Structure

```
py_code_ml/
├── 📄 final_poster.html          # Main assignment poster (A3 format)
├── 📄 requirements.txt           # Python dependencies
├── 📂 data/                      # Data directory
│   ├── 📂 assets/               # Assignment resources
│   │   ├── 📄 CSCU9M5 - Introduction to Machine Learning (2025 - 6) Assignment.pdf
│   │   └── 📄 ExampleAssignmentTemplate.pptx
│   ├── 📂 processed/            # Cleaned and processed data
│   │   └── 📄 forestfires_cleaned.csv
│   └── 📂 raw/                  # Original dataset
│       └── 📄 forestfires_classification.csv
├── 📂 data_accuracy_tests/      # Additional testing
│   └── 📄 README.md
├── 📂 outputs/                  # Generated outputs
│   ├── 📂 images/              # Visualization images
│   │   ├── 📄 01_distributions_before_cleaning.png
│   │   ├── 📄 02_cleaning_outliers_FFMC.png
│   │   ├── 📄 03_distributions_after_cleaning.png
│   │   ├── 📄 06_feature_importance_RF.png
│   │   ├── 📄 07_correlation_matrix.png
│   │   ├── 📄 08_outlier_boxplots.png
│   │   ├── 📄 09_combined_roc_curve.png
│   │   ├── 📄 combined_confusion_matrix.png
│   │   ├── 📄 feature_importance.png
│   │   ├── 📄 hist_after.png
│   │   ├── 📄 hist_before.png
│   │   ├── 📄 histogram_FFMC_after.png
│   │   ├── 📄 histogram_FFMC_error.png
│   │   ├── 📄 histogram_grid_all_features.png
│   │   └── 📄 model_comparison.png
│   ├── 📄 ForestFire_Presentation_Template.pptx
│   ├── 📄 poster_data.json      # JSON data for poster generation
│   └── 📄 template_structure.txt
├── 📂 python_scripts/           # Main analysis scripts
│   ├── 📄 README.md
│   ├── 📄 generate_tables.py    # Table generation script
│   └── 📄 main_analysis.py     # Primary analysis script
└── 📂 reports/                  # Documentation and reports
    ├── 📄 COVER_SHEET.md
    ├── 📄 POSTER_CONTENT.md
    ├── 📄 PROJECT_STRUCTURE.md  # This file
    ├── 📄 README.md
    └── 📄 report.txt
```

## 📊 File Details & Descriptions

### 📄 Core Files
- **`final_poster.html`** - Main assignment poster in A3 format with all analysis results
- **`requirements.txt`** - Python package dependencies for the project

### 📂 Data Directory
- **`data/raw/forestfires_classification.csv`** - Original dataset with 517 instances and 13 features
- **`data/processed/forestfires_cleaned.csv`** - Cleaned dataset after preprocessing and outlier removal
- **`data/assets/`** - Assignment brief and template files

### 📂 Outputs Directory
- **`outputs/images/`** - All generated visualizations (distributions, correlations, ROC curves, etc.)
- **`outputs/poster_data.json`** - Structured data used by generate_tables.py for poster content

### 📂 Python Scripts
- **`main_analysis.py`** - Primary analysis script performing:
  - Data loading and cleaning
  - Feature engineering
  - Multi-model hyperparameter tuning (Random Forest, SVM, Neural Network)
  - Model evaluation and visualization generation
  - JSON data export for poster

- **`generate_tables.py`** - Table generation script that:
  - Reads poster_data.json
  - Generates formatted tables for the assignment poster
  - Uses tabulate library for professional table formatting

### 📂 Reports Directory
- **`COVER_SHEET.md`** - Assignment cover sheet information
- **`POSTER_CONTENT.md`** - Content planning for the poster
- **`PROJECT_STRUCTURE.md`** - This comprehensive structure documentation
- **`report.txt`** - Additional report documentation

## 🛠️ Technical Specifications

### Python Dependencies (requirements.txt)
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
joblib>=1.1.0
tabulate>=0.9.0
```

### Path Configuration
Both main analysis scripts use project-rooted absolute paths:
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'raw', 'forestfires_classification.csv')
```

### Machine Learning Models Implemented
1. **Random Forest Classifier** - Best performing model (AUC: 0.9556)
2. **Support Vector Machine (SVM)** - Second best (AUC: 0.8685)
3. **Neural Network (MLP)** - Third best (AUC: 0.8365)

## 🚀 Execution Workflow

1. **Data Preparation** - Run `main_analysis.py` to:
   - Load and clean data
   - Generate visualizations
   - Perform hyperparameter tuning
   - Export results to poster_data.json

2. **Table Generation** - Run `generate_tables.py` to:
   - Read poster_data.json
   - Generate formatted tables for the poster

3. **Poster Finalization** - Open `final_poster.html` in browser

## 📈 Key Metrics & Results

- **Dataset:** 517 instances, 13 features
- **Best Model:** Random Forest (Accuracy: 85.58%, AUC: 0.9556)
- **Data Cleaning:** Removed 1 outlier row (FFMC < 20)
- **Cross-Validation:** 10-fold stratified cross-validation
- **Hyperparameter Tuning:** Multi-stage grid search for optimal parameters

## 🔧 Recent Updates

- **Path Correction:** All scripts now use absolute project-rooted paths for cross-environment compatibility
- **Table Generation:** Added tabulate library support for professional table formatting
- **Documentation:** Comprehensive project structure documentation created

---
*This document was automatically generated on 2025-11-28*