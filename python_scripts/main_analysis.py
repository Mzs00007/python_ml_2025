import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn libraries
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

# -----------------------------------------------------------------------------------------
# CONFIGURATION & PATHS
# -----------------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'raw', 'forestfires_classification.csv')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
IMG_DIR = os.path.join(OUTPUT_DIR, 'images')
REPORT_PATH = os.path.join(OUTPUT_DIR, 'poster_data.json')

os.makedirs(IMG_DIR, exist_ok=True)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (10, 6)

# -----------------------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------------------
def log(message):
    print(f"\n[INFO] >>> {message}")

def convert_to_serializable(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(i) for i in obj]
    return obj

graph_data_export = {}

# -----------------------------------------------------------------------------------------
# STEP 1: DATA LOADING
# -----------------------------------------------------------------------------------------
log("Step 1: Loading Dataset...")
if not os.path.exists(RAW_DATA_PATH):
    print(f"Error: File not found at {RAW_DATA_PATH}")
    sys.exit(1)

df = pd.read_csv(RAW_DATA_PATH)
print(f"Data Loaded: {df.shape}")

# -----------------------------------------------------------------------------------------
# STEP 2: DATA CLEANING & VISUALIZATION (ENHANCED)
# -----------------------------------------------------------------------------------------
log("Step 2: Performing Data Cleaning and Advanced Visualization...")

numerical_features = ['X', 'Y', 'FFMC', 'DMC', 'DC', 'ISI', 'temp', 'RH', 'wind', 'rain']
plot_cols = [c for c in numerical_features if c in df.columns]

# 2.1: Distributions (Histograms with Density)
log("Generating Distribution Plots...")
plt.figure(figsize=(20, 15))
for i, col in enumerate(plot_cols):
    plt.subplot(4, 3, i + 1)
    sns.histplot(df[col], kde=True, bins=25, color='skyblue', edgecolor='black', linewidth=0.5)
    plt.title(f'{col} Distribution')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '01_distributions_before_cleaning.png'))
plt.close()

# 2.2: Statistical Outlier Analysis (IQR Method)
log("Calculating Outlier Statistics...")
outlier_stats = {}
for col in plot_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))]
    outlier_stats[col] = len(outliers)

graph_data_export['outlier_counts'] = outlier_stats

# 2.3: Correlation Matrix
log("Generating Correlation Matrix...")
plt.figure(figsize=(10, 8))
sns.heatmap(df[plot_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '07_correlation_matrix.png'))
plt.close()
graph_data_export['correlation_matrix'] = df[plot_cols].corr().to_dict()

# 2.4: FFMC Cleaning
log("Visualizing FFMC Cleaning...")

# Before
plt.figure(figsize=(8, 6))
sns.histplot(df['FFMC'], kde=True, bins=30, color='salmon', edgecolor='black')
plt.axvline(20, color='red', linestyle='--', label='Outlier Threshold (<20)')
plt.title("FFMC Distribution BEFORE Cleaning (Outlier Visible)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'histogram_FFMC_error.png'))
plt.close()

# Clean Data
df_clean = df[df['FFMC'] >= 20].copy()
log(f"Removed {len(df) - len(df_clean)} outlier rows (FFMC < 20)")

# After
plt.figure(figsize=(8, 6))
sns.histplot(df_clean['FFMC'], kde=True, bins=30, color='mediumseagreen', edgecolor='black')
plt.title("FFMC Distribution AFTER Cleaning")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'histogram_FFMC_after.png'))
plt.close()

# Export cleaning stats
graph_data_export['ffmc_cleaning'] = {
    'rows_removed': int(len(df) - len(df_clean)),
    'final_count': int(len(df_clean)),
    'ffmc_before_stats': df['FFMC'].describe().to_dict(),
    'ffmc_after_stats': df_clean['FFMC'].describe().to_dict()
}

# 2.5: Target Conversion
log("Converting Target Variable (T/F -> 1/0)...")
df_clean['area'] = df_clean['area'].map({'T': 1, 'F': 0})
if df_clean['area'].isnull().any(): sys.exit("Error: Target mapping failed.")

# Save Processed Data
CLEANED_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'forestfires_cleaned.csv')
os.makedirs(os.path.dirname(CLEANED_DATA_PATH), exist_ok=True)
df_clean.to_csv(CLEANED_DATA_PATH, index=False)

# -----------------------------------------------------------------------------------------
# STEP 3 & 4: FEATURE ENGINEERING & PIPELINE
# -----------------------------------------------------------------------------------------
log("Step 3-4: Feature Engineering and Pipeline Setup...")

df_clean['target'] = df_clean['area']
X = df_clean.drop(columns=['area', 'target'])
y = df_clean['target']

categorical_cols = ['month', 'day']
numerical_cols = [c for c in X.columns if c not in categorical_cols]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
])

# -----------------------------------------------------------------------------------------
# STEP 5: MODEL TRAINING & HYPERPARAMETER TUNING (ARCHETYPES)
# -----------------------------------------------------------------------------------------
log("Step 5: Performing Multi-Stage Hyperparameter Tuning (Archetypes)...")

models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Neural Network': MLPClassifier(max_iter=1000, random_state=42, early_stopping=True),
    'SVM': SVC(probability=True, random_state=42)
}

# Define Archetype Configurations
tuning_trials = {
    'Random Forest': [
        {'params': {'classifier__n_estimators': [100, 200], 'classifier__max_depth': [None], 'classifier__min_samples_split': [2], 'classifier__max_features': ['sqrt']}, 'desc': 'Config A: The Balanced Generalist'},
        {'params': {'classifier__n_estimators': [300], 'classifier__max_depth': [10, 15], 'classifier__min_samples_leaf': [4, 5], 'classifier__max_features': ['log2']}, 'desc': 'Config B: The Anti-Overfitter'},
        {'params': {'classifier__n_estimators': [1000], 'classifier__max_depth': [30], 'classifier__bootstrap': [False]}, 'desc': 'Config C: The Brute Force'}
    ],
    'SVM': [
        {'params': {'classifier__C': [1.0, 10.0], 'classifier__kernel': ['rbf'], 'classifier__gamma': ['scale']}, 'desc': 'Config A: The Smooth Operator'},
        {'params': {'classifier__C': [100.0, 1000.0], 'classifier__kernel': ['rbf', 'poly'], 'classifier__gamma': [0.1]}, 'desc': 'Config B: The Hard Liner'},
        {'params': {'classifier__C': [0.1], 'classifier__kernel': ['linear']}, 'desc': 'Config C: The Linear Separator'}
    ],
    'Neural Network': [
        {'params': {'classifier__hidden_layer_sizes': [(100,), (100, 50)], 'classifier__activation': ['relu'], 'classifier__solver': ['adam'], 'classifier__learning_rate_init': [0.001]}, 'desc': 'Config A: The Modern Standard'},
        {'params': {'classifier__hidden_layer_sizes': [(100, 100, 100), (256, 128, 64)], 'classifier__activation': ['relu', 'tanh'], 'classifier__solver': ['adam'], 'classifier__alpha': [0.0001]}, 'desc': 'Config B: The Deep Learner'},
        {'params': {'classifier__hidden_layer_sizes': [(50,)], 'classifier__activation': ['logistic', 'tanh'], 'classifier__solver': ['sgd'], 'classifier__learning_rate': ['adaptive']}, 'desc': 'Config C: The Careful Student'}
    ]
}

results_data = {}
roc_curves_data = {}
confusion_matrices_data = {}
tuning_history = {}

for model_name, model_inst in models.items():
    print(f"\n--- Training {model_name} ---")
    
    # Initialize for this model
    model_best_score = -1
    model_best_estimator = None
    model_best_params = None
    
    # List to store results for this model's archetypes
    archetype_results = []
    
    # Iterate through defined Archetypes (Configs A, B, C)
    for archetype in tuning_trials[model_name]:
        desc = archetype['desc']
        params = archetype['params']
        log(f"  > Testing Archetype: {desc}")
        
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model_inst)
        ])
        
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            clf, 
            params, 
            cv=cv, 
            scoring='roc_auc', 
            n_jobs=-1,
            return_train_score=False
        )
        
        grid_search.fit(X_train, y_train)
        
        # Capture best of this archetype
        score = grid_search.best_score_
        best_p = grid_search.best_params_
        
        # Clean params for display
        p_str = str(best_p).replace("classifier__", "")
        
        archetype_results.append({
            'rank': 0, # Placeholder, will rank later
            'params': p_str,
            'description': desc,
            'mean_test_score': score
        })
        
        # Check if this is the global best for this model
        if score > model_best_score:
            model_best_score = score
            model_best_estimator = grid_search.best_estimator_
            model_best_params = best_p
            
    # Rank the archetypes 1, 2, 3 based on score
    archetype_results.sort(key=lambda x: x['mean_test_score'], reverse=True)
    for rank, res in enumerate(archetype_results, 1):
        res['rank'] = rank
        
    tuning_history[model_name] = archetype_results
    
    best_model = model_best_estimator
    best_params = model_best_params
    best_cv_score = model_best_score
    
    log(f"Best Archetype for {model_name}: {archetype_results[0]['description']} (AUC: {best_cv_score:.4f})")
    
    # -------------------------------------------------------------------------------------
    # STEP 6: EVALUATION (Test Set)
    # -------------------------------------------------------------------------------------
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    # Store for combined plot
    roc_curves_data[model_name] = (fpr, tpr, roc_auc)
    
    # 6.1 Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    confusion_matrices_data[model_name] = cm
    
    # Flatten CM for export [tn, fp, fn, tp]
    tn, fp, fn, tp = cm.ravel()
    
    results_data[model_name] = {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': roc_auc,
        'best_params': best_params,
        'confusion_matrix': [int(tn), int(fp), int(fn), int(tp)]
    }
    
    # 6.3 Feature Importance (Random Forest Only)
    if model_name == 'Random Forest':
        rf_model = best_model.named_steps['classifier']
        preproc = best_model.named_steps['preprocessor']
        
        cat_encoder = preproc.named_transformers_['cat']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols)
        all_feature_names = numerical_cols + list(cat_feature_names)
        
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Export Feature Importance
        fi_data = []
        for i in indices:
            fi_data.append({'feature': all_feature_names[i], 'importance': importances[i]})
        graph_data_export['feature_importance'] = fi_data
        
        plt.figure(figsize=(12, 7)) # Slightly larger for text
        plt.title("Feature Importances (Random Forest)")
        bars = plt.bar(range(10), importances[indices[:10]], align="center", color="forestgreen")
        plt.xticks(range(10), [all_feature_names[i] for i in indices[:10]], rotation=45)
        
        # Add annotations
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.3f}',
                     ha='center', va='bottom')
                      
        plt.tight_layout()
        plt.savefig(os.path.join(IMG_DIR, '06_feature_importance_RF.png'), dpi=300)
        plt.savefig(os.path.join(IMG_DIR, 'feature_importance.png'), dpi=300) # For poster
        plt.close()
        log("Saved: 06_feature_importance_RF.png")

# 6.4 NEW: Combined ROC Curve
log("Generating Combined ROC Curve...")
plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red']
roc_export = {}
for (name, (fpr, tpr, roc_auc)), color in zip(roc_curves_data.items(), colors):
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')
    roc_export[name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'auc': roc_auc}

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Combined ROC Curve Comparison')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, '09_combined_roc_curve.png'), dpi=300)
plt.close()
log("Saved: 09_combined_roc_curve.png")
graph_data_export['roc_curves'] = roc_export

# 6.5 NEW: Combined Confusion Matrix
log("Generating Combined Confusion Matrix...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
cm_export = {}
for ax, (name, cm) in zip(axes, confusion_matrices_data.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Safe', 'Fire'], yticklabels=['Safe', 'Fire'])
    ax.set_title(f'{name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    cm_export[name] = cm.tolist()

plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'combined_confusion_matrix.png'), dpi=300)
plt.close()
log("Saved: combined_confusion_matrix.png")
graph_data_export['confusion_matrices'] = cm_export

# 6.6 NEW: Model Comparison Bar Chart
log("Generating Model Comparison Chart...")
metrics_df = pd.DataFrame(results_data).T
metrics_df = metrics_df[['accuracy', 'recall', 'f1', 'auc']]

metrics_df.plot(kind='bar', figsize=(12, 6), colormap='viridis', edgecolor='black')
plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.ylim(0, 1.1)
plt.legend(loc='lower right')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'model_comparison.png'), dpi=300)
plt.close()
log("Saved: model_comparison.png")

graph_data_export['model_performance'] = results_data
graph_data_export['tuning_history'] = tuning_history # Export top 2 results

# --- NEW: EXPORT VARIABLE METADATA FOR TABLE 1 ---
variable_metadata = []
# Target
variable_metadata.append({
    "name": "area",
    "type": "Categorical (Binary)",
    "role": "Target",
    "preprocessing": "Mapped T/F -> 1/0 (Binary Encoding)"
})
# Features
for col in numerical_cols:
    variable_metadata.append({
        "name": col,
        "type": "Numeric",
        "role": "Feature",
        "preprocessing": "StandardScaler (Z-Score Normalization)"
    })
for col in categorical_cols:
    variable_metadata.append({
        "name": col,
        "type": "Categorical",
        "role": "Feature",
        "preprocessing": "OneHotEncoder (Binary Vectors)"
    })

graph_data_export['variable_metadata'] = variable_metadata


# -----------------------------------------------------------------------------------------
# STEP 7: EXPORT DATA FOR POSTER
# -----------------------------------------------------------------------------------------
log("Step 7: Exporting Data for Poster...")

final_export = {
    'graph_data': graph_data_export,
    'ffmc_cleaning': graph_data_export.get('ffmc_cleaning', {}),
    'model_performance': results_data,
    'confusion_matrices': cm_export,
    'feature_importance': graph_data_export.get('feature_importance', []),
    'tuning_history': tuning_history,
    'variable_metadata': variable_metadata
}

with open(REPORT_PATH, 'w') as f:
    json.dump(convert_to_serializable(final_export), f, indent=4)

log(f"Analysis Complete. All Outputs Saved.\nReport: {REPORT_PATH}")