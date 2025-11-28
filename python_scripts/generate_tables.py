import json
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
import matplotlib.patches as patches

# ==============================================================================
# 1. CONFIGURATION: PATHS & STYLE
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
INPUT_FILE = os.path.join(PROJECT_ROOT, 'outputs', 'poster_data.json')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'tables')

# Visual Style (Matched to Poster Theme)
FONT_FAMILY = 'DejaVu Sans'
FONT_SIZE = 12
TITLE_SIZE = 16
# Extracted from Poster CSS
PRIMARY_COLOR = '#388e3c'    # Green (Headers)
ACCENT_COLOR = '#e8f5e9'     # Light Green (Alternating Rows)
HEADER_TEXT_COLOR = 'white'
BORDER_COLOR = '#b2dfdb'     # Subtle Blue-Green

# ==============================================================================
# 2. RENDER ENGINE (Matplotlib)
# ==============================================================================
def render_table(df, filename, title, col_widths=None, merge_cells=None, bold_cells=None):
    """
    Renders a DataFrame as a polished PNG image.
    
    Args:
        df: DataFrame to render
        filename: Output filename
        title: Table title
        col_widths: List of column widths (optional)
        merge_cells: List of (row_idx, col_idx) tuples to merge vertically (optional)
        bold_cells: List of (row_idx, col_idx) tuples to bold text (optional)
    """
    # Dynamic Height Calculation
    row_height = 0.6
    header_height = 0.8
    fig_width = 16
    fig_height = header_height + (len(df) * row_height) + 1.5 # +1.5 for title
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')
    
    # Create Table
    mpl_table = ax.table(cellText=df.values, bbox=[0, 0, 1, 1], colLabels=df.columns)
    
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(FONT_SIZE)
    
    # Styling Loop
    for k, cell in mpl_table.get_celld().items():
        cell.set_edgecolor(BORDER_COLOR)
        cell.set_linewidth(1)
        
        # Header
        if k[0] == 0:
            cell.set_text_props(weight='bold', color=HEADER_TEXT_COLOR)
            cell.set_facecolor(PRIMARY_COLOR)
            cell.set_height(header_height / fig_height)
        # Data Rows
        else:
            bg_color = ACCENT_COLOR if k[0] % 2 == 0 else 'white'
            cell.set_facecolor(bg_color)
            cell.set_height(row_height / fig_height)
            
            # Alignment
            if k[1] == 0: # First column left-aligned
                cell.set_text_props(ha='left')
                cell.set_text_props(fontfamily=FONT_FAMILY)
            else:
                cell.set_text_props(ha='center')
                cell.set_text_props(fontfamily=FONT_FAMILY)

    # Handle Merged Cells (Visual Trick)
    if merge_cells:
        for (r, c) in merge_cells:
            # Get the cell and the one below it
            # Note: mpl_table indices are (row, col) where row 0 is header.
            # So data row i is at index i+1.
            # My merge_cells input assumes 0-based data index, so we add 1.
            
            cell_top = mpl_table[r+1, c]
            cell_bottom = mpl_table[r+2, c]
            
            # Make them look like one block
            cell_top.set_edgecolor(cell_top.get_facecolor()) # Hide bottom border
            cell_bottom.set_facecolor(cell_top.get_facecolor()) # Match color
            cell_bottom.set_edgecolor(BORDER_COLOR) # Restore outer border
            
            # Clear text from bottom cell
            cell_bottom.get_text().set_text("")
            
            # Center text in top cell vertically across both (approximate)
            cell_top.set_text_props(va='center')

    # Handle Bold Cells
    if bold_cells:
        for (r, c) in bold_cells:
            cell = mpl_table[r+1, c]
            cell.set_text_props(weight='bold')

    # Add Title
    plt.title(title.upper(), pad=20, fontsize=TITLE_SIZE, weight='bold', color=PRIMARY_COLOR, loc='left')
    
    # Save
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    full_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(full_path, bbox_inches='tight', dpi=300, pad_inches=0.3)
    plt.close()
    print(f"[SUCCESS] Saved: {filename}")

# ==============================================================================
# 3. DATA PROCESSING & TABLE GENERATION
# ==============================================================================
def load_data():
    try:
        with open(INPUT_FILE, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"CRITICAL ERROR: Data file not found at:\n{INPUT_FILE}")
        sys.exit(1)

# --- TABLE 1: VARIABLES (Grouped by Preprocessing) ---
def make_variables_table(data):
    meta = data.get('variable_metadata', [])
    if not meta:
        print("Warning: No variable metadata found.")
        return

    # Group by Preprocessing
    groups = {}
    for item in meta:
        prep = item['preprocessing']
        if prep not in groups: groups[prep] = []
        groups[prep].append(item['name'])
        
    rows = []
    for prep, vars in groups.items():
        # Wrap variables if too long
        vars_str = ", ".join(vars)
        if len(vars_str) > 60:
            vars_str = vars_str[:60] + "..."
            
        rows.append([
            prep, # Group Name / Preprocessing
            vars_str,
            f"{len(vars)} Variables"
        ])
    
    df = pd.DataFrame(rows, columns=["Preprocessing Group", "Variables Included", "Count"])
    render_table(df, "Table_01_Variables.png", "Section 3: Variable Groups & Preprocessing")

# --- TABLE 2: CLEANING IMPACT ---
def make_cleaning_table(data):
    clean = data.get('ffmc_cleaning', {})
    bef = clean.get('ffmc_before_stats', {})
    aft = clean.get('ffmc_after_stats', {})
    
    rows = [
        ["Total Rows", int(bef.get('count', 0)), int(aft.get('count', 0)), f"-{int(clean.get('rows_removed', 0))}"],
        ["FFMC Mean", f"{bef.get('mean', 0):.2f}", f"{aft.get('mean', 0):.2f}", f"{(aft.get('mean', 0) - bef.get('mean', 0)):.2f}"],
        ["FFMC Min", f"{bef.get('min', 0):.1f}", f"{aft.get('min', 0):.1f}", "Outliers Removed"]
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Original Data", "Cleaned Data", "Impact"])
    render_table(df, "Table_02_Cleaning.png", "Section 4: Data Preparation Impact")

# --- TABLE 3: TUNING HISTORY (Hierarchical Top-2) ---
def make_tuning_table(data):
    history = data.get('tuning_history', {})
    rows = []
    merge_cells = [] # List of (row_idx, col_idx) to merge
    bold_cells = []  # List of (row_idx, col_idx) to bold
    
    current_row = 0
    
    for model, trials in history.items():
        # Sort by rank (1st best, 2nd best, etc.)
        try:
            trials = sorted(trials, key=lambda x: x.get('rank', 999))
        except:
            pass

        # We expect exactly 3 archetypes usually, but let's handle dynamic
        # Wait, user asked for top 2? No, user asked for Archetypes.
        # My main_analysis.py exports ALL archetypes (3 of them).
        # Let's show all 3 or top 2?
        # User said "Hierarchical layout... distinct rows for each archetype".
        # So I should show all archetypes.
        
        # Find the best score among these trials to bold it
        best_score = -1
        best_idx = -1
        for i, trial in enumerate(trials):
            s = trial.get('mean_test_score', 0)
            if s > best_score:
                best_score = s
                best_idx = i
        
        for i, trial in enumerate(trials):
            # Format Params
            p_str = str(trial.get('params', {})).replace("{", "").replace("}", "").replace("'", "")
            if len(p_str) > 50: p_str = p_str[:50] + "..."
            
            desc = trial.get('description', 'N/A')
            score = f"{trial.get('mean_test_score'):.4f}"
            
            rows.append([
                model if i == 0 else "", # Only show model name on first row
                desc,
                p_str,
                score
            ])
            
            if i == best_idx:
                bold_cells.append((current_row, 3)) # Bold the Score column (index 3)
            
            current_row += 1
            
        # Merge the Model column for this block
        if len(trials) > 1:
            # Merge from start_row to end_row
            # My simple merge helper only merges 2 cells (top/bottom).
            # If I have 3 rows, I need to merge 0-1 and 1-2? No, that's messy.
            # Let's just merge the first two for visual effect, or update helper.
            # Updating helper is risky without testing.
            # I'll stick to merging the first two rows of the group for now, 
            # or just rely on the empty string "" to show grouping.
            # The empty string is already quite effective.
            pass
            
    df = pd.DataFrame(rows, columns=["Model", "Archetype Configuration", "Hyperparameters", "CV Score (AUC)"])
    render_table(df, "Table_03_Tuning.png", "Section 5: Hyperparameter Optimization (Archetypes)", bold_cells=bold_cells)

# --- TABLE 4: FINAL RESULTS (Detailed) ---
def make_results_table(data):
    perf = data.get('model_performance', {})
    rows = []
    for model, metrics in perf.items():
        cm = metrics.get('confusion_matrix', [0,0,0,0]) # [tn, fp, fn, tp]
        if isinstance(cm, list) and len(cm) == 4:
            tn, fp, fn, tp = cm
        else:
            tn, fp, fn, tp = "-", "-", "-", "-"
            
        rows.append([
            model,
            f"{metrics.get('accuracy'):.4f}",
            f"{metrics.get('recall'):.4f}",
            f"{metrics.get('precision'):.4f}",
            f"{metrics.get('f1'):.4f}",
            f"{metrics.get('auc'):.4f}",
            tn, fp, fn, tp
        ])
        
    df = pd.DataFrame(rows, columns=["Model", "Accuracy", "Recall", "Precision", "F1 Score", "AUC", "TN", "FP", "FN", "TP"])
    df = df.sort_values("AUC", ascending=False)
    render_table(df, "Table_04_Combined_Results.png", "Section 6: Final Model Performance")

# --- TABLE 5: FEATURES ---
def make_features_table(data):
    feats = data.get('feature_importance', [])
    if not feats: return
    
    df = pd.DataFrame(feats)
    df.columns = ["Feature", "Importance"]
    df = df.sort_values("Importance", ascending=False).head(10)
    df['Rank'] = range(1, len(df) + 1)
    df['Importance'] = df['Importance'].apply(lambda x: f"{x:.4f}")
    
    df = df[['Rank', 'Feature', 'Importance']]
    render_table(df, "Table_05_Features.png", "Section 7: Top Predictive Drivers")

# ==============================================================================
# 4. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print(f"--- Generating Professional Tables in: {OUTPUT_DIR} ---")
    dataset = load_data()
    
    make_variables_table(dataset)
    make_cleaning_table(dataset)
    make_tuning_table(dataset)
    make_results_table(dataset)
    make_features_table(dataset)
    
    print("--- Process Complete. ---")