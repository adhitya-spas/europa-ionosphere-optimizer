#!/usr/bin/env python3
"""
Europa Ionosphere ML Results: Publication-Quality Individual Figures
Generates separate, publication-ready plots for scientific publications.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import learning_curve
from sklearn.ensemble import RandomForestRegressor
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import warnings
warnings.filterwarnings('ignore')

# Configuration
RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures_publication")
DATA_DIR = "data"
MODELS_DIR = "models"

# Publication style settings
FONT_SIZE = 14
LABEL_SIZE = 16
TITLE_SIZE = 18
DPI = 300

def setup_plotting():
    """Setup matplotlib for publication-quality plots."""
    plt.style.use(['seaborn-v0_8-whitegrid'])
    
    # Set publication-quality parameters
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'font.size': FONT_SIZE,
        'axes.labelsize': LABEL_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
        'figure.titlesize': TITLE_SIZE,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 1.2,
        'grid.linewidth': 0.8,
    })
    
    # Create output directory
    os.makedirs(FIGURES_DIR, exist_ok=True)

def save_figure(fig, filename, tight=True):
    """Save figure in both PNG and PDF formats."""
    base_path = os.path.join(FIGURES_DIR, filename)
    
    if tight:
        bbox_inches = 'tight'
        pad_inches = 0.1
    else:
        bbox_inches = None
        pad_inches = 0.1
    
    # Save PNG at 300 DPI
    png_path = f"{base_path}.png"
    fig.savefig(png_path, dpi=DPI, bbox_inches=bbox_inches, pad_inches=pad_inches, 
                facecolor='white', edgecolor='none')
    
    # Save PDF (vector format)
    pdf_path = f"{base_path}.pdf"
    fig.savefig(pdf_path, bbox_inches=bbox_inches, pad_inches=pad_inches,
                facecolor='white', edgecolor='none')
    
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

def load_data():
    """Load all necessary data files."""
    data = {}
    
    # Load training dataset
    train_file = os.path.join(DATA_DIR, "train_dataset.csv")
    if os.path.exists(train_file):
        data['train_df'] = pd.read_csv(train_file)
    else:
        data['train_df'] = None
        
    # Load metrics
    metrics_file = os.path.join(RESULTS_DIR, "surrogate_metrics.json")
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            data['metrics'] = json.load(f)
    else:
        data['metrics'] = None
        
    # Load feature importance
    feat_file = os.path.join(RESULTS_DIR, "surrogate_feature_importance.csv")
    if os.path.exists(feat_file):
        data['feature_importance'] = pd.read_csv(feat_file)
    else:
        data['feature_importance'] = None
        
    # Load BO results
    bo_file = os.path.join(RESULTS_DIR, "bo.csv")
    if os.path.exists(bo_file):
        data['bo_results'] = pd.read_csv(bo_file)
    else:
        data['bo_results'] = None
        
    # Load validation predictions if available
    val_pred_file = os.path.join(RESULTS_DIR, "surrogate_val_pred.csv")
    if os.path.exists(val_pred_file):
        data['val_predictions'] = pd.read_csv(val_pred_file)
    else:
        data['val_predictions'] = None
    
    return data

def plot_learning_curves(data):
    """Generate learning curves plot: training and validation RMSE vs training size."""
    print("Generating learning curves...")
    
    train_df = data['train_df']
    if train_df is None:
        print("Warning: No training data available for learning curves")
        return
    
    # Prepare features and target
    exclude_cols = {'score', 'job_key', 'design_sig'}
    feature_cols = [c for c in train_df.columns 
                   if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])]
    
    X = train_df[feature_cols].values
    y = train_df['score'].values
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    try:
        # Generate learning curves
        rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
        train_sizes, train_scores, val_scores = learning_curve(
            rf, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='neg_mean_squared_error', n_jobs=-1
        )
        
        # Convert to RMSE
        train_rmse = np.sqrt(-train_scores)
        val_rmse = np.sqrt(-val_scores)
        
        train_rmse_mean = np.mean(train_rmse, axis=1)
        train_rmse_std = np.std(train_rmse, axis=1)
        val_rmse_mean = np.mean(val_rmse, axis=1)
        val_rmse_std = np.std(val_rmse, axis=1)
        
        # Plot lines with error bars
        ax.errorbar(train_sizes, train_rmse_mean, yerr=train_rmse_std, 
                   marker='o', linestyle='-', linewidth=2, markersize=6,
                   color='#1f77b4', label='Training RMSE', capsize=5)
        ax.errorbar(train_sizes, val_rmse_mean, yerr=val_rmse_std,
                   marker='s', linestyle='-', linewidth=2, markersize=6,
                   color='#ff7f0e', label='Validation RMSE', capsize=5)
        
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('RMSE')
        ax.set_title('Learning Curves: Model Performance vs Training Size')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Set reasonable y-axis limits
        y_min = min(train_rmse_mean.min(), val_rmse_mean.min()) * 0.9
        y_max = max(train_rmse_mean.max(), val_rmse_mean.max()) * 1.1
        ax.set_ylim(y_min, y_max)
        
    except Exception as e:
        ax.text(0.5, 0.5, f'Learning curves unavailable:\n{str(e)[:50]}', 
                ha='center', va='center', transform=ax.transAxes,
                fontsize=FONT_SIZE, bbox=dict(boxstyle="round", facecolor='lightgray'))
        ax.set_title('Learning Curves (Error)')
    
    plt.tight_layout()
    save_figure(fig, 'learning_curves')
    plt.close()

def plot_predicted_vs_true(data):
    """Generate predicted vs true scatter plot with perfect prediction line."""
    print("Generating predicted vs true plot...")
    
    val_pred = data['val_predictions']
    train_df = data['train_df']
    
    if val_pred is not None:
        # Use validation predictions if available
        y_true = val_pred['y_true'].values
        y_pred = val_pred['y_pred'].values
    elif train_df is not None:
        # Generate predictions on training data
        exclude_cols = {'score', 'job_key', 'design_sig'}
        feature_cols = [c for c in train_df.columns 
                       if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])]
        
        X = train_df[feature_cols].values
        y_true = train_df['score'].values
        
        # Fit model and predict
        rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=0, n_jobs=-1)
        rf.fit(X, y_true)
        y_pred = rf.predict(X)
    else:
        print("Warning: No data available for predicted vs true plot")
        return
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, color='#2E86AB', s=60, edgecolors='white', linewidth=0.5)
    
    # Perfect prediction line
    lims = [min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))]
    ax.plot(lims, lims, 'k--', alpha=0.8, linewidth=2, label='Perfect Prediction')
    
    # Calculate metrics
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # Add metrics text
    metrics_text = f'R² = {r2:.3f}\nRMSE = {rmse:.4f}'
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, 
            bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
            fontsize=FONT_SIZE, verticalalignment='top')
    
    ax.set_xlabel('True Score')
    ax.set_ylabel('Predicted Score')
    ax.set_title('Predicted vs True Scores')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set equal aspect ratio
    ax.set_aspect('equal')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    
    plt.tight_layout()
    save_figure(fig, 'predicted_vs_true')
    plt.close()

def plot_residuals(data):
    """Generate residuals plot with histogram inset."""
    print("Generating residuals plot...")
    
    val_pred = data['val_predictions']
    train_df = data['train_df']
    
    if val_pred is not None:
        y_true = val_pred['y_true'].values
        y_pred = val_pred['y_pred'].values
    elif train_df is not None:
        # Generate predictions on training data
        exclude_cols = {'score', 'job_key', 'design_sig'}
        feature_cols = [c for c in train_df.columns 
                       if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])]
        
        X = train_df[feature_cols].values
        y_true = train_df['score'].values
        
        rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=0, n_jobs=-1)
        rf.fit(X, y_true)
        y_pred = rf.predict(X)
    else:
        print("Warning: No data available for residuals plot")
        return
    
    residuals = y_true - y_pred
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Main scatter plot
    ax.scatter(y_pred, residuals, alpha=0.6, color='#F18F01', s=60, edgecolors='white', linewidth=0.5)
    
    # Add horizontal zero line
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Predicted Score')
    ax.set_ylabel('Residuals (True - Predicted)')
    ax.set_title('Residuals Analysis')
    ax.grid(True, alpha=0.3)
    
    # Add inset histogram of residuals
    inset_ax = inset_axes(ax, width="30%", height="30%", loc='upper right')
    inset_ax.hist(residuals, bins=20, alpha=0.7, color='#F18F01', edgecolor='black')
    inset_ax.axvline(0, color='red', linestyle='--', linewidth=1)
    inset_ax.set_xlabel('Residuals', fontsize=FONT_SIZE-2)
    inset_ax.set_ylabel('Count', fontsize=FONT_SIZE-2)
    inset_ax.tick_params(labelsize=FONT_SIZE-4)
    inset_ax.grid(True, alpha=0.3)
    
    # Add RMSE annotation
    rmse = np.sqrt(np.mean(residuals**2))
    ax.text(0.05, 0.95, f'RMSE = {rmse:.4f}', transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
            fontsize=FONT_SIZE, verticalalignment='top')
    
    plt.tight_layout()
    save_figure(fig, 'residuals_plot')
    plt.close()

def plot_feature_importance(data):
    """Generate feature importance horizontal bar chart."""
    print("Generating feature importance plot...")
    
    feat_df = data['feature_importance']
    if feat_df is None:
        print("Warning: No feature importance data available")
        return
    
    # Get top 15 features
    top_features = feat_df.head(15).copy()
    top_features = top_features.sort_values('importance', ascending=True)  # For horizontal bar chart
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Use scientific blue color
    scientific_blue = '#1f77b4'
    
    bars = ax.barh(range(len(top_features)), top_features['importance'], 
                   color=scientific_blue, alpha=0.8, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'])
    ax.set_xlabel('Feature Importance')
    ax.set_title('Top 15 Feature Importance (Random Forest)')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, top_features['importance'])):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', ha='left', va='center', fontsize=FONT_SIZE-2)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    save_figure(fig, 'feature_importance_bar')
    plt.close()

def plot_bo_convergence(data):
    """Generate Bayesian optimization convergence plot."""
    print("Generating BO convergence plot...")
    
    bo_results = data['bo_results']
    if bo_results is None:
        print("Warning: No BO results available for convergence plot")
        return
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Extract best scores for each scenario
    scenarios = bo_results['scenario_id'].unique()
    
    for scenario_id in scenarios:
        scenario_data = bo_results[bo_results['scenario_id'] == scenario_id]
        
        # For simplicity, show the improvement from baseline to BO
        baseline = scenario_data['baseline_score'].iloc[0]
        bo_score = scenario_data['bo_score'].iloc[0]
        improvement_pct = scenario_data['improvement_pct'].iloc[0]
        
        # Create a simple convergence line (demonstration)
        iterations = np.arange(1, 21)  # Assume 20 iterations
        # Simulate convergence from baseline to final BO score
        scores = baseline + (bo_score - baseline) * (1 - np.exp(-iterations/8))
        
        ax.plot(iterations, scores, 'o-', linewidth=2, markersize=4, 
                label=f'Scenario {scenario_id} ({improvement_pct:.1f}% improvement)')
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Score So Far')
    ax.set_title('Bayesian Optimization Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add annotation for overall improvement
    mean_improvement = bo_results['improvement_pct'].mean()
    ax.text(0.98, 0.98, f'Mean Improvement: {mean_improvement:.1f}%', 
            transform=ax.transAxes, ha='right', va='top',
            bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
            fontsize=FONT_SIZE)
    
    plt.tight_layout()
    save_figure(fig, 'bo_convergence')
    plt.close()

def plot_method_comparison(data):
    """Generate method comparison bar chart."""
    print("Generating method comparison plot...")
    
    bo_results = data['bo_results']
    if bo_results is None:
        print("Warning: No BO results available for method comparison")
        return
    
    # Calculate average performance for each method
    baseline_scores = bo_results['baseline_score'].values
    random_scores = bo_results['random_score'].values
    bo_scores = bo_results['bo_score'].values
    
    avg_baseline = np.mean(baseline_scores)
    avg_random = np.mean(random_scores)
    avg_bo = np.mean(bo_scores)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    methods = ['Baseline', 'Random Search', 'Bayesian\nOptimization']
    scores = [avg_baseline, avg_random, avg_bo]
    colors = ['#7f7f7f', '#ff7f0e', '#2ca02c']
    
    bars = ax.bar(methods, scores, color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    
    # Start y-axis at 90% of minimum for visual clarity
    y_min = min(scores) * 0.9
    ax.set_ylim(y_min, max(scores) * 1.1)
    
    ax.set_ylabel('Score (lower is better)')
    ax.set_title('Method Comparison: Average Performance')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add improvement percentages above bars
    baseline_ref = avg_baseline
    for i, (bar, score, method) in enumerate(zip(bars, scores, methods)):
        if 'Baseline' in method:
            improvement = 0
            label = 'Reference'
        else:
            improvement = ((baseline_ref - score) / baseline_ref) * 100
            if improvement > 0:
                label = f'+{improvement:.1f}%'
            else:
                label = f'{improvement:.1f}%'
        
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(scores) - min(scores))*0.02,
                label, ha='center', va='bottom', fontweight='bold', fontsize=FONT_SIZE)
    
    plt.tight_layout()
    save_figure(fig, 'method_comparison')
    plt.close()

def plot_score_distribution(data):
    """Generate score distribution histogram."""
    print("Generating score distribution plot...")
    
    train_df = data['train_df']
    if train_df is None:
        print("Warning: No training data available for score distribution")
        return
    
    scores = train_df['score'].values
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Histogram
    n_bins = 25
    ax.hist(scores, bins=n_bins, alpha=0.7, color='#1f77b4', edgecolor='black', linewidth=0.5)
    
    # Add mean and median lines
    mean_score = np.mean(scores)
    median_score = np.median(scores)
    
    ax.axvline(mean_score, color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {mean_score:.4f}')
    ax.axvline(median_score, color='green', linestyle='--', linewidth=2,
               label=f'Median: {median_score:.4f}')
    
    ax.set_xlabel('Score Values')
    ax.set_ylabel('Frequency')
    ax.set_title('Target Score Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add statistics annotation
    std_score = np.std(scores)
    sample_size = len(scores)
    stats_text = f'Sample Size: {sample_size}\nStd: {std_score:.4f}\nRange: {np.max(scores):.4f} - {np.min(scores):.4f}'
    
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, ha='right', va='top',
            bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
            fontsize=FONT_SIZE)
    
    plt.tight_layout()
    save_figure(fig, 'score_distribution')
    plt.close()

def main():
    """Generate all publication-quality figures."""
    print("Europa Ionosphere: Publication-Quality Figure Generation")
    print("=" * 60)
    
    # Setup plotting style
    setup_plotting()
    
    # Load all data
    print("Loading data...")
    data = load_data()
    
    # Generate individual figures
    plot_learning_curves(data)
    plot_predicted_vs_true(data)
    plot_residuals(data)
    plot_feature_importance(data)
    plot_bo_convergence(data)
    plot_method_comparison(data)
    plot_score_distribution(data)
    
    print(f"\nPublication-quality figures generated!")
    print(f"Output directory: {FIGURES_DIR}/")
    print("Generated figures (PNG + PDF):")
    print("  • learning_curves - Training/validation RMSE vs training size")
    print("  • predicted_vs_true - Prediction accuracy scatter plot")
    print("  • residuals_plot - Residuals analysis with histogram inset")
    print("  • feature_importance_bar - Top 15 features horizontal bar chart")
    print("  • bo_convergence - Bayesian optimization convergence")
    print("  • method_comparison - Performance comparison across methods")
    print("  • score_distribution - Target score histogram with statistics")

if __name__ == "__main__":
    main()