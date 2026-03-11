"""
Enhanced MLP Experiment for dfMark Prediction

Experiments:
1. Baseline (excluding isInterested)
2. Enhanced (including isInterested)

Adds:
- RMSE
- 5-Fold Cross Validation
- Learning Curves
- Residual Analysis
- Prediction vs True Plot
"""

import os
import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from scipy.stats import wilcoxon
import joblib


# ==============================
# Feature Mapping
# ==============================
def prepare_features():
    return {
        'type_id': 'type_id',
        'module': 'module',
        'year': 'year',
        'course': 'course_id',
        'minorMeanMark': 'minor_mean',
        'streamMeanMark': 'gpa_stream',
        'groupMeanMark': 'gpa_group',
        'meanMark': 'gpa',
        'isInterested': 'isInterested'
    }

# ==============================
# SHAP Feature Importance
# ==============================
import shap

def compute_shap(best_model, X, feature_names, out_path, sample_size=5000):
    """
    Compute SHAP values and plot feature importance for MLPRegressor.
    Parameters:
        best_model: trained MLPRegressor
        X: numpy array, features for SHAP
        feature_names: list of feature names
        out_path: path to save plot
        sample_size: subset of X to compute SHAP (for speed)
    """
    # Take a subset for speed
    if X.shape[0] > sample_size:
        idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X_subset = X[idx]
    else:
        X_subset = X

    # KernelExplainer works for any model
    explainer = shap.KernelExplainer(best_model.predict, X_subset)
    shap_values = explainer.shap_values(X_subset)

    # Summary plot (bar)
    plt.figure()
    shap.summary_plot(shap_values, X_subset, feature_names=feature_names, show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ==============================
# Logger
# ==============================
def setup_logger(outdir: str):
    logger = logging.getLogger('mlp_experiment')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(os.path.join(outdir, 'train.log'))
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger


# ==============================
# Plotting Utilities
# ==============================
def plot_learning_curve(model, X, y, out_path, title):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring='r2',
        train_sizes=np.linspace(0.1, 1.0, 5),
        random_state=1
    )

    plt.figure()
    plt.plot(train_sizes, train_scores.mean(axis=1), label="Train R2")
    plt.plot(train_sizes, test_scores.mean(axis=1), label="CV R2")
    plt.xlabel("Training Size")
    plt.ylabel("R2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_residuals(y_true, y_pred, out_path):
    residuals = y_true - y_pred
    plt.figure()
    plt.scatter(y_pred, residuals)
    plt.axhline(0)
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.title("Residual Analysis")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_prediction_vs_true(y_true, y_pred, out_path):
    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.plot([y_true.min(), y_true.max()],
             [y_true.min(), y_true.max()])
    plt.xlabel("True Values")
    plt.ylabel("Predictions")
    plt.title("Prediction vs True")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ==============================
# Core Experiment
# ==============================
def run_experiment(input_csv: str, outdir: str, save_models: bool = True):
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)

    results = {
        "baseline": {},
        "enhanced": {}
    }

    df = pd.read_csv(input_csv)
    mapping = prepare_features()

    baseline_cols = [mapping[k] for k in ['type_id', 'module', 'year', 'course',
                                          'minorMeanMark', 'streamMeanMark', 'groupMeanMark', 'meanMark']]
    enhanced_cols = baseline_cols + [mapping['isInterested']]

    req_cols = set(baseline_cols + ['dfMark'])
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input CSV: {missing}")

    X_baseline = df[baseline_cols].copy()
    X_enhanced = df[enhanced_cols].copy()
    y = df['dfMark'].astype(float).values

    Xb_train, Xb_test, y_train, y_test = train_test_split(X_baseline, y, test_size=0.2, random_state=1)
    Xe_train, Xe_test, _, _ = train_test_split(X_enhanced, y, test_size=0.2, random_state=1)

    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()

    Xb_train_scaled = scaler.fit_transform(imputer.fit_transform(Xb_train))
    Xb_test_scaled = scaler.transform(imputer.transform(Xb_test))
    Xe_train_scaled = scaler.fit_transform(imputer.fit_transform(Xe_train))
    Xe_test_scaled = scaler.transform(imputer.transform(Xe_test))

    activations = ['identity', 'logistic', 'tanh', 'relu']
    solvers = ['lbfgs', 'adam']
    alphas = [1e-4, 0.01]

    def evaluate_cv(model, X, y, tag, n_splits=5):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=1)
        fold_r2 = []

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            r2 = r2_score(y_test, preds)
            fold_r2.append(r2)

            # Plots
            plot_learning_curve(model, X_train, y_train, os.path.join(outdir, f"{tag}_learning_curve_{fold_idx}.png"), f"{tag} Learning Curve")
            plot_residuals(y_test, preds, os.path.join(outdir, f"{tag}_residuals_{fold_idx}.png"))
            plot_prediction_vs_true(y_test, preds, os.path.join(outdir, f"{tag}_pred_vs_true_{fold_idx}.png"))


        return np.array(fold_r2)

    def evaluate(model, X_train, X_test, y_train, y_test, tag):
        start = time.time()
        model.fit(X_train, y_train)
        duration = time.time() - start

        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean()

        # Plots
        plot_learning_curve(model, X_train, y_train, os.path.join(outdir, f"{tag}_learning_curve.png"), f"{tag} Learning Curve")
        plot_residuals(y_test, preds, os.path.join(outdir, f"{tag}_residuals.png"))
        plot_prediction_vs_true(y_test, preds, os.path.join(outdir, f"{tag}_pred_vs_true.png"))

        return {"r2": float(r2), "mae": float(mae), "rmse": float(rmse), "cv_r2": float(cv_r2), "fit_time_s": float(duration)}

    def grid_search_cv(X, y, tag):
        best = None
        for activation in activations:
            for solver in solvers:
                for alpha in alphas:
                    cfg_name = f"{tag}_{activation}_{solver}_{alpha}"
                    logger.info(f"Trying config: {cfg_name}")

                    model = MLPRegressor(hidden_layer_sizes=(100,),
                                        activation=activation,
                                        solver=solver,
                                        alpha=alpha,
                                        random_state=1,
                                        max_iter=10000,
                                        tol=1e-4,
                                        verbose=False)

                    # Получаем R² по fold’ам
                    fold_r2 = evaluate_cv(model, X, y, tag=cfg_name, n_splits=5)
                    mean_r2 = fold_r2.mean()
                    metrics = {"r2": float(mean_r2), "cv_r2_folds": fold_r2.tolist()}

                    logger.info(f"{cfg_name} metrics: {metrics}")

                    if best is None or mean_r2 > best["metrics"]["r2"]:
                        best = {"model": model, "metrics": metrics}
        return best

    # Baseline
    logger.info("Running baseline experiment (excluding isInterested)")
    best_baseline = grid_search_cv(Xb_train_scaled, y_train, tag='baseline')
    baseline_r2 = evaluate_cv(best_baseline["model"], Xb_train_scaled, y_train, tag='baseline')
    results["baseline"]["cv_r2_folds"] = baseline_r2.tolist()

    if save_models and best_baseline:
        joblib.dump(best_baseline["model"], os.path.join(outdir, "best_baseline_mlp.joblib"))

    # Enhanced
    logger.info("Running enhanced experiment (including isInterested)")
    best_enhanced = grid_search_cv(Xe_train_scaled, y_train, tag='enhanced')
    enhanced_r2 = evaluate_cv(best_enhanced["model"], Xe_train_scaled, y_train, tag='enhanced')
    results["enhanced"]["cv_r2_folds"] = enhanced_r2.tolist()

    if save_models and best_enhanced:
        joblib.dump(best_enhanced["model"], os.path.join(outdir, "best_enhanced_mlp.joblib"))
    
    stat, p_value = wilcoxon(baseline_r2, enhanced_r2, alternative='two-sided')
    logger.info(f"Wilcoxon test for isInterested: stat={stat:.4f}, p-value={p_value:.4f}")

    if p_value < 0.05:
        logger.info("Improvement from isInterested is statistically significant (p < 0.05)")
    else:
        logger.info("Improvement from isInterested is NOT statistically significant")

    # save summary
    with open(os.path.join(outdir, "mlp_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    logger.info("Experiment complete.")
    logger.info(json.dumps(results, indent=2))

        
    # SHAP for enhanced model
    logger.info("Computing SHAP feature importance for the best enhanced model")
    shap_out_path = os.path.join(outdir, "shap_feature_importance.png")
    feature_names_enhanced = enhanced_cols
    compute_shap(best_enhanced["model"], Xe_test_scaled, feature_names_enhanced, shap_out_path)
    logger.info(f"SHAP feature importance plot saved to {shap_out_path}")


def main():
    parser = argparse.ArgumentParser(description="Enhanced MLP Experiment for dfMark Prediction")
    parser.add_argument("--input", "-i", default="../../dataset-generation/student_minors_enriched.csv")
    parser.add_argument("--outdir", "-o", default="./models/mlp_experiments_2")
    parser.add_argument("--no-save", dest="save", action="store_false", help="Do not save trained models")
    args = parser.parse_args()
    run_experiment(args.input, args.outdir, save_models=args.save)


if __name__ == "__main__":
    main()