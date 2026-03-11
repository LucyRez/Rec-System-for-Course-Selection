"""
Enhanced Gradient Boosting Experiment for dfMark Prediction

Experiments:
1. Baseline (excluding isInterested)
2. Enhanced (including isInterested)

Adds:
- RMSE
- 5-Fold Cross Validation
- Learning Curves
- Residual Analysis
- Prediction vs True Plot
- Feature Importance Plot (best model only)

Metrics: R², MAE, RMSE
"""

import os
import argparse
import json
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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
        'isInterested': 'isInterested',
    }


# ==============================
# Logger
# ==============================
def setup_logger(outdir: str):
    logger = logging.getLogger('gradient_boosting_experiment')
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')

        sh = logging.StreamHandler()
        sh.setFormatter(fmt)

        fh = logging.FileHandler(os.path.join(outdir, 'gb_train.log'))
        fh.setFormatter(fmt)

        logger.addHandler(sh)
        logger.addHandler(fh)

    return logger


# ==============================
# Plotting Utilities
# ==============================
def plot_learning_curve(model, X, y, out_path, title):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y,
        cv=5,
        scoring='r2',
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
    plt.plot(
        [y_true.min(), y_true.max()],
        [y_true.min(), y_true.max()]
    )
    plt.xlabel("True Values")
    plt.ylabel("Predictions")
    plt.title("Prediction vs True")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_feature_importance(model, feature_names, out_path, title):
    importances = model.feature_importances_

    indices = np.argsort(importances)[::-1]
    sorted_importances = importances[indices]
    sorted_names = np.array(feature_names)[indices]

    plt.figure()
    plt.bar(range(len(sorted_importances)), sorted_importances)
    plt.xticks(
        range(len(sorted_importances)),
        sorted_names,
        rotation=45,
        ha="right"
    )
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ==============================
# Core Experiment
# ==============================
def run_experiment(input_csv: str, outdir: str, save_models: bool = True):

    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)

    df = pd.read_csv(input_csv)
    mapping = prepare_features()

    baseline_cols = [
        mapping['type_id'], mapping['module'], mapping['year'],
        mapping['course'], mapping['minorMeanMark'],
        mapping['streamMeanMark'], mapping['groupMeanMark'],
        mapping['meanMark'],
    ]

    enhanced_cols = baseline_cols + [mapping['isInterested']]

    available = set(df.columns)
    baseline_cols = [c for c in baseline_cols if c in available]
    enhanced_cols = [c for c in enhanced_cols if c in available]

    if 'dfMark' not in available:
        raise ValueError("Missing required column 'dfMark'")

    baseline_feature_names = baseline_cols.copy()
    enhanced_feature_names = enhanced_cols.copy()

    X_baseline = df[baseline_cols].copy()
    X_enhanced = df[enhanced_cols].copy()
    y = df['dfMark'].astype(float).values

    # 80/20 split
    Xb_train, Xb_test, y_train, y_test = train_test_split(
        X_baseline, y, test_size=0.2, random_state=1
    )
    Xe_train, Xe_test, _, _ = train_test_split(
        X_enhanced, y, test_size=0.2, random_state=1
    )

    # Imputation
    imputer_b = SimpleImputer(strategy='mean')
    imputer_e = SimpleImputer(strategy='mean')

    Xb_train = imputer_b.fit_transform(Xb_train)
    Xb_test = imputer_b.transform(Xb_test)

    Xe_train = imputer_e.fit_transform(Xe_train)
    Xe_test = imputer_e.transform(Xe_test)

    configs = [
        {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4},
    ]

    def evaluate(model, X_train, X_test, y_train, y_test, tag):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=5,
            scoring='r2'
        )

        logger.info(
            f"{tag} | R2={r2:.4f} MAE={mae:.4f} RMSE={rmse:.4f} "
            f"CV_R2={cv_scores.mean():.4f}"
        )

        plot_learning_curve(
            model, X_train, y_train,
            os.path.join(outdir, f"{tag}_learning_curve.png"),
            f"{tag} Learning Curve"
        )

        plot_residuals(
            y_test, preds,
            os.path.join(outdir, f"{tag}_residuals.png")
        )

        plot_prediction_vs_true(
            y_test, preds,
            os.path.join(outdir, f"{tag}_pred_vs_true.png")
        )

        return {
            "r2": float(r2),
            "mae": float(mae),
            "rmse": float(rmse),
            "cv_r2_mean": float(cv_scores.mean())
        }

    results = {}

    for tag, X_train, X_test, feature_names in [
        ("baseline", Xb_train, Xb_test, baseline_feature_names),
        ("enhanced", Xe_train, Xe_test, enhanced_feature_names)
    ]:

        best_score = -np.inf
        best_model = None
        best_metrics = None

        for cfg in configs:
            model = GradientBoostingRegressor(
                n_estimators=cfg["n_estimators"],
                learning_rate=cfg["learning_rate"],
                max_depth=cfg["max_depth"],
                random_state=1
            )

            metrics = evaluate(
                model, X_train, X_test, y_train, y_test,
                f"{tag}_{cfg}"
            )

            if metrics["r2"] > best_score:
                best_score = metrics["r2"]
                best_model = model
                best_metrics = metrics

        results[tag] = best_metrics

        # Feature Importance for best model
        if best_model is not None:
            plot_feature_importance(
                best_model,
                feature_names,
                os.path.join(outdir, f"{tag}_feature_importance.png"),
                f"{tag.capitalize()} Feature Importance"
            )

        if save_models and best_model:
            joblib.dump(
                best_model,
                os.path.join(outdir, f"best_{tag}_gb.joblib")
            )

    with open(os.path.join(outdir, "gb_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Experiment complete.")
    logger.info(json.dumps(results, indent=2))


# ==============================
# CLI
# ==============================
def main():
    parser = argparse.ArgumentParser(
        description="Enhanced Gradient Boosting Experiment"
    )
    parser.add_argument(
        "--input", "-i",
        default="../../dataset-generation/student_minors_enriched.csv"
    )
    parser.add_argument(
        "--outdir", "-o",
        default="./models/gb_experiments"
    )
    parser.add_argument(
        "--no-save",
        dest="save",
        action="store_false"
    )

    args = parser.parse_args()
    run_experiment(args.input, args.outdir, save_models=args.save)


if __name__ == "__main__":
    main()