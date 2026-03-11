"""
Extended Random Forest Experiment for dfMark Prediction

Adds:
- RMSE
- 5-Fold Cross Validation
- Learning Curves
- Residual Analysis
- Prediction vs True plots
- Feature Importance

"""

import os
import argparse
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score, learning_curve
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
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
    logger = logging.getLogger('random_forest_experiment')
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(os.path.join(outdir, 'rf_train.log'))
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)

    return logger


# ==============================
# Visualization
# ==============================

def plot_prediction_vs_true(y_true, y_pred, outdir, tag):
    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.plot([y_true.min(), y_true.max()],
             [y_true.min(), y_true.max()])
    plt.xlabel("True Values")
    plt.ylabel("Predictions")
    plt.title(f"Prediction vs True ({tag})")
    plt.savefig(os.path.join(outdir, f"{tag}_prediction_vs_true.png"))
    plt.close()


def plot_residuals(y_true, y_pred, outdir, tag):
    residuals = y_true - y_pred

    plt.figure()
    plt.hist(residuals, bins=30)
    plt.title(f"Residual Distribution ({tag})")
    plt.savefig(os.path.join(outdir, f"{tag}_residual_hist.png"))
    plt.close()

    plt.figure()
    plt.scatter(y_pred, residuals)
    plt.axhline(0)
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.title(f"Residuals vs Predicted ({tag})")
    plt.savefig(os.path.join(outdir, f"{tag}_residual_vs_pred.png"))
    plt.close()


def plot_learning_curve(model, X, y, outdir, tag):
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        scoring='neg_root_mean_squared_error',
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1
    )

    train_rmse = -train_scores
    val_rmse = -val_scores

    plt.figure()
    plt.plot(train_sizes, train_rmse.mean(axis=1), label="Train RMSE")
    plt.plot(train_sizes, val_rmse.mean(axis=1), label="Validation RMSE")
    plt.xlabel("Training Size")
    plt.ylabel("RMSE")
    plt.title(f"Learning Curve ({tag})")
    plt.legend()
    plt.savefig(os.path.join(outdir, f"{tag}_learning_curve.png"))
    plt.close()


def plot_feature_importance(model, feature_names, outdir, tag):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    plt.figure()
    plt.bar(range(len(sorted_importances)), sorted_importances)
    plt.xticks(range(len(sorted_importances)), sorted_features, rotation=45, ha='right')
    plt.title(f"Feature Importance ({tag})")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{tag}_feature_importance.png"))
    plt.close()

    return dict(zip(sorted_features, sorted_importances))


# ==============================
# Cross Validation
# ==============================

def compute_cross_validation(model, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=1)

    rmse_scores = -cross_val_score(
        model, X, y,
        scoring='neg_root_mean_squared_error',
        cv=kf,
        n_jobs=-1
    )

    r2_scores = cross_val_score(
        model, X, y,
        scoring='r2',
        cv=kf,
        n_jobs=-1
    )

    return {
        'rmse_mean': float(rmse_scores.mean()),
        'rmse_std': float(rmse_scores.std()),
        'r2_mean': float(r2_scores.mean()),
        'r2_std': float(r2_scores.std())
    }


# ==============================
# Experiment Core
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

    baseline_cols = [c for c in baseline_cols if c in df.columns]
    enhanced_cols = [c for c in enhanced_cols if c in df.columns]

    if 'dfMark' not in df.columns:
        raise ValueError("Missing required column 'dfMark'")

    X_baseline = df[baseline_cols]
    X_enhanced = df[enhanced_cols]
    y = df['dfMark'].astype(float).values

    Xb_train, Xb_test, y_train, y_test = train_test_split(
        X_baseline, y, test_size=0.2, random_state=1
    )

    Xe_train, Xe_test, _, _ = train_test_split(
        X_enhanced, y, test_size=0.2, random_state=1
    )

    imputer = SimpleImputer(strategy='mean')

    Xb_train = imputer.fit_transform(Xb_train)
    Xb_test = imputer.transform(Xb_test)

    Xe_train = imputer.fit_transform(Xe_train)
    Xe_test = imputer.transform(Xe_test)

    configs = [
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 300, "max_depth": 10},
        {"n_estimators": 400, "max_depth": 10},
        {"n_estimators": 500, "max_depth": 10},
    ]

    def run_grid(X_train, X_test, feature_names, tag):
        best = None

        for cfg in configs:
            model = RandomForestRegressor(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                random_state=1,
                n_jobs=-1
            )

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            r2 = r2_score(y_test, preds)
            mae = mean_absolute_error(y_test, preds)
            rmse = np.sqrt(mean_squared_error(y_test, preds))

            logger.info(f"{tag} | {cfg} | R2={r2:.4f} MAE={mae:.4f} RMSE={rmse:.4f}")

            plot_prediction_vs_true(y_test, preds, outdir, f"{tag}_{cfg}")
            plot_residuals(y_test, preds, outdir, f"{tag}_{cfg}")
            plot_learning_curve(model, X_train, y_train, outdir, f"{tag}_{cfg}")

            entry = {
                "params": cfg,
                "r2": float(r2),
                "mae": float(mae),
                "rmse": float(rmse)
            }

            if best is None or r2 > best["entry"]["r2"]:
                best = {"entry": entry, "model": model}

        cv_results = compute_cross_validation(best["model"], X_train, y_train)
        best["entry"]["cv"] = cv_results

        importance = plot_feature_importance(
            best["model"],
            feature_names,
            outdir,
            f"{tag}_best"
        )
        best["entry"]["feature_importance"] = importance

        return best

    logger.info("Running Baseline Model")
    best_baseline = run_grid(Xb_train, Xb_test, baseline_cols, "baseline")

    logger.info("Running Enhanced Model")
    best_enhanced = run_grid(Xe_train, Xe_test, enhanced_cols, "enhanced")

    results = {
        "baseline": best_baseline["entry"],
        "enhanced": best_enhanced["entry"]
    }

    with open(os.path.join(outdir, "rf_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if save_models:
        joblib.dump(best_baseline["model"],
                    os.path.join(outdir, "best_baseline_rf.joblib"))
        joblib.dump(best_enhanced["model"],
                    os.path.join(outdir, "best_enhanced_rf.joblib"))

    logger.info("Experiment complete.")
    logger.info(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../../../dataset-generation/student_minors_enriched.csv")
    parser.add_argument("--outdir", default="models/rf_experiments")
    parser.add_argument("--no-save", dest="save", action="store_false")

    args = parser.parse_args()
    run_experiment(args.input, args.outdir, save_models=args.save)


if __name__ == "__main__":
    main()