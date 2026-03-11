**Minor Recommendation System – Synthetic Dataset and Experiments**

### Overview

This repository contains the synthetic dataset, data generation pipeline, and model training code used in the experiments for a research study on recommending university minors (supplementary educational tracks) to students.

The work investigates how to support students’ decision‑making by predicting how well a student is likely to perform in a given minor and using this as a signal for recommendations. Instead of predicting a binary or coarse “interest” label, the models learn a custom continuous target, **`dfMark`**, defined as:

\[
 dfMark = student’s grade in the minor - historical average grade for that minor
\]

This allows the system to focus on whether a student is expected to over‑ or under‑perform relative to typical outcomes for that minor.

The best‑performing approach in the experiments is a **Multilayer Perceptron (MLP) regressor** trained on this target. A key contribution is the introduction of an **`isInterested`** feature encoding thematic alignment between the student’s major and the minor’s field (derived from an official classifier of specialties). Incorporating this feature substantially improves predictive performance, increasing the coefficient of determination from roughly **\(R^2 = 0.79\)** to **\(R^2 = 0.88\)** in the final prototype.

To ensure **reproducibility** while protecting student privacy, the repository provides a synthetic dataset and generators that mimic key statistical and structural properties of the real data. Practitioners can adapt this framework to build conceptually similar recommendation systems in other educational settings.

### Repository Structure

- **`dataset-generation/`**: Generation and joining of synthetic data.
  - `generate_students.py`: Creates a population of synthetic students with majors, streams, groups, and GPA (plus group/stream average GPA).
  - `generate_student_minors.py`: Generates synthetic minor enrollments and grades for each student, including `dfMark` and `isInterested`.
  - `dataset_join.py`: Joins student metadata into the minor‑grades table to produce the enriched dataset.
  - `datasets/`:
    - `students.csv`: Generated synthetic students.
    - `student_minors.csv`: Generated minor records per student.
    - `student_minors_enriched.csv`: Joined table with student and minor information (used by the models).

- **`dataset-analysis/`**: Scripts for exploratory analysis and figures.
  - `analyze_students.py`: Produces plots such as grade distributions, correlation matrices, and the effect of `isInterested`.
  - `analysis_plots/`: Example output plots (e.g., distribution grids, correlation heatmaps).

- **`models/`**: Training and comparison of predictive models for `dfMark`.
  - `linear_regression/linear_regression_experiment.py`: Extended linear models (Linear, Ridge, Lasso, ElasticNet) with cross‑validation and diagnostics.
  - `random_forest/random_forest_experiment.py`: Random Forest regressor experiments (baseline vs. enriched features).
  - `gradient_boosting/gradient_boosting_experiment.py`: Gradient Boosting regressor experiments.
  - `mlp/mlp_experiment.py`: Enhanced MLP regressor experiments, including cross‑validation, learning curves, residual analysis, prediction vs. truth plots, and SHAP‑based feature importance.
  - Each model subfolder contains `models_plots/…` with logs, JSON summaries, and figures from example runs.

> **Note:** The web service prototype mentioned in the paper is not part of this repository; here the focus is on the synthetic data and the experimental framework.

### Synthetic Data Design

The synthetic data is designed to mirror several important properties of the real‑world dataset while containing no personal data:

- **Performance distributions**: For each course, student grades are sampled from a (truncated) normal distribution. Some courses are intentionally shifted toward higher grades to reflect that certain minors are less difficult.
- **Dependency on GPA and course difficulty**: A student’s grade in a minor depends both on:
  - the student’s overall GPA, and
  - the historical average grade for that minor (`minor_mean`).
- **Interest alignment (`isInterested`)**: A low‑weight factor encodes whether the student’s major is related to the minor’s field. In `generate_student_minors.py`, this is derived deterministically from the relationship between the student’s major and the course ID, approximating the official classifier of specialties.
- **Hierarchical structure**: Students belong to **groups**, which are organized into **streams** within majors. The synthetic generation preserves this hierarchy and its correlations (e.g., group GPA correlates with individual GPA and stream GPA), as reflected in correlation analyses.

These design choices ensure that the main empirical conclusions of the paper—particularly the impact of `isInterested` on predictive performance and the relative performance of different model classes—can be reproduced on the synthetic data.

### Dependencies

The code assumes a recent Python 3 environment (e.g. Python 3.9+). Typical dependencies include:

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `scipy`
- `shap`
- `joblib`

You can install them via:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy shap joblib
```

### Reproducing the Synthetic Dataset

The `dataset-generation/datasets/` folder already contains example CSV files used in the experiments. To fully regenerate them from scratch, run:

```bash
cd code-final

# 1) Generate synthetic students
python dataset-generation/generate_students.py \
  --output dataset-generation/datasets/students.csv \
  --count 16000

# 2) Generate synthetic minor enrollments and grades
python dataset-generation/generate_student_minors.py \
  --students dataset-generation/datasets/students.csv \
  --output dataset-generation/datasets/student_minors.csv

# 3) Join students and minor records into an enriched table
python dataset-generation/dataset_join.py \
  --students dataset-generation/datasets/students.csv \
  --minors dataset-generation/datasets/student_minors.csv \
  --out dataset-generation/datasets/student_minors_enriched.csv
```

The main modeling scripts expect `student_minors_enriched.csv` as input.

### Running Exploratory Analysis

To reproduce basic descriptive figures (e.g., distributions, correlation matrices, and the effect of `isInterested` on grades):

```bash
python dataset-analysis/analyze_students.py \
  --input dataset-generation/datasets/student_minors.csv \
  --outdir dataset-analysis/analysis_plots
```

This will regenerate plots similar to those discussed in the paper (e.g., per‑course distributions and correlation heatmaps).

### Running the Experiments

All model scripts expose a simple command‑line interface. In general they take:

- `--input` / `-i`: path to the input CSV (typically `dataset-generation/datasets/student_minors_enriched.csv`),
- `--outdir` / `-o`: directory where logs, plots, and result JSON files are written,
- an optional `--no-save` flag (for some scripts) to disable saving trained models.

Examples:

```bash
# Linear / regularized regression experiments
python models/linear_regression/linear_regression_experiment.py \
  --input dataset-generation/datasets/student_minors_enriched.csv \
  --outdir models/linear_regression/models_plots/experiments

# MLP experiments (baseline vs. enhanced with isInterested)
python models/mlp/mlp_experiment.py \
  --input dataset-generation/datasets/student_minors_enriched.csv \
  --outdir models/mlp/models_plots/mlp_experiments
```

Other model scripts (Random Forest and Gradient Boosting) follow the same pattern; use `--help` to see their exact arguments:

```bash
python models/random_forest/random_forest_experiment.py --help
python models/gradient_boosting/gradient_boosting_experiment.py --help
```

Each experiment script:

- trains **baseline** models without the `isInterested` feature, and **enhanced** models that include it,
- reports metrics such as \(R^2\), MAE, RMSE, and cross‑validation scores,
- saves plots (learning curves, residuals, prediction vs. truth) and summary JSON files under the specified `--outdir`.

In the MLP case, an additional SHAP‑based analysis is performed to visualize feature importance, further validating the role of `isInterested`.

### Adapting the Framework

To adapt this framework to another educational context:

- replace the synthetic generation step with your own (or map your real data into the same schema),
- define an appropriate notion of **performance relative to the course average** (analogous to `dfMark`),
- construct an **interest / alignment** feature similar to `isInterested` based on your institution’s classification of programs or disciplines,
- reuse or modify the experiment scripts in `models/` to compare baseline vs. enriched feature sets and different model families.

For full methodological details and discussion of results, please refer to the accompanying paper.

