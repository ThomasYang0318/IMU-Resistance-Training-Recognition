"""Experiment 032. Reproduce 023, then compare matched end-of-repetition features.

Run from the repository root. Only aggregate results are saved. A new output
directory is required. Rows sharing a rep key are kept in archive order for the
reference replay and both removed for the sensitivity analysis.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "aeba68e899ed01f00cb137bba60cf69537f6de03"
ROOT = Path("artifacts/fatigue_rpe_vo2")
SRC = ROOT / "023_rep_level_rpe_subject_rotation_20260520"
DEST = ROOT / "032_rpe_progress_audit"
KEY = ["folder", "exercise", "set_id", "rep_id"]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
IMU = [s + "_" + f for s in ["acc_mag", "gyro_mag"] for f in ["std", "range", "diff_rms"]]
ARCHIVE = ["set_index_numeric", "rep_progress", "cumulative_tut_sec"]
COUNT = ["set_index_numeric", "rep_order", "cumulative_tut_sec"]
FEATURES = {
    "archive_fraction": ARCHIVE,
    "archive_fraction_load": ARCHIVE + ["kg"],
    "no_progress_load": ["set_index_numeric", "cumulative_tut_sec", "kg"],
    "count": COUNT,
    "count_load": COUNT + ["kg"],
    "count_load_imu": COUNT + ["kg"] + IMU,
    "count_load_no_tut": ["set_index_numeric", "rep_order", "kg"],
    "count_load_no_tut_imu": ["set_index_numeric", "rep_order", "kg"] + IMU,
}
INPUT = "input_rep_level_7subject_features.csv"
PRED = "rep_rpe_rotation_predictions.csv"
MAT = "M4_add_one__kg_rpe_1to10_confusion_matrix.csv"
REFERENCE = "archive_fraction_load"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def load_input(src):
    cols = KEY + ["rep_index", "rep_duration_sec", "kg", "borg", "excluded_from_training",
                  "set_index_numeric", "n_reps", "rep_order", "rep_progress", "cumulative_tut_sec"] + IMU
    d = pd.read_csv(src / INPUT, usecols=cols)
    d = d[d.excluded_from_training.eq(False) & d.borg.notna()].reset_index(drop=True)
    require(len(d) == 1945 and d.folder.nunique() == 7, "Unexpected 023 cohort")
    require(not d.isna().any().any(), "Unexpected missing values")
    require(d.borg.between(1, 10).all() and d.borg.eq(d.borg.round()).all(), "Unexpected labels")
    by_set = d.groupby(KEY[:3], sort=False)
    require(by_set.rep_index.diff().dropna().ge(0).all(), "Repetition order changed")
    require(d.rep_order.eq(by_set.cumcount()).all(), "Unexpected rep_order")
    require(d.n_reps.eq(by_set.borg.transform("size")).all(), "Unexpected set length")
    np.testing.assert_allclose(d.rep_progress, d.rep_order / (d.n_reps - 1).clip(lower=1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(d.cumulative_tut_sec, by_set.rep_duration_sec.cumsum(), atol=1e-9, rtol=0)
    return d


def split_indices(d):
    groups = sorted(d.folder.unique())
    for i, held in enumerate(groups):
        val = groups[(i + 1) % len(groups)]
        tr = d.index[~d.folder.isin([held, val])]
        va, te = d.index[d.folder.eq(val)], d.index[d.folder.eq(held)]
        require(d.loc[tr, "folder"].nunique() == 5 and len(va) and len(te), "Invalid rotation")
        yield i + 1, tr, va, te


def fit_oof(d, features):
    # 023 has all eight exercises in every group. Require train to cover all categories.
    encoded = pd.get_dummies(d.exercise, dtype=float)
    y = d.borg.to_numpy(float)
    preds = np.full(len(d), np.nan)
    folds = np.zeros(len(d), dtype=int)
    for f, tr, va, te in split_indices(d):
        require(encoded.loc[tr].any(axis=0).all(), "Unseen exercise in archive")
        keep = [c for c in features if d.loc[tr, c].count() >= 20 and d.loc[tr, c].nunique() > 1]
        x = np.column_stack([d[keep].to_numpy(float), encoded.to_numpy(float)])
        best, selected = np.inf, None
        for alpha in ALPHAS:
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
            model.fit(x[tr], y[tr])
            mae = np.mean(abs(model.predict(x[va]) - y[va]))
            if mae < best - 1e-12:
                best, selected = mae, model
        require(not folds[te].any(), "Test overlap")
        preds[te] = selected.predict(x[te])
        folds[te] = f
    require(np.all(folds) and np.isfinite(preds).all(), "Incomplete predictions")
    return folds, preds


def rounded(p):
    return np.clip(np.rint(p), 1, 10).astype(int)


def check_reference(src, d, folds, pred):
    cols = ["stage", "fold", "borg_true", "borg_pred"] + KEY
    r = pd.read_csv(src / PRED, usecols=cols)
    r = r[r.stage.eq("M4_add_one__kg")].reset_index(drop=True)
    # The reference is written in fold order, preserving within-fold source order.
    ii = np.argsort(folds, kind="stable")
    pd.testing.assert_frame_equal(r[KEY], d.loc[ii, KEY].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(r.fold, folds[ii])
    np.testing.assert_array_equal(r.borg_true, d.borg.to_numpy()[ii])
    np.testing.assert_allclose(r.borg_pred, pred[ii], atol=1e-8, rtol=0)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (d.borg.to_numpy(int) - 1, rounded(pred) - 1), 1)
    np.testing.assert_array_equal(cm, pd.read_csv(src / MAT, index_col=0).to_numpy())


def run(src, save):
    d = load_input(src)
    ambiguous = d.duplicated(KEY, keep=False)
    require(ambiguous.sum() == 2, "Expected one ambiguous composite key")
    rows = []
    for label, data in [("all", d), ("omit_ambiguous", d[~ambiguous].reset_index(drop=True))]:
        # Omission is a scoring/training sensitivity. Keep original time/count values.
        y = data.borg.to_numpy(float)
        results = {}
        for name, cols in FEATURES.items():
            folds, results[name] = fit_oof(data, cols)
        if label == "all":
            check_reference(src, data, folds, results[REFERENCE])
        referr = abs(results[REFERENCE] - y)
        for name, pred in results.items():
            e, r = abs(pred - y), abs(rounded(pred) - y)
            fold_delta = [np.mean((e - referr)[folds == f]) for f in range(1, 8)]
            rows.append(dict(sample=label, model=name, n=len(y), groups=len(fold_delta),
                             mae=e.mean(), rmse=np.sqrt(np.mean(e**2)),
                             mean_group_mae=np.mean([e[folds == f].mean() for f in range(1, 8)]),
                             exact_n=int(sum(r == 0)), within_one_n=int(sum(r <= 1)),
                             exact=np.mean(r == 0), within_one=np.mean(r <= 1),
                             delta_mae_vs_fraction_load=np.mean(e - referr),
                             groups_lower_mae_vs_fraction_load=sum(x < -1e-10 for x in fold_delta)))
    metrics = pd.DataFrame(rows)
    main = metrics[metrics["sample"].eq("all")].set_index("model")
    delta = main.at["count_load", "mae"] - main.at[REFERENCE, "mae"]
    config = dict(source_commit=BASE, input_files=[INPUT, PRED, MAT], groups="sorted folder",
                  alpha_grid=ALPHAS, selection="minimum validation MAE, first within 1e-12, no refit",
                  exercise="one-hot in all models", numeric=FEATURES, model="StandardScaler + Ridge",
                  split="cyclic 5 train, 1 validation (next), 1 test", missing="no missing cells in scope",
                  versions=dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                                scipy=scipy.__version__, scikit_learn=sklearn.__version__))
    summary = dict(schema_version="1.0", experiment_id="032", domain="fatigue_rpe_vo2", name="rpe_progress_audit",
                   created_at="2026-12-16", status="formal", task="rep-level RPE regression",
                   question="Does removing the realized set-size denominator alter held-out MAE in 023?",
                   input_data=[str(SRC / INPUT)], input_artifacts=[str(SRC)], output_dir=str(DEST),
                   command="python tools/audit_rpe_progress.py --output-dir " + str(DEST),
                   git_commit="dirty-worktree", source_commit=BASE, split=config["split"],
                   primary_metrics=dict(reference_mae=main.at[REFERENCE, "mae"], count_load_mae=main.at["count_load", "mae"],
                                        delta_mae=delta, reference_predictions_checked=len(d), reference_abs_tol=1e-8,
                                        reference_confusion_cells_checked=100, ambiguous_rows=int(ambiguous.sum())),
                   key_files=dict(overall_metrics="metrics/overall.csv", config="run_config.yaml", manifest="manifest.csv"),
                   notes="Script added to source_commit. Canonical paths and date describe the recorded run. "
                         "Retrospective archive analysis only. No PPG, real-time test or participant linkage.")
    save.mkdir(parents=True, exist_ok=False)
    (save / "metrics").mkdir()
    metrics.to_csv(save / "metrics/overall.csv", index=False, float_format="%.10f")
    for file, obj in [("run_config.yaml", config), ("summary.json", summary)]:
        (save / file).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    names = ["metrics/overall.csv", "run_config.yaml", "summary.json"]
    digests = [(name, hashlib.sha256((save / name).read_bytes()).hexdigest()) for name in names]
    pd.DataFrame(digests, columns=["path", "sha256"]).to_csv(save / "manifest.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=SRC)
    parser.add_argument("--output-dir", type=Path, default=DEST)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    run(args.input_dir, args.output_dir)
