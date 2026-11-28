"""Evaluation tool for speed estimation and 5-level speed classification.

Reads a ground-truth CSV (`run_id, cls, true_speed, unit, true_class` or Appendix A
format with `true_speed_mps` / `true_speed_kmh`) and per-run log CSV(s) produced by
`run_live.py --log-csv`. Computes confusion matrix, exact accuracy, within-one-class
accuracy, per-class precision/recall, and speed MAE, saving tables and a plot to `results/`.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vision.speed import SPEED_CLASSES

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SPEED_CLASSES)}


def load_speed_ground_truth_csv(path: str | Path) -> pd.DataFrame:
    """Load speed ground-truth CSV supporting both Phase 6 and Appendix A schemas."""
    df = pd.read_csv(path)
    required = {"run_id", "cls", "true_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Speed ground-truth CSV missing required columns: {sorted(missing)}")

    df["run_id"] = df["run_id"].astype(str).str.strip()
    df["cls"] = df["cls"].astype(str).str.strip()
    df["true_class"] = df["true_class"].astype(str).str.strip().str.upper()

    if "true_speed_mps" in df.columns:
        df["true_speed_mps"] = pd.to_numeric(df["true_speed_mps"], errors="coerce")
    elif "true_speed" in df.columns:
        speeds = pd.to_numeric(df["true_speed"], errors="coerce")
        units = (
            df["unit"].astype(str).str.strip().str.lower()
            if "unit" in df.columns
            else pd.Series("mps", index=df.index)
        )
        df["true_speed_mps"] = np.where(units.isin(["kmh", "km/h", "kph"]), speeds / 3.6, speeds)
    elif "true_speed_kmh" in df.columns:
        df["true_speed_mps"] = pd.to_numeric(df["true_speed_kmh"], errors="coerce") / 3.6
    else:
        df["true_speed_mps"] = np.nan

    return df


def load_speed_log_csv(path: str | Path) -> pd.DataFrame:
    """Load a per-frame measurement log CSV created by MeasurementCsvLogger."""
    df = pd.read_csv(path)
    for col in ("t", "speed_mps", "speed_kmh"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "speed_class" in df.columns:
        df["speed_class"] = df["speed_class"].fillna("").astype(str).str.strip().str.upper()
    return df


def _trim_frames(df: pd.DataFrame, trim_fraction: float) -> pd.DataFrame:
    if len(df) < 5 or trim_fraction <= 0.0:
        return df
    df_sorted = df.sort_values("t").reset_index(drop=True)
    n_trim = int(len(df_sorted) * trim_fraction)
    if n_trim > 0 and (len(df_sorted) - 2 * n_trim) >= 1:
        return df_sorted.iloc[n_trim : len(df_sorted) - n_trim]
    return df_sorted


def evaluate_speed_runs(
    gt_df: pd.DataFrame,
    run_logs: dict[str, pd.DataFrame],
    target_cls: str | None = None,
    trim_fraction: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Evaluate speed estimation and 5-level classification across ground-truth runs.

    Returns:
        (per_run_df, confusion_df, per_class_df, summary_dict)
    """
    rows: list[dict[str, Any]] = []

    for _, gt_row in gt_df.iterrows():
        run_id = str(gt_row["run_id"])
        row_cls = str(gt_row["cls"])
        if target_cls is not None and row_cls != target_cls:
            continue

        log_df = run_logs.get(run_id)
        if log_df is None or log_df.empty:
            continue

        filtered = log_df.copy()
        if "cls" in filtered.columns:
            filtered = filtered[filtered["cls"] == row_cls]
        filtered = filtered[filtered["speed_class"].isin(SPEED_CLASSES)]
        if filtered.empty:
            continue

        stable = _trim_frames(filtered, trim_fraction=trim_fraction)
        class_counts = Counter(stable["speed_class"].tolist())
        pred_class = class_counts.most_common(1)[0][0]

        valid_mps = stable["speed_mps"].dropna()
        pred_mps = float(valid_mps.median()) if not valid_mps.empty else np.nan
        true_mps = float(gt_row["true_speed_mps"]) if pd.notna(gt_row["true_speed_mps"]) else np.nan
        abs_err_mps = abs(pred_mps - true_mps) if pd.notna(pred_mps) and pd.notna(true_mps) else np.nan

        true_class = str(gt_row["true_class"])
        exact = pred_class == true_class
        within_one = (
            abs(CLASS_TO_IDX[pred_class] - CLASS_TO_IDX[true_class]) <= 1
            if true_class in CLASS_TO_IDX and pred_class in CLASS_TO_IDX
            else False
        )

        rows.append({
            "run_id": run_id,
            "cls": row_cls,
            "n_frames": int(len(stable)),
            "true_speed_mps": true_mps,
            "pred_speed_mps": pred_mps,
            "abs_err_mps": abs_err_mps,
            "true_class": true_class,
            "pred_class": pred_class,
            "exact_match": exact,
            "within_one_match": within_one,
        })

    per_run_df = pd.DataFrame(rows)
    if per_run_df.empty:
        return per_run_df, pd.DataFrame(), pd.DataFrame(), {}

    # 5x5 Confusion matrix (rows = true, cols = pred)
    cm = np.zeros((len(SPEED_CLASSES), len(SPEED_CLASSES)), dtype=int)
    for _, r in per_run_df.iterrows():
        ti = CLASS_TO_IDX.get(r["true_class"])
        pi = CLASS_TO_IDX.get(r["pred_class"])
        if ti is not None and pi is not None:
            cm[ti, pi] += 1

    confusion_df = pd.DataFrame(cm, index=list(SPEED_CLASSES), columns=list(SPEED_CLASSES))

    # Per-class precision, recall, F1
    metric_rows: list[dict[str, Any]] = []
    for idx, cls_name in enumerate(SPEED_CLASSES):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = (2 * prec * rec / (prec + rec)) if pd.notna(prec) and pd.notna(rec) and (prec + rec) > 0 else np.nan
        metric_rows.append({
            "speed_class": cls_name,
            "support": support,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
    per_class_df = pd.DataFrame(metric_rows)

    exact_acc = float(per_run_df["exact_match"].mean())
    within_one_acc = float(per_run_df["within_one_match"].mean())
    valid_errs = per_run_df["abs_err_mps"].dropna()
    mae_mps = float(valid_errs.mean()) if not valid_errs.empty else np.nan

    summary = {
        "n_runs": float(len(per_run_df)),
        "exact_accuracy": exact_acc,
        "within_one_accuracy": within_one_acc,
        "mae_mps": mae_mps,
        "mae_kmh": mae_mps * 3.6 if pd.notna(mae_mps) else np.nan,
    }

    return per_run_df, confusion_df, per_class_df, summary


def save_confusion_plot(confusion_df: pd.DataFrame, out_png: Path, title: str = "Speed Confusion Matrix") -> None:
    """Save confusion matrix heatmap PNG."""
    fig, ax = plt.subplots(figsize=(7, 6))
    mat = confusion_df.values
    im = ax.imshow(mat, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    labels = list(confusion_df.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    thresh = mat.max() / 2.0 if mat.size > 0 else 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                str(mat[i, j]),
                ha="center",
                va="center",
                color="white" if mat[i, j] > thresh else "black",
            )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _gather_run_logs(args: argparse.Namespace, gt_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    run_logs: dict[str, list[pd.DataFrame]] = {}

    if args.logs:
        for item in args.logs:
            if "=" not in item:
                raise ValueError(f"--logs items must be run_id=path.csv, got: {item}")
            rid, path_str = item.split("=", 1)
            run_logs.setdefault(rid.strip(), []).append(load_speed_log_csv(path_str))

    if args.logs_dir:
        log_dir = Path(args.logs_dir)
        run_ids = gt_df["run_id"].tolist()
        for csv_path in sorted(log_dir.glob("*.csv")):
            stem = csv_path.stem
            matched_id = next(
                (rid for rid in sorted(run_ids, key=len, reverse=True) if stem == rid or stem.startswith(f"{rid}_")),
                None,
            )
            if matched_id is not None:
                run_logs.setdefault(matched_id, []).append(load_speed_log_csv(csv_path))

    if args.log:
        combined = load_speed_log_csv(args.log)
        if args.segments:
            seg_df = pd.read_csv(args.segments)
            for _, row in seg_df.iterrows():
                rid = str(row["run_id"]).strip()
                t0, t1 = float(row["t_start"]), float(row["t_end"])
                sub = combined[(combined["t"] >= t0) & (combined["t"] <= t1)]
                if not sub.empty:
                    run_logs.setdefault(rid, []).append(sub)
        elif "run_id" in combined.columns:
            for rid, sub in combined.groupby("run_id"):
                run_logs.setdefault(str(rid).strip(), []).append(sub)
        else:
            raise ValueError("--log requires either --segments <segments.csv> or a run_id column in the log")

    return {rid: pd.concat(dfs, ignore_index=True) for rid, dfs in run_logs.items()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate speed estimation and classification against ground truth.")
    parser.add_argument("--gt", type=str, required=True, help="Ground-truth CSV (run_id, cls, true_speed, unit, true_class).")
    parser.add_argument("--logs", nargs="*", default=None, help="Explicit run_id=path.csv pairs.")
    parser.add_argument("--logs-dir", type=str, default=None, help="Directory of log CSVs named <run_id>*.csv.")
    parser.add_argument("--log", type=str, default=None, help="Single combined log CSV (with --segments or run_id column).")
    parser.add_argument("--segments", type=str, default=None, help="CSV mapping run_id, t_start, t_end into --log.")
    parser.add_argument("--cls", type=str, default="all", help="Target object class (person|two_wheeler|car|all).")
    parser.add_argument("--trim", type=float, default=0.1, help="Fraction of frames to trim at start/end of run.")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory for CSVs and plot.")
    parser.add_argument("--prefix", type=str, default=None, help="Output file prefix (default: speed_<cls>).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gt_df = load_speed_ground_truth_csv(args.gt)
    target_cls = None if args.cls.lower() == "all" else args.cls
    prefix = args.prefix or f"speed_{args.cls}"

    run_logs = _gather_run_logs(args, gt_df)
    per_run_df, confusion_df, per_class_df, summary = evaluate_speed_runs(
        gt_df=gt_df,
        run_logs=run_logs,
        target_cls=target_cls,
        trim_fraction=args.trim,
    )

    if per_run_df.empty:
        print("No matching valid speed logs found for any ground-truth run.")
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_csv = out_dir / f"{prefix}_per_run.csv"
    cm_csv = out_dir / f"{prefix}_confusion_matrix.csv"
    metrics_csv = out_dir / f"{prefix}_metrics.csv"
    plot_png = out_dir / f"{prefix}_confusion.png"

    per_run_df.to_csv(per_run_csv, index=False)
    confusion_df.to_csv(cm_csv)
    per_class_df.to_csv(metrics_csv, index=False)
    save_confusion_plot(confusion_df, plot_png, title=f"Speed Confusion Matrix ({args.cls})")

    print("\n" + "=" * 72)
    print(f"SPEED EVALUATION REPORT ({args.cls})")
    print("=" * 72)
    print(f"Runs evaluated:       {int(summary['n_runs'])}")
    print(f"Exact accuracy:       {summary['exact_accuracy'] * 100.0:.2f}%")
    print(f"Within-1-class acc:   {summary['within_one_accuracy'] * 100.0:.2f}%")
    if np.isfinite(summary["mae_mps"]):
        print(f"Speed MAE:            {summary['mae_mps']:.3f} m/s ({summary['mae_kmh']:.2f} km/h)")
    print("\nConfusion Matrix (rows=True, cols=Pred):")
    print(confusion_df.to_string())
    print("\nPer-Class Metrics:")
    print(per_class_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved outputs to {out_dir}/ ({per_run_csv.name}, {cm_csv.name}, {metrics_csv.name}, {plot_png.name})")
    print("=" * 72 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
