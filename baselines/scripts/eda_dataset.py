from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import list_npz_files, load_sequence, validate_sequence


def _nan_profile(traj: np.ndarray) -> list[int]:
    return np.isnan(traj).sum(axis=0).astype(int).tolist()


def _summarize_rows(rows: list[dict]) -> dict:
    events_n = np.array([row["events_n"] for row in rows], dtype=np.int64)
    timestamps_n = np.array([row["timestamps_n"] for row in rows], dtype=np.int64)
    range_meter_n = np.array([row["range_meter_n"] for row in rows], dtype=np.int64)
    return {
        "count": len(rows),
        "events_min": int(events_n.min()) if events_n.size else 0,
        "events_max": int(events_n.max()) if events_n.size else 0,
        "events_mean": float(events_n.mean()) if events_n.size else 0.0,
        "timestamps_len_unique": sorted(set(timestamps_n.astype(int).tolist())),
        "range_meter_len_min": int(range_meter_n.min()) if range_meter_n.size else 0,
        "range_meter_len_max": int(range_meter_n.max()) if range_meter_n.size else 0,
    }


def build_report(dataset_root: Path) -> dict:
    report: dict = {"splits": {}, "files": {}}
    for split in ("train", "test"):
        split_dir = dataset_root / split
        files = list_npz_files(split_dir)
        per_file = []
        for npz_path in files:
            seq = load_sequence(npz_path)
            chk = validate_sequence(seq)
            per_file.append(
                {
                    "id": seq.sequence_id,
                    "events_n": int(seq.events_t_sec.shape[0]),
                    "timestamps_n": int(seq.timestamps_sec.shape[0]),
                    "range_meter_n": int(seq.range_meter.shape[0]),
                    "events_t_min_sec": float(seq.events_t_sec.min())
                    if seq.events_t_sec.size
                    else None,
                    "events_t_max_sec": float(seq.events_t_sec.max())
                    if seq.events_t_sec.size
                    else None,
                    "timestamps_t_min_sec": float(seq.timestamps_sec.min())
                    if seq.timestamps_sec.size
                    else None,
                    "timestamps_t_max_sec": float(seq.timestamps_sec.max())
                    if seq.timestamps_sec.size
                    else None,
                    "range_meter_t_min_sec": float(seq.range_meter[:, 0].min())
                    if seq.range_meter.size
                    else None,
                    "range_meter_t_max_sec": float(seq.range_meter[:, 0].max())
                    if seq.range_meter.size
                    else None,
                    "nan_cols_traj": _nan_profile(seq.traj),
                    "ok": chk["ok"],
                    "issues": chk["issues"],
                }
            )
        report["splits"][split] = _summarize_rows(per_file)
        report["files"][split] = per_file
    return report


def dump_csv(report: dict, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "id",
        "events_n",
        "timestamps_n",
        "range_meter_n",
        "events_t_min_sec",
        "events_t_max_sec",
        "timestamps_t_min_sec",
        "timestamps_t_max_sec",
        "range_meter_t_min_sec",
        "range_meter_t_max_sec",
        "ok",
        "issues",
        "nan_cols_traj",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "test"):
            for row in report["files"][split]:
                line = dict(row)
                line["split"] = split
                line["issues"] = ";".join(line["issues"])
                line["nan_cols_traj"] = json.dumps(line["nan_cols_traj"], ensure_ascii=False)
                writer.writerow(line)


def dump_plots(report: dict, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = report["files"][split]
        events_n = np.array([r["events_n"] for r in rows], dtype=np.float64)
        range_n = np.array([r["range_meter_n"] for r in rows], dtype=np.float64)
        events_dur = np.array([r["events_t_max_sec"] - r["events_t_min_sec"] for r in rows], dtype=np.float64)
        ts_dur = np.array([r["timestamps_t_max_sec"] - r["timestamps_t_min_sec"] for r in rows], dtype=np.float64)

        fig = plt.figure(figsize=(12, 8))
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.hist(np.log10(np.maximum(events_n, 1.0)), bins=20)
        ax1.set_title(f"{split} log10(events_n)")
        ax1.set_xlabel("log10(count)")
        ax1.set_ylabel("freq")

        ax2 = fig.add_subplot(2, 2, 2)
        ax2.hist(range_n, bins=20)
        ax2.set_title(f"{split} range_meter_n")
        ax2.set_xlabel("count")
        ax2.set_ylabel("freq")

        ax3 = fig.add_subplot(2, 2, 3)
        ax3.scatter(ts_dur, events_dur, s=18, alpha=0.8)
        ax3.set_title(f"{split} duration relation")
        ax3.set_xlabel("timestamps duration (s)")
        ax3.set_ylabel("events duration (s)")

        ax4 = fig.add_subplot(2, 2, 4)
        nan_mat = np.array([r["nan_cols_traj"] for r in rows], dtype=np.float64)
        ax4.imshow(nan_mat, aspect="auto", interpolation="nearest")
        ax4.set_title(f"{split} traj NaN heatmap (seq x dim)")
        ax4.set_xlabel("traj dim")
        ax4.set_ylabel("sequence index")

        fig.tight_layout()
        fig.savefig(output_dir / f"{split}_eda_overview.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("elope_dataset"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eda/report.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/eda/report.csv"))
    parser.add_argument("--plot-dir", type=Path, default=Path("outputs/eda/plots"))
    args = parser.parse_args()

    report = build_report(args.dataset_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    dump_csv(report, args.output_csv)
    try:
        dump_plots(report, args.plot_dir)
    except Exception as exc:
        print(f"warning: failed to create EDA plots: {exc}", file=sys.stderr)
    print(json.dumps(report["splits"], ensure_ascii=False, indent=2))
    print(f"json={args.output_json}")
    print(f"csv={args.output_csv}")
    print(f"plots={args.plot_dir}")


if __name__ == "__main__":
    main()
