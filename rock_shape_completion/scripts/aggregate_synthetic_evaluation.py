#!/usr/bin/env python3

import csv
import re
from pathlib import Path


def find_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def extract_configuration(experiment_name: str):
    """
    Expected example:
        PCN_hpr20_i512_o1024
    """
    hpr_match = re.search(r"hpr(\d+)", experiment_name)
    input_match = re.search(r"_i(\d+)_", experiment_name)
    output_match = re.search(r"_o(\d+)", experiment_name)

    if not hpr_match:
        raise ValueError(
            f"Could not extract HPR from experiment name: "
            f"{experiment_name}"
        )

    if not input_match:
        raise ValueError(
            f"Could not extract input points from experiment name: "
            f"{experiment_name}"
        )

    if not output_match:
        raise ValueError(
            f"Could not extract output points from experiment name: "
            f"{experiment_name}"
        )

    return (
        int(hpr_match.group(1)),
        int(input_match.group(1)),
        int(output_match.group(1)),
    )


def read_summary(path: Path):
    with path.open("r", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected exactly one row in {path}, "
            f"found {len(rows)}"
        )

    return rows[0]


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def main():
    project_root = find_project_root()

    evaluation_root = (
        project_root
        / "evaluation"
        / "synthetic"
    )

    summary_files = sorted(
        evaluation_root.glob("*/summary.csv")
    )

    if not summary_files:
        raise RuntimeError(
            f"No summary.csv files found under:\n"
            f"{evaluation_root}"
        )

    rows = []

    for summary_path in summary_files:
        summary = read_summary(summary_path)

        experiment_name = summary["experiment_name"]

        hpr, input_points, output_points = (
            extract_configuration(experiment_name)
        )

        row = {
            "hpr": hpr,
            "input_points": input_points,
            "output_points": output_points,
            "experiment_name": experiment_name,

            "num_samples": int(summary["num_samples"]),
            "num_rocks": int(summary["num_rocks"]),

            "mean_chamfer_l2": to_float(
                summary["mean_chamfer_l2"]
            ),

            "std_chamfer_l2": to_float(
                summary["std_chamfer_l2"]
            ),

            "mean_visible_centroid_error": to_float(
                summary["mean_visible_centroid_error"]
            ),

            "mean_predicted_centroid_error": to_float(
                summary["mean_predicted_centroid_error"]
            ),

            "centroid_improvement_percent": to_float(
                summary["centroid_improvement_percent"]
            ),

            "samples_improved_percent": to_float(
                summary["samples_improved_percent"]
            ),

            "mean_extent_error_x_percent": to_float(
                summary["mean_extent_error_x_percent"]
            ),

            "mean_extent_error_y_percent": to_float(
                summary["mean_extent_error_y_percent"]
            ),

            "mean_extent_error_z_percent": to_float(
                summary["mean_extent_error_z_percent"]
            ),

            "mean_extent_error_percent": to_float(
                summary["mean_extent_error_percent"]
            ),

            "mean_centroid_repeatability_std": to_float(
                summary["mean_centroid_repeatability_std"]
            ),

            "mean_extent_repeatability_std_percent": to_float(
                summary[
                    "mean_extent_repeatability_std_percent"
                ]
            ),
        }

        rows.append(row)

    rows.sort(
        key=lambda row: (
            row["hpr"],
            row["input_points"],
        )
    )

    output_path = (
        evaluation_root
        / "synthetic_summary_all_models.csv"
    )

    with output_path.open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 125)
    print("SYNTHETIC EVALUATION — ALL MODELS")
    print("=" * 125)

    header = (
        f"{'HPR':>5} "
        f"{'Input':>7} "
        f"{'Samples':>8} "
        f"{'Chamfer':>10} "
        f"{'Cent.Err':>10} "
        f"{'Improve':>10} "
        f"{'Views Imp.':>11} "
        f"{'Extent':>9} "
        f"{'Cent.Rep':>10} "
        f"{'Ext.Rep':>9}"
    )

    print(header)
    print("-" * 125)

    for row in rows:
        print(
            f"{row['hpr']:>5d} "
            f"{row['input_points']:>7d} "
            f"{row['num_samples']:>8d} "
            f"{row['mean_chamfer_l2']:>10.6f} "
            f"{row['mean_predicted_centroid_error']:>10.6f} "
            f"{row['centroid_improvement_percent']:>+9.2f}% "
            f"{row['samples_improved_percent']:>10.2f}% "
            f"{row['mean_extent_error_percent']:>8.2f}% "
            f"{row['mean_centroid_repeatability_std']:>10.6f} "
            f"{row['mean_extent_repeatability_std_percent']:>8.2f}%"
        )

    print("=" * 125)

    best_chamfer = min(
        rows,
        key=lambda row: row["mean_chamfer_l2"],
    )

    best_centroid = min(
        rows,
        key=lambda row: row[
            "mean_predicted_centroid_error"
        ],
    )

    best_centroid_improvement = max(
        rows,
        key=lambda row: row[
            "centroid_improvement_percent"
        ],
    )

    best_extent = min(
        rows,
        key=lambda row: row[
            "mean_extent_error_percent"
        ],
    )

    best_centroid_repeatability = min(
        rows,
        key=lambda row: row[
            "mean_centroid_repeatability_std"
        ],
    )

    best_extent_repeatability = min(
        rows,
        key=lambda row: row[
            "mean_extent_repeatability_std_percent"
        ],
    )

    print()
    print("BEST CONFIGURATIONS")
    print("-" * 70)

    print(
        "Lowest Chamfer distance      : "
        f"{best_chamfer['experiment_name']} "
        f"({best_chamfer['mean_chamfer_l2']:.6f})"
    )

    print(
        "Lowest centroid error        : "
        f"{best_centroid['experiment_name']} "
        f"({best_centroid['mean_predicted_centroid_error']:.6f})"
    )

    print(
        "Highest centroid improvement : "
        f"{best_centroid_improvement['experiment_name']} "
        f"({best_centroid_improvement['centroid_improvement_percent']:+.2f}%)"
    )

    print(
        "Lowest extent error          : "
        f"{best_extent['experiment_name']} "
        f"({best_extent['mean_extent_error_percent']:.2f}%)"
    )

    print(
        "Best centroid repeatability  : "
        f"{best_centroid_repeatability['experiment_name']} "
        f"({best_centroid_repeatability['mean_centroid_repeatability_std']:.6f})"
    )

    print(
        "Best extent repeatability    : "
        f"{best_extent_repeatability['experiment_name']} "
        f"({best_extent_repeatability['mean_extent_repeatability_std_percent']:.2f}%)"
    )

    print()
    print(f"Saved master CSV:")
    print(f"  {output_path}")
    print()


if __name__ == "__main__":
    main()
