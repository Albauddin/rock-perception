from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
})

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT
    / "evaluation"
    / "synthetic"
    / "synthetic_summary_all_models.csv"
)

OUTPUT_DIR = (
    ROOT
    / "evaluation"
    / "synthetic"
    / "figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_dataframe():
    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "hpr",
        "input_points",
        "mean_chamfer_l2",
        "mean_predicted_centroid_error",
        "centroid_improvement_percent",
        "mean_extent_error_percent",
        "mean_centroid_repeatability_std",
        "mean_extent_repeatability_std_percent",
    ]

    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns in {INPUT_CSV}: {missing}"
        )

    expected_hpr = {20, 40, 80}
    expected_input_points = {512, 1024, 2048}

    actual_hpr = set(df["hpr"].astype(int))
    actual_input_points = set(df["input_points"].astype(int))

    if actual_hpr != expected_hpr:
        raise ValueError(
            f"Unexpected HPR values: {sorted(actual_hpr)}"
        )

    if actual_input_points != expected_input_points:
        raise ValueError(
            f"Unexpected input-point values: {sorted(actual_input_points)}"
        )

    if len(df) != 9:
        raise ValueError(
            f"Expected 9 experiment rows, found {len(df)}."
        )

    return df.sort_values(["hpr", "input_points"]).reset_index(drop=True)


def plot_metric(
    df,
    column,
    ylabel,
    filename,
    title=None,
):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for hpr in [20, 40, 80]:
        subset = (
            df[df["hpr"] == hpr]
            .sort_values("input_points")
        )

        ax.plot(
            subset["input_points"],
            subset[column],
            marker="o",
            linewidth=1.8,
            markersize=6,
            label=f"HPR {hpr}",
        )

    ax.set_xlabel("Partial Input Point Count")
    ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)

    ax.set_xticks([512, 1024, 2048])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()

    fig.tight_layout()

    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main():
    df = prepare_dataframe()

    print(f"Loaded: {INPUT_CSV}")
    print(f"Rows: {len(df)}")
    print()

    plot_metric(
        df=df,
        column="mean_chamfer_l2",
        ylabel="Chamfer Distance [normalized units]",
        filename="01_chamfer_vs_input_points",
        title="Chamfer Distance vs. Partial Input Resolution",
    )

    plot_metric(
        df=df,
        column="mean_predicted_centroid_error",
        ylabel="Centroid Error [normalized units]",
        filename="02_centroid_error_vs_input_points",
        title="Predicted Centroid Error vs. Partial Input Resolution",
    )

    plot_metric(
        df=df,
        column="centroid_improvement_percent",
        ylabel="Centroid Improvement [%]",
        filename="03_centroid_improvement_vs_input_points",
        title="Centroid Improvement vs. Partial Input Resolution",
    )

    plot_metric(
        df=df,
        column="mean_extent_error_percent",
        ylabel="Mean Extent Error [%]",
        filename="04_extent_error_vs_input_points",
        title="Mean Extent Error vs. Partial Input Resolution",
    )

    plot_metric(
        df=df,
        column="mean_centroid_repeatability_std",
        ylabel="Centroid Repeatability [normalized units]",
        filename="05_centroid_repeatability_vs_input_points",
        title="Centroid Repeatability vs. Partial Input Resolution",
    )

    plot_metric(
        df=df,
        column="mean_extent_repeatability_std_percent",
        ylabel="Extent Repeatability [%]",
        filename="06_extent_repeatability_vs_input_points",
        title="Extent Repeatability vs. Partial Input Resolution",
    )

    print()
    print(f"All figures written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
