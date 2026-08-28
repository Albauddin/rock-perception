from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT / "evaluation/real/metrics/real_rocks.csv"
OUTPUT_DIR = ROOT / "evaluation/real/figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Experimental ordering
# ============================================================

MODEL_ORDER = [
    "hpr20_i1024",
    "hpr40_i2048",
    "hpr80_i2048",
]

MODEL_LABELS = {
    "hpr20_i1024": "HPR 20 / 1024",
    "hpr40_i2048": "HPR 40 / 2048",
    "hpr80_i2048": "HPR 80 / 2048",
}

# Marker shape identifies the model in dumbbell plots.
MODEL_MARKERS = {
    "hpr20_i1024": "o",   # circle
    "hpr40_i2048": "s",   # square
    "hpr80_i2048": "D",   # diamond
}

# Model colors for bar plots.
MODEL_COLORS = {
    "hpr20_i1024": "tab:blue",
    "hpr40_i2048": "tab:orange",
    "hpr80_i2048": "tab:green",
}


# ============================================================
# Rock ordering / display labels
# ============================================================

ROCK_ORDER = [
    "IK",
    "IT",
    "PL",
]

ROCK_LABELS = {
    "IK": "IK01",
    "IT": "IT02",
    "PL": "PL03",
}


# ============================================================
# Partial / completed encoding
# ============================================================

PARTIAL_COLOR = "#E3A018"      # amber
COMPLETED_COLOR = "#2E8B57"    # green
CONNECTOR_COLOR = "0.60"       # neutral gray


# ============================================================
# Figure parameters
# ============================================================

TITLE_SIZE = 18
LABEL_SIZE = 18
TICK_SIZE = 12
LEGEND_SIZE = 14

MARKER_SIZE = 80
LINE_WIDTH = 2.0


# ============================================================
# Utility functions
# ============================================================

def save_figure(fig, filename):
    """
    Save a figure as both PNG and PDF.
    """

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

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

    plt.close(fig)


def prepare_dataframe():
    """
    Load and verify the real-rock aggregate metrics.
    """

    df = pd.read_csv(INPUT_CSV)

    print(f"Loaded: {INPUT_CSV}")
    print(f"Rows: {len(df)}")
    print()

    required_columns = [
        "rock",
        "model",

        "mean_partial_centroid_error_mm",
        "mean_completed_centroid_error_mm",
        "centroid_improvement_percent",
        "centroid_repeatability_mm",

        "mean_partial_extent_error_percent",
        "mean_completed_extent_error_percent",
        "extent_improvement_percent",
        "extent_repeatability_percent",

        "mean_partial_chamfer_mm",
        "mean_completed_chamfer_mm",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise RuntimeError(
            "Missing required columns in real_rocks.csv:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing_columns
            )
        )

    # Keep only the three selected rocks and models.
    df = df[
        df["rock"].isin(ROCK_ORDER)
        & df["model"].isin(MODEL_ORDER)
    ].copy()

    expected_rows = len(ROCK_ORDER) * len(MODEL_ORDER)

    if len(df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rock/model rows, "
            f"found {len(df)}."
        )

    return df


def get_value(df, rock, model, column):
    """
    Retrieve one scalar metric for a specific rock/model pair.
    """

    row = df[
        (df["rock"] == rock)
        & (df["model"] == model)
    ]

    if len(row) != 1:
        raise RuntimeError(
            f"Expected exactly one row for "
            f"{rock} / {model}, found {len(row)}."
        )

    return float(row.iloc[0][column])


# ============================================================
# Dumbbell plot
#
# Used for:
#   01 centroid error
#   03 extent error
#   04 Chamfer
#
# Encoding:
#   marker shape = model
#   amber        = partial
#   green        = completed
# ============================================================

def plot_dumbbell(
    df,
    partial_column,
    completed_column,
    ylabel,
    title,
    filename,
):
    x = np.arange(len(ROCK_ORDER))

    model_offsets = {
        "hpr20_i1024": -0.14,
        "hpr40_i2048": 0.00,
        "hpr80_i2048": 0.14,
    }

    # Two actual columns:
    # left  = plot
    # right = legends
    fig, (ax, legend_ax) = plt.subplots(
        1,
        2,
        figsize=(11.5, 5.8),
        gridspec_kw={
            "width_ratios": [4.8, 1.35],
            "wspace": 0.04,
        },
    )

    all_values = []

    for model in MODEL_ORDER:
        marker = MODEL_MARKERS[model]

        partial_values = [
            get_value(df, rock, model, partial_column)
            for rock in ROCK_ORDER
        ]

        completed_values = [
            get_value(df, rock, model, completed_column)
            for rock in ROCK_ORDER
        ]

        all_values.extend(partial_values)
        all_values.extend(completed_values)

        x_positions = x + model_offsets[model]

        # Neutral connector between partial and completed.
        for xp, partial, completed in zip(
            x_positions,
            partial_values,
            completed_values,
        ):
            ax.plot(
                [xp, xp],
                [partial, completed],
                color=CONNECTOR_COLOR,
                linewidth=LINE_WIDTH,
                zorder=1,
            )

        # Partial = amber
        ax.scatter(
            x_positions,
            partial_values,
            marker=marker,
            s=MARKER_SIZE,
            color=PARTIAL_COLOR,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )

        # Completed = green
        ax.scatter(
            x_positions,
            completed_values,
            marker=marker,
            s=MARKER_SIZE,
            color=COMPLETED_COLOR,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )

    # --------------------------------------------------------
    # Y-axis limits
    # --------------------------------------------------------

    value_min = min(all_values)
    value_max = max(all_values)

    value_range = value_max - value_min
    if value_range == 0:
        value_range = 1.0

    padding = value_range * 0.10

    ax.set_ylim(
        value_min - padding,
        value_max + padding,
    )

    # --------------------------------------------------------
    # Main plot formatting
    # --------------------------------------------------------

    ax.set_xlabel("Rock Specimen", fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.set_title(title, fontsize=TITLE_SIZE)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [ROCK_LABELS[rock] for rock in ROCK_ORDER],
        fontsize=TICK_SIZE,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_SIZE,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    # Normal category margins.
    ax.set_xlim(
        -0.40,
        len(ROCK_ORDER) - 0.60,
    )

    # --------------------------------------------------------
    # Dedicated legend column
    # --------------------------------------------------------

    legend_ax.axis("off")

    model_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model],
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            color="black",
            markersize=8,
            label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]

    model_legend = legend_ax.legend(
        handles=model_handles,
        title="Model",
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        fontsize=LEGEND_SIZE,
        title_fontsize=LEGEND_SIZE + 1,
        frameon=True,
        borderaxespad=0.0,
    )

    legend_ax.add_artist(model_legend)

    cloud_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=PARTIAL_COLOR,
            markeredgecolor="black",
            color="none",
            markersize=8,
            label="Partial",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=COMPLETED_COLOR,
            markeredgecolor="black",
            color="none",
            markersize=8,
            label="Completed",
        ),
    ]

    legend_ax.legend(
        handles=cloud_handles,
        title="Cloud Type",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.58),
        fontsize=LEGEND_SIZE,
        title_fontsize=LEGEND_SIZE + 1,
        frameon=True,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.13,
        top=0.90,
    )

    save_figure(fig, filename)




# ============================================================
# Grouped bar plot
#
# Used for:
#   02 centroid improvement
#   05 centroid repeatability
#   06 extent repeatability
#
# Encoding:
#   color = model
# ============================================================

def plot_model_bars(
    df,
    column,
    ylabel,
    title,
    filename,
    zero_line=False,
    focus_range=False,
):
    x = np.arange(len(ROCK_ORDER))

    width = 0.24

    fig, ax = plt.subplots(
        figsize=(12.0, 5.8)
    )

    all_values = []

    for model_index, model in enumerate(MODEL_ORDER):

        values = [
            get_value(
                df,
                rock,
                model,
                column,
            )
            for rock in ROCK_ORDER
        ]

        all_values.extend(values)

        offset = (
            model_index
            - (len(MODEL_ORDER) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            values,
            width=width,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )

    # ========================================================
    # Optional focused y-axis
    # ========================================================

    if focus_range:

        minimum = min(all_values)
        maximum = max(all_values)

        value_range = maximum - minimum

        if value_range == 0:
            value_range = 1.0

        padding = value_range * 0.20

        ax.set_ylim(
            minimum - padding,
            maximum + padding,
        )

    # ========================================================
    # Optional zero reference
    # ========================================================

    if zero_line:

        ax.axhline(
            0.0,
            color="black",
            linewidth=1.0,
            alpha=0.7,
        )

    # ========================================================
    # Axes / formatting
    # ========================================================

    ax.set_xlabel(
        "Rock Specimen",
        fontsize=LABEL_SIZE,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=LABEL_SIZE,
    )

    ax.set_title(
        title,
        fontsize=TITLE_SIZE,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            ROCK_LABELS[rock]
            for rock in ROCK_ORDER
        ],
        fontsize=TICK_SIZE,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_SIZE,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    # Dedicated right-side legend.
    ax.legend(
        title="Model",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        fontsize=LEGEND_SIZE,
        title_fontsize=LEGEND_SIZE + 1,
        borderaxespad=0.0,
        frameon=True,
    )

    fig.subplots_adjust(
        right=0.77,
        left=0.09,
        bottom=0.13,
        top=0.90,
    )

    save_figure(
        fig,
        filename,
    )


# ============================================================
# Main
# ============================================================

def main():

    df = prepare_dataframe()

    # --------------------------------------------------------
    # Figure 01
    # Partial vs completed centroid error
    # --------------------------------------------------------

    plot_dumbbell(
        df=df,
        partial_column="mean_partial_centroid_error_mm",
        completed_column="mean_completed_centroid_error_mm",
        ylabel="Centroid Error [mm]",
        title="Real-World Centroid Error",
        filename="01_centroid_error_partial_vs_completed",
    )

    # --------------------------------------------------------
    # Figure 02
    # Centroid improvement
    # --------------------------------------------------------

    plot_model_bars(
        df=df,
        column="centroid_improvement_percent",
        ylabel="Centroid Improvement [%]",
        title="Real-World Centroid Improvement",
        filename="02_centroid_improvement",
        zero_line=True,
        focus_range=False,
    )

    # --------------------------------------------------------
    # Figure 03
    # Partial vs completed extent error
    # --------------------------------------------------------

    plot_dumbbell(
        df=df,
        partial_column="mean_partial_extent_error_percent",
        completed_column="mean_completed_extent_error_percent",
        ylabel="Mean Extent Error [%]",
        title="Real-World Extent Error",
        filename="03_extent_error_partial_vs_completed",
    )

    # --------------------------------------------------------
    # Figure 04
    # Partial vs completed Chamfer
    # --------------------------------------------------------

    plot_dumbbell(
        df=df,
        partial_column="mean_partial_chamfer_mm",
        completed_column="mean_completed_chamfer_mm",
        ylabel="Chamfer Distance [mm]",
        title="Real-World Chamfer Distance",
        filename="04_chamfer_partial_vs_completed",
    )

    # --------------------------------------------------------
    # Figure 05
    # Centroid repeatability
    #
    # Focused axis used because values are close together.
    # --------------------------------------------------------

    plot_model_bars(
        df=df,
        column="centroid_repeatability_mm",
        ylabel="Centroid Repeatability [mm]",
        title="Real-World Centroid Repeatability",
        filename="05_centroid_repeatability",
        zero_line=False,
        focus_range=True,
    )

    # --------------------------------------------------------
    # Figure 06
    # Extent repeatability
    # --------------------------------------------------------

    plot_model_bars(
        df=df,
        column="extent_repeatability_percent",
        ylabel="Extent Repeatability [%]",
        title="Real-World Extent Repeatability",
        filename="06_extent_repeatability",
        zero_line=False,
        focus_range=False,
    )

    print()
    print("Real-world evaluation figures generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()