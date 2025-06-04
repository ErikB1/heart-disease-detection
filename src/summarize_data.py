from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.data_preparation import DF


def print_basic_summaries(df: pd.DataFrame) -> None:
    """
    Print head, class balance, and summary statistics.
    """
    print("=== First 5 Rows ===")
    print(df.head(), "\n")
    print("=== Class Balance ===")
    print(df["target"].value_counts(), "\n")
    print("=== Summary Statistics ===")
    print(df.describe(), "\n")


def plot_and_save_correlation_matrix(
        df: pd.DataFrame, out_path: Optional[Path] = None
) -> None:
    """
    Plot a correlation heatmap using matplotlib (no seaborn).
    Saves to `out_path` if provided, else shows the plot.
    """
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(corr, cmap="coolwarm")
    fig.colorbar(cax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    plt.title("Feature Correlation Matrix", pad=20)

    if out_path:
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved correlation heatmap to {out_path}")
    else:
        plt.show()


def summarize_data(save_fig_dir: Optional[str] = None) -> None:
    """
    Load raw data, preprocess, print basic stats, and save a correlation heatmap.
    """
    print_basic_summaries(DF)

    if save_fig_dir:
        fig_path = Path(save_fig_dir) / "correlation_matrix.png"
        plot_and_save_correlation_matrix(DF, fig_path)
    else:
        plot_and_save_correlation_matrix(DF, None)


if __name__ == "__main__":
    # Example usage: python -m src.summarize_data --save_fig_dir=../figures
    import argparse

    parser = argparse.ArgumentParser(description="Summarize heart disease dataset.")
    parser.add_argument(
        "--save_fig_dir",
        dest="save_fig_dir",
        default=None,
        help="Directory to save correlation heatmap (optional).",
    )
    args = parser.parse_args()

    if args.save_fig_dir:
        Path(args.save_fig_dir).mkdir(parents=True, exist_ok=True)
    summarize_data(save_fig_dir=args.save_fig_dir)
