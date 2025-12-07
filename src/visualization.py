# src/visualization.py

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class StudentPerformanceVisualizer:
    """
    Handles all exploratory data analysis (EDA) visualizations and
    figure saving for the student performance dataset.
    """

    def __init__(self, output_dir: str = "figures") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        plt.rcParams["figure.figsize"] = (8, 5)
        plt.rcParams["axes.grid"] = True

    def plot_histograms(self, df: pd.DataFrame, numeric_cols: List[str]) -> None:
        df[numeric_cols].hist(bins=20, figsize=(12, 8))
        plt.suptitle("Histograms of Numeric Features")
        plt.tight_layout()
        out_path = self.output_dir / "histograms_numeric.png"
        plt.savefig(out_path)
        plt.close()

    def plot_extracurricular_bar(self, df: pd.DataFrame) -> None:
        plt.figure()
        df["Extracurricular Activities"].value_counts().plot(kind="bar")
        plt.title("Distribution of Extracurricular Activities")
        plt.xlabel("Extracurricular Activities")
        plt.ylabel("Count")
        out_path = self.output_dir / "extracurricular_distribution.png"
        plt.savefig(out_path)
        plt.close()

    def plot_scatter_vs_target(
        self, df: pd.DataFrame, numeric_cols: List[str], target_col: str
    ) -> None:
        for col in numeric_cols:
            if col == target_col:
                continue
            plt.figure()
            plt.scatter(df[col], df[target_col], alpha=0.5)
            plt.title(f"{col} vs {target_col}")
            plt.xlabel(col)
            plt.ylabel(target_col)
            out_path = self.output_dir / f"scatter_{col.replace(' ', '_')}_vs_target.png"
            plt.savefig(out_path)
            plt.close()

    def plot_correlation_heatmap(self, df: pd.DataFrame, numeric_cols: List[str]) -> None:
        plt.figure()
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap (Numeric Features)")
        out_path = self.output_dir / "correlation_heatmap.png"
        plt.savefig(out_path)
        plt.close()

    def plot_predictions(
        self,
        y_true,
        y_pred,
        title: str,
        filename: str,
    ) -> None:
        plt.figure()
        plt.scatter(y_true, y_pred, alpha=0.5)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal")
        plt.xlabel("Actual Performance Index")
        plt.ylabel("Predicted Performance Index")
        plt.title(title)
        plt.legend()
        out_path = self.output_dir / filename
        plt.savefig(out_path)
        plt.close()

    def plot_feature_importance(
        self,
        feature_names: List[str],
        importances,
        filename: str = "feature_importance_rf.png",
    ) -> None:
        sorted_idx = importances.argsort()[::-1]
        sorted_names = [feature_names[i] for i in sorted_idx]
        sorted_importances = importances[sorted_idx]

        plt.figure(figsize=(8, 5))
        sns.barplot(x=sorted_importances, y=sorted_names)
        plt.title("Random Forest Feature Importance")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        out_path = self.output_dir / filename
        plt.savefig(out_path)
        plt.close()
