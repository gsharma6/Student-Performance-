# main.py

"""
Entry point script for the Student Performance ML project.

Run this in your Codespace:
    python main.py
"""

from src.data_loader import StudentPerformanceDataLoader
from src.visualization import StudentPerformanceVisualizer
from src.models import StudentPerformanceRegressor


def main() -> None:
    # 1. Load data
    loader = StudentPerformanceDataLoader("data/student_performance.csv")
    df = loader.load()
    print("Loaded dataset with shape:", df.shape)

    # 2. Basic column setup
    numeric_cols = [
        "Hours Studied",
        "Previous Scores",
        "Sleep Hours",
        "Sample Question Papers Practiced",
        "Performance Index",
    ]
    target_col = "Performance Index"

    # 3. EDA & figures
    viz = StudentPerformanceVisualizer(output_dir="figures")
    viz.plot_histograms(df, numeric_cols=numeric_cols)
    viz.plot_extracurricular_bar(df)
    viz.plot_scatter_vs_target(
        df,
        numeric_cols=numeric_cols,
        target_col=target_col,
    )
    viz.plot_correlation_heatmap(df, numeric_cols=numeric_cols)

    # 4. Build, train, and evaluate models
    reg = StudentPerformanceRegressor(test_size=0.2, random_state=42)
    reg.split_data(df)
    reg.build_models()
    lin_results, rf_results = reg.train_and_evaluate()

    print("\n=== Summary of Test Metrics ===")
    print(
        f"Linear Regression -> MAE: {lin_results.mae:.3f}, "
        f"RMSE: {lin_results.rmse:.3f}, R^2: {lin_results.r2:.3f}"
    )
    print(
        f"Random Forest     -> MAE: {rf_results.mae:.3f}, "
        f"RMSE: {rf_results.rmse:.3f}, R^2: {rf_results.r2:.3f}"
    )

    # 5. Predictions and plots for report
    y_test, y_pred_lin, y_pred_rf = reg.get_test_data()
    viz.plot_predictions(
        y_true=y_test,
        y_pred=y_pred_lin,
        title="Linear Regression: Predicted vs Actual Performance Index",
        filename="pred_vs_actual_linear_regression.png",
    )
    viz.plot_predictions(
        y_true=y_test,
        y_pred=y_pred_rf,
        title="Random Forest: Predicted vs Actual Performance Index",
        filename="pred_vs_actual_random_forest.png",
    )

    # 6. Feature importance plot for Random Forest
    feature_names, importances = reg.get_rf_feature_importance()
    viz.plot_feature_importance(feature_names, importances)

    print("\nAll figures were saved to the 'figures/' directory.")


if __name__ == "__main__":
    main()
