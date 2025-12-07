# src/models.py

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ModelResults:
    model_name: str
    mae: float
    rmse: float
    r2: float


class StudentPerformanceRegressor:
    """
    Builds and evaluates ML models (Linear Regression and Random Forest)
    for the student performance dataset.
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state

        self.numeric_cols: List[str] = [
            "Hours Studied",
            "Previous Scores",
            "Sleep Hours",
            "Sample Question Papers Practiced",
        ]
        self.categorical_cols: List[str] = ["Extracurricular Activities"]
        self.target_col: str = "Performance Index"

        self.preprocessor: ColumnTransformer | None = None
        self.linreg_pipeline: Pipeline | None = None
        self.rf_pipeline: Pipeline | None = None

        # After fitting:
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

    # -----------------
    # Data preparation
    # -----------------
    def split_data(self, df: pd.DataFrame) -> None:
        X = df[self.numeric_cols + self.categorical_cols]
        y = df[self.target_col]

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
        ) = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        numeric_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(drop="first")

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_cols),
                ("cat", categorical_transformer, self.categorical_cols),
            ]
        )

    # -----------------
    # Model building
    # -----------------
    def build_models(self) -> None:
        if self.preprocessor is None:
            raise RuntimeError("Call split_data() before build_models().")

        self.linreg_pipeline = Pipeline(
            steps=[
                ("preprocess", self.preprocessor),
                ("regressor", LinearRegression()),
            ]
        )

        rf_regressor = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            random_state=self.random_state,
        )

        self.rf_pipeline = Pipeline(
            steps=[
                ("preprocess", self.preprocessor),
                ("regressor", rf_regressor),
            ]
        )

    # -----------------
    # Training & eval
    # -----------------
    def evaluate_pipeline(self, pipeline: Pipeline, name: str) -> ModelResults:
        if self.X_train is None or self.X_test is None:
            raise RuntimeError("Data not split. Call split_data() first.")

        # 5-fold CV on training data (R^2)
        cv_scores = cross_val_score(
            pipeline,
            self.X_train,
            self.y_train,
            cv=5,
            scoring="r2",
        )
        print(f"{name} CV R^2 scores: {cv_scores}")
        print(f"{name} CV R^2 mean : {cv_scores.mean():.3f}")

        # Fit on full training data
        pipeline.fit(self.X_train, self.y_train)

        # Evaluate on test data
        preds = pipeline.predict(self.X_test)
        mae = mean_absolute_error(self.y_test, preds)
        rmse = np.sqrt(mean_squared_error(self.y_test, preds))
        r2 = r2_score(self.y_test, preds)

        print(f"\n=== {name} Test Metrics ===")
        print(f"MAE : {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        print(f"R^2 : {r2:.3f}")

        return ModelResults(model_name=name, mae=mae, rmse=rmse, r2=r2)

    def train_and_evaluate(self) -> Tuple[ModelResults, ModelResults]:
        if self.linreg_pipeline is None or self.rf_pipeline is None:
            raise RuntimeError("Models not built. Call build_models() first.")

        linreg_results = self.evaluate_pipeline(self.linreg_pipeline, "Linear Regression")
        rf_results = self.evaluate_pipeline(self.rf_pipeline, "Random Forest")

        return linreg_results, rf_results

    # -----------------
    # Helpers for plots
    # -----------------
    def get_test_data(self) -> Tuple[pd.Series, np.ndarray, np.ndarray]:
        """
        Returns y_test, y_pred_lin, y_pred_rf for plotting.

        Returns
        -------
        tuple
            (y_test, y_pred_lin, y_pred_rf)
        """
        if self.X_test is None or self.y_test is None:
            raise RuntimeError("Data not split. Call split_data() and train models first.")
        if self.linreg_pipeline is None or self.rf_pipeline is None:
            raise RuntimeError("Models not built.")

        y_pred_lin = self.linreg_pipeline.predict(self.X_test)
        y_pred_rf = self.rf_pipeline.predict(self.X_test)
        return self.y_test, y_pred_lin, y_pred_rf

    def get_rf_feature_importance(self) -> Tuple[list, np.ndarray]:
        """
        Returns feature names and RF feature importances
        in the order used by the pipeline.
        """
        if self.preprocessor is None or self.rf_pipeline is None:
            raise RuntimeError("Random Forest not available.")

        rf = self.rf_pipeline.named_steps["regressor"]
        preprocessor = self.rf_pipeline.named_steps["preprocess"]

        # numeric features
        num_features = self.numeric_cols

        # categorical encoded feature names
        cat_transformer = preprocessor.named_transformers_["cat"]
        cat_features = list(
            cat_transformer.get_feature_names_out(self.categorical_cols)
        )

        all_features = num_features + cat_features
        importances = rf.feature_importances_
        return all_features, importances
