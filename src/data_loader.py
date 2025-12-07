# src/data_loader.py

import pandas as pd
from pathlib import Path


class StudentPerformanceDataLoader:
    """
    Loads the Student Performance (Multiple Linear Regression) dataset
    from a local CSV file.
    """

    def __init__(self, data_path: str = "data/student_performance.csv") -> None:
        self.data_path = Path(data_path)

    def load(self) -> pd.DataFrame:
        """
        Load the dataset into a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            The loaded student performance dataset.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Make sure you've downloaded the Kaggle CSV and placed it here."
            )

        df = pd.read_csv(self.data_path)
        expected_cols = {
            "Hours Studied",
            "Previous Scores",
            "Extracurricular Activities",
            "Sleep Hours",
            "Sample Question Papers Practiced",
            "Performance Index",
        }

        missing = expected_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Dataset is missing expected columns: {missing}. "
                f"Found columns: {list(df.columns)}"
            )

        return df
