"""Small data/config context replacing SemBench's multi-system runner base."""
from pathlib import Path

import pandas as pd


class QueryContext:
    def __init__(self, files_dir: Path, scenario: str, scale_factor: int, cadenza_config):
        self.data_path = Path(files_dir) / scenario / "data" / f"sf_{scale_factor}"
        self.cadenza_config = cadenza_config
        self.policy = "approximate"
        self.ranking = "map"

    def load_data(self, filename: str, **kwargs) -> pd.DataFrame:
        path = self.data_path / filename
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        return pd.read_csv(path, **kwargs)

    def _get_empty_results_dataframe(self, query_id: int) -> pd.DataFrame:
        # Preserve the source GenericLotusRunner's empty-result schemas.
        if query_id == 1:
            return pd.DataFrame(columns=["reviewId", "movieId", "reviewText"])
        if query_id == 5:
            return pd.DataFrame(columns=[
                "id", "reviewId_left", "reviewText_left", "reviewId_right", "reviewText_right",
            ])
        return pd.DataFrame()
