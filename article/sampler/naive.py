from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseHourlySampler


class HourlyDistributionSampler(BaseHourlySampler):
    def __init__(
        self,
        df: pd.DataFrame,
        value_column: str,
        timestamp_column: str = "vertex",
    ) -> None:
        super().__init__(
            df=df,
            timestamp_column=timestamp_column,
        )

        self.value_column = value_column

        self.distributions: dict[
            tuple[int, int],
            np.ndarray,
        ] = {}

    def fit(self) -> None:
        df = self._prepare()

        df = df.dropna(
            subset=[self.value_column]
        )

        self.distributions = {
            (weekday, hour): group[
                self.value_column
            ].to_numpy()
            for (weekday, hour), group in df.groupby(
                ["weekday", "hour"]
            )
        }

    def _sample_one(
        self,
        weekday: int,
        hour: int,
        rng: np.random.Generator,
    ) -> dict:
        values = self.distributions.get(
            (weekday, hour)
        )

        value = (
            np.nan
            if values is None
            else float(rng.choice(values))
        )

        return {
            self.value_column: value,
        }