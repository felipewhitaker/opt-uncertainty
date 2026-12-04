from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseHourlySampler(ABC):
    def __init__(
        self,
        df: pd.DataFrame,
        timestamp_column: str = "vertex",
    ) -> None:
        self.df = df.copy()
        self.timestamp_column = timestamp_column

    @classmethod
    def from_halfhourly(
        cls,
        df: pd.DataFrame,
        timestamp_column: str = "vertex",
        aggregation: dict[str, str] | None = None,
        **kwargs,
    ):
        if aggregation is None:
            numeric_columns = (
                df.select_dtypes(include="number")
                .columns
                .difference([timestamp_column])
            )

            aggregation = {
                column: "sum"
                for column in numeric_columns
            }

        resampled = (
            df.set_index(timestamp_column)
            .resample("1h")
            .agg(aggregation)
            .reset_index()
        )

        return cls(
            resampled,
            timestamp_column=timestamp_column,
            **kwargs
        )

    def _prepare(self) -> pd.DataFrame:
        df = self.df.copy()

        df[self.timestamp_column] = pd.to_datetime(
            df[self.timestamp_column]
        )

        invalid = (
            (df[self.timestamp_column].dt.minute != 0)
            | (df[self.timestamp_column].dt.second != 0)
            | (df[self.timestamp_column].dt.microsecond != 0)
        )

        if invalid.any():
            raise ValueError(
                "Expected hourly data. Found timestamps that are not aligned to the hour."
            )

        counts = (
            df.groupby(self.timestamp_column)
            .size()
        )

        if (counts > 1).any():
            raise ValueError(
                "Multiple observations found for the same timestamp. "
                "Data must already be hourly."
            )

        df["weekday"] = df[self.timestamp_column].dt.day_of_week
        df["hour"] = df[self.timestamp_column].dt.hour

        return df

    @abstractmethod
    def fit(self) -> None:
        pass

    @abstractmethod
    def _sample_one(
        self,
        weekday: int,
        hour: int,
        rng: np.random.Generator,
    ) -> dict:
        pass

    def sample(
        self,
        start_weekday: int,
        periods: int,
        scenarios: int,
        random_state: int | None = None,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(random_state)

        rows = []

        for scenario in range(scenarios):
            for step in range(periods):
                day_offset = step // 24
                hour = step % 24

                weekday = (start_weekday + day_offset) % 7

                rows.append(
                    {
                        "scenario": scenario,
                        "step": step,
                        **self._sample_one(
                            weekday=weekday,
                            hour=hour,
                            rng=rng,
                        ),
                    }
                )

        return pd.DataFrame(rows)