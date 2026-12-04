from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseHourlySampler


class ConditionalCurtailmentSampler(BaseHourlySampler):
    def __init__(
        self,
        df: pd.DataFrame,
        gross_column: str = "gross_generation",
        curtailment_column: str = "curtailment",
        generation_column: str = "generation",
        timestamp_column: str = "vertex",
        n_bins: int = 10,
    ) -> None:
        super().__init__(
            df=df,
            timestamp_column=timestamp_column,
        )

        self.gross_column = gross_column
        self.curtailment_column = curtailment_column
        self.generation_column = generation_column
        self.n_bins = n_bins

        self.gross_distributions: dict[
            tuple[int, int],
            np.ndarray,
        ] = {}

        self.curtailment_distributions: dict[
            tuple[int, int, int],
            np.ndarray,
        ] = {}

        self.bin_edges: np.ndarray | None = None

    def fit(self) -> None:
        df = self._prepare()

        df = df.dropna(
            subset=[
                self.gross_column,
                self.curtailment_column,
            ]
        )

        self.gross_distributions = {
            (weekday, hour): group[
                self.gross_column
            ].to_numpy()
            for (weekday, hour), group in df.groupby(
                ["weekday", "hour"]
            )
        }

        _, edges = pd.qcut(
            df[self.gross_column],
            q=self.n_bins,
            duplicates="drop",
            retbins=True,
        )

        self.bin_edges = edges

        df["gross_bin"] = np.clip(
            np.digitize(
                df[self.gross_column],
                edges[1:-1],
                right=True,
            ),
            0,
            len(edges) - 2,
        )

        self.curtailment_distributions = {
            (weekday, hour, gross_bin): group[
                self.curtailment_column
            ].to_numpy()
            for (
                weekday,
                hour,
                gross_bin,
            ), group in df.groupby(
                [
                    "weekday",
                    "hour",
                    "gross_bin",
                ]
            )
        }

    def _gross_bin(
        self,
        gross: float,
    ) -> int:
        if self.bin_edges is None:
            raise RuntimeError(
                "fit() must be called first"
            )

        return int(
            np.clip(
                np.digitize(
                    gross,
                    self.bin_edges[1:-1],
                    right=True,
                ),
                0,
                len(self.bin_edges) - 2,
            )
        )

    def _sample_one(
        self,
        weekday: int,
        hour: int,
        rng: np.random.Generator,
    ) -> dict:
        gross_values = self.gross_distributions.get(
            (weekday, hour)
        )

        if gross_values is None:
            return {
                self.gross_column: np.nan,
                self.curtailment_column: np.nan,
                self.generation_column: np.nan,
            }

        gross = float(
            rng.choice(gross_values)
        )

        gross_bin = self._gross_bin(gross)

        curtailment_values = (
            self.curtailment_distributions.get(
                (
                    weekday,
                    hour,
                    gross_bin,
                )
            )
        )

        if (
            curtailment_values is None
            or len(curtailment_values) == 0
        ):
            curtailment = 0.0
        else:
            curtailment = float(
                rng.choice(curtailment_values)
            )

        curtailment = float(
            np.clip(
                curtailment,
                0.0,
                gross,
            )
        )

        return {
            self.gross_column: gross,
            self.curtailment_column: curtailment,
            self.generation_column: gross - curtailment,
        }