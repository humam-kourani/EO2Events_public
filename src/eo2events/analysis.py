"""Describe variants, supporting cases and the follow-up available after entries."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import EventLog
from .patterns import VariantIndex, family_table, index_variants, state_roles
from .timing import duration_distribution, fixed_horizon, next_change_episodes


@dataclass(frozen=True)
class Analysis:
    log: EventLog
    index: VariantIndex
    episodes: dict[str, np.ndarray]

    @property
    def variants(self) -> pd.DataFrame:
        """Exact sequences, shape, family and support, with constant cases included."""
        return self.index.table

    @property
    def recurrent(self) -> np.ndarray:
        """Recurrent case membership in cube row order."""
        return self.index.case_family >= 3

    def cases(self, variant_id: int) -> np.ndarray:
        """Get the IDs of all cases supporting one exact variant."""
        if variant_id not in self.variants.index:
            raise KeyError(variant_id)
        return self.log.cube.case_ids[self.index.inverse == variant_id]

    def horizon(self, h: int, pair: tuple[int, int] | None = None) -> dict:
        """Outcomes for noninitial entries with at least h observable intervals left."""
        mask = None
        if pair is not None:
            mask = (self.episodes["from_code"] == pair[0]) & (self.episodes["to_code"] == pair[1])
        return fixed_horizon(self.episodes, h, mask)

    def families(self):
        return family_table(self.index)

    def roles(self):
        return state_roles(self.variants, self.log.labels)

    def completed_returns(self):
        return duration_distribution(self.episodes)


def analyze(log: EventLog) -> Analysis:
    """Index the cases and measure time to the next accepted change."""
    index = index_variants(log.event_states, log.event_counts, log.labels)
    last_onset = int(log.cube.years[-1]) - log.persistence + 1
    episodes = next_change_episodes(log.event_states, log.event_years, log.event_counts, last_onset)
    return Analysis(log, index, episodes)
