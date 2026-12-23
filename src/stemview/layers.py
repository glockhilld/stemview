"""Real-space layers: 2D maps on the dataset grid, shown in the map panel of the client."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Layer:
    name: str
    group: str
    getter: object                 # callable -> 2D array on the grid (evaluated once, on first use)
    cmap: str = "gray"
    symmetric: bool = False
    unit: str = ""
    session: bool = False          # a virtual image somebody kept: may be dropped again
    range: list | None = None      # display range, for values with fixed limits (angles); None: from the values
    _cache: np.ndarray | None = field(default=None, repr=False)

    def array(self):
        if self._cache is None:
            self._cache = np.ascontiguousarray(self.getter(), dtype=np.float32)
        return self._cache

    def info(self, lid):
        return dict(id=lid, name=self.name, group=self.group, cmap=self.cmap, symmetric=self.symmetric, unit=self.unit)
