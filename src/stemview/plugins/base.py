"""Plugin interface: analysis results -> layers, overlay primitives, info tables (docs/protocol-v1.md).

A plugin class has a ``type`` name, an ``Options`` pydantic model (validated from the ``[[plugin]]`` table with
the config file's directory as base, so ``Ref`` / ``PathStr`` fields arrive resolved) and is constructed as
``cls(options, ctx)``. Every method has a do-nothing default in :class:`PluginBase`; override what you need.
Methods run on server threads and must not modify shared state after construction (``point`` / ``region`` are
called concurrently).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from ..core.calibration import Calibration
from ..layers import Layer


class PluginOptions(BaseModel):
    """Base for plugin option models: unknown keys are errors, values are immutable."""
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class PluginContext:
    id: str                                   # plugin id within the dataset ([[plugin]] id, default: type)
    shape: tuple[int, int]                    # dataset grid (ny, nx)
    sig_shape: tuple[int, int]                # frame-0 detector (sy, sx)
    calib: Calibration
    where: Callable[[str], str]               # where("field") -> "file.toml: plugin[0].field" for messages


@runtime_checkable
class Plugin(Protocol):
    type: ClassVar[str]
    Options: ClassVar[type[PluginOptions]]
    ctx: PluginContext                        # kept by PluginBase.__init__; ctx.id names the plugin in meta

    def layers(self) -> dict[str, Layer]: ...
    def overlay_groups(self) -> list[dict]: ...
    def static_overlay(self) -> list[dict]: ...
    def point(self, gy: int, gx: int) -> dict | None: ...
    def region(self, gy0: int, gy1: int, gx0: int, gx1: int) -> dict | None: ...
    def detectors(self) -> list[dict]: ...


class PluginBase:
    type: ClassVar[str] = ""
    Options: ClassVar[type[PluginOptions]] = PluginOptions

    def __init__(self, options: PluginOptions, ctx: PluginContext):
        self.options, self.ctx = options, ctx

    def layers(self) -> dict[str, Layer]:
        """Real-space maps on the dataset grid: layer id -> Layer (ids must not clash with other layers)."""
        return {}

    def overlay_groups(self) -> list[dict]:
        """Every overlay group this plugin may emit, with its default visibility: [{"id", "visible"}]."""
        return []

    def static_overlay(self) -> list[dict]:
        """Primitives that do not depend on the scan position (stemview.overlay builders)."""
        return []

    def point(self, gy: int, gx: int) -> dict | None:
        """Result {"prims", "tables"} at one grid pixel (stemview.overlay.result), or None."""
        return None

    def region(self, gy0: int, gy1: int, gx0: int, gx1: int) -> dict | None:
        """Result for the grid rectangle [gy0, gy1) x [gx0, gx1) (more than one pixel), or None."""
        return None

    def detectors(self) -> list[dict]:
        """Virtual-detector presets: [{"name", "det": {"kind": ..., ...}}] in detector px."""
        return []
