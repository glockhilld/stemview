"""Analysis plugins, found by type name through the ``stemview.plugins`` entry-point group.

The entry point names a plugin class (see :mod:`stemview.plugins.base`).
"""
from __future__ import annotations

from importlib.metadata import entry_points

from .base import Plugin, PluginBase, PluginContext, PluginOptions

GROUP = "stemview.plugins"
METHODS = ("layers", "overlay_groups", "static_overlay", "point", "region", "detectors")

__all__ = ["GROUP", "Plugin", "PluginBase", "PluginContext", "PluginOptions", "available_plugins", "plugin_class"]


def _eps():
    return {ep.name: ep for ep in entry_points(group=GROUP)}


def available_plugins() -> list[str]:
    return sorted(_eps())


def plugin_class(kind: str) -> type:
    """The plugin class registered as `kind`. ValueError for an unknown type, TypeError for an entry point that
    does not name a plugin class; whatever importing the plugin's module raises passes through."""
    eps = _eps()
    if kind not in eps:
        raise ValueError(f"unknown plugin type {kind!r} (installed: {', '.join(sorted(eps)) or 'none'})")
    cls = eps[kind].load()
    if not (isinstance(cls, type) and isinstance(getattr(cls, "Options", None), type)
            and issubclass(cls.Options, PluginOptions)):
        raise TypeError(f"plugin {kind!r}: entry point must name a plugin class with an Options model")
    missing = [m for m in METHODS if not callable(getattr(cls, m, None))]
    if missing:
        raise TypeError(f"plugin {kind!r}: {cls.__name__} lacks {', '.join(missing)} "
                        "(subclass stemview.plugins.PluginBase)")
    return cls
