"""Dataset configuration, format v1: one dataset per TOML file.

    schema = 1
    id = "scan1"                    # default: the file name without .toml
    name = "Scan 1"                 # default: id
    [source]                        # reader = "raw_csr" (default), poses = [...], + options of the reader
    [align]                         # scan_shifts, dp_offsets, grid (omit for a single pose)
    [calib]                         # centre, k_per_px, k_unit, ht_kv, scan_step, scan_unit, rotation_deg, flip
    [correction]                    # mask, beam_stop, mask_idx, inpaint, pacbed
    [[layer]]                       # id, name, array, cmap, group, symmetric, unit
    [[plugin]]                      # type (an installed plugin), id (default: type), + the plugin's options,
                                    # e.g. type = "spot_strain": spotfit, spot_ref, strain, spot_r, annulus

Paths are relative to the directory of the TOML file. Arrays are referenced as "file.npz:key", "file.npz:key[i]",
"file.npy" or "file.npy[i]" (an .npz holding a single array needs no key), or written inline where that makes
sense (centre = [255.5, 256.5]).
"""
from __future__ import annotations

import json
import logging
import os
import re
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (AfterValidator, BaseModel, ConfigDict, Field, PlainValidator, PrivateAttr, TypeAdapter,
                      ValidationError, ValidationInfo, field_validator, model_validator)

from .core.cache import file_part
from .errors import ConfigError
from .plugins import PluginOptions, plugin_class
from .readers import reader_for

log = logging.getLogger("stemview")
CMAPS = ("gray", "viridis", "inferno", "magma", "RdBu_r", "PiYG", "hue")      # colormaps the client knows


# --------------------------------------------------------------------------- paths and array references
@dataclass(frozen=True)
class ArrayRef:
    path: str                                   # absolute after validation
    key: str | None = None                      # array name inside an .npz
    index: tuple[int, ...] | None = None        # array[index]

    def __str__(self):
        s = self.path + (f":{self.key}" if self.key else "")
        return s + (f"[{', '.join(map(str, self.index))}]" if self.index is not None else "")


_REF = re.compile(r"^(?P<path>.+?\.(?:npz|npy))(?::(?P<key>[^\[\]:]+))?(?:\[(?P<index>[^\]]*)\])?$")


def parse_ref(s: str) -> ArrayRef:
    m = _REF.match(s.strip())
    if not m:
        raise ValueError(f"{s!r} is not an array reference ('file.npz:key', 'file.npz:key[i]', 'file.npy')")
    index = None
    if m["index"] is not None:
        try:
            index = tuple(int(v) for v in m["index"].split(","))
        except ValueError:
            raise ValueError(f"{s!r}: the index must be integers, e.g. [0] or [1, 2]") from None
    return ArrayRef(m["path"], m["key"], index)


def resolve(path: str, base) -> str:
    """`path` relative to `base` (string ops only: reader locations may carry a ':key' suffix)."""
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) or base is None else os.path.join(str(base), path)


def _base(info: ValidationInfo):
    return (info.context or {}).get("base")


def _path(v: str, info: ValidationInfo) -> str:
    if not v:
        raise ValueError("empty path")
    return resolve(v, _base(info))


def _ref(v, info: ValidationInfo) -> ArrayRef:
    if not isinstance(v, str):
        raise ValueError("expected an array reference like 'file.npz:key'")
    r = parse_ref(v)
    return ArrayRef(resolve(r.path, _base(info)), r.key, r.index)


def _ref_or(inner, what):
    """An array reference (string) or an inline value validated as `inner`."""
    adapter = TypeAdapter(inner)

    def validate(v, info: ValidationInfo):
        if isinstance(v, str):
            return _ref(v, info)
        try:
            return adapter.validate_python(v)
        except ValidationError:
            raise ValueError(f"expected {what} or an array reference like 'file.npz:key'") from None
    return Annotated[Any, PlainValidator(validate)]


def _refs(v, info: ValidationInfo):
    if isinstance(v, list):
        return [_ref(x, info) for x in v]
    return _ref(v, info)


PathStr = Annotated[str, AfterValidator(_path)]
Ref = Annotated[Any, PlainValidator(_ref)]
Refs = Annotated[Any, PlainValidator(_refs)]           # one reference or a list of them
Pairs = _ref_or(list[tuple[int, int]], "a list of integer [dy, dx] pairs, one per pose")
Centre = _ref_or(tuple[float, float], "[cy, cx]")
Points = _ref_or(list[tuple[float, float]], "a list of [y, x] pairs")


# --------------------------------------------------------------------------- the v1 schema
class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceCfg(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)      # extra keys = reader options
    reader: str = "raw_csr"
    poses: Annotated[list[PathStr], Field(min_length=1)]

    @property
    def options(self) -> dict:
        return dict(self.model_extra or {})


class AlignCfg(_Model):
    scan_shifts: Pairs = None                   # per pose [dy, dx]: pose-k scan pos = pose-0 scan pos - shift
    dp_offsets: Pairs = None                    # per pose [oy, ox]: pose-k DP centre - pose-0 DP centre
    grid: tuple[int, int, int, int] | None = None   # [y0, y1, x0, x1] in pose-0 scan coordinates


class CalibCfg(_Model):
    centre: Centre = None                       # (cy, cx) in px; default: the detector centre
    k_per_px: Annotated[float, Field(ge=0)] = 0.0
    k_unit: Literal["mrad", "1/nm"] = "mrad"
    ht_kv: Annotated[float, Field(gt=0)] | None = None
    scan_step: Annotated[float, Field(ge=0)] = 0.0
    scan_unit: str = "nm"
    rotation_deg: float | None = None           # detector -> scan axes, from x towards y; omit = unknown
    flip: bool | None = None                    # detector y axis mirrored (before the rotation); omit = unknown


class CorrectionCfg(_Model):
    mask: Ref = None                            # bool (sy, sx): pixels to inpaint
    beam_stop: Ref = None                       # bool (sy, sx): display only
    mask_idx: Ref = None                        # flat masked pixel indices in the row order of W
    inpaint: PathStr | None = None              # scipy.sparse .npz: W, inpainted[mask_idx] = W @ dp
    pacbed: Refs = None                         # one ref: frame-0 sum; a list: one per pose, own detector frame


class LayerCfg(_Model):
    id: Annotated[str, Field(min_length=1)]
    name: str
    array: Ref
    cmap: Literal[CMAPS] = "gray"
    group: str = "images"
    symmetric: bool = False
    unit: str = ""


URL_ID = r"^[^/?#]+$"                       # dataset and plugin ids appear in URLs


class PluginCfg(BaseModel):
    """One [[plugin]] table: `type` (entry-point name), optional `id` (default: the type) and the plugin's own
    options, validated by the plugin class's Options model with the same context as the rest of the file (so its
    Ref / PathStr / Points fields resolve relative to the TOML directory). Errors keep their field path
    (plugin[0].spot_r)."""
    model_config = ConfigDict(extra="allow", frozen=True)          # extra keys = the plugin's options
    type: str
    id: Annotated[str, Field(min_length=1, pattern=URL_ID)] | None = None
    _options: PluginOptions | None = PrivateAttr(None)

    @model_validator(mode="before")
    @classmethod
    def _default_id(cls, data):
        if isinstance(data, dict) and data.get("id") is None and isinstance(data.get("type"), str):
            data = {**data, "id": data["type"]}
        return data

    @field_validator("type")
    @classmethod
    def _installed(cls, v: str) -> str:
        try:
            plugin_class(v)
        except (ValueError, TypeError) as e:                       # unknown type / not a plugin class
            raise ValueError(str(e)) from None
        except Exception as e:                                     # noqa: BLE001  (the plugin module failed)
            raise ValueError(f"cannot load plugin {v!r}: {type(e).__name__}: {e}") from None
        return v

    @model_validator(mode="after")
    def _plugin_options(self, info: ValidationInfo):
        opts = plugin_class(self.type).Options
        self._options = opts.model_validate(dict(self.model_extra or {}), context=info.context)
        return self

    @property
    def options(self) -> PluginOptions:
        """The validated options (an instance of the plugin class's Options)."""
        return self._options


class DatasetConfig(_Model):
    schema_version: Literal[1] = Field(alias="schema")
    id: Annotated[str, Field(min_length=1, pattern=URL_ID)]
    name: str | None = None
    source: SourceCfg
    align: AlignCfg = AlignCfg()
    calib: CalibCfg = CalibCfg()
    correction: CorrectionCfg = CorrectionCfg()
    layer: list[LayerCfg] = []
    plugin: list[PluginCfg] = []
    _origin: str = PrivateAttr("")              # where this config came from (file, [[dataset]] #), for messages

    @model_validator(mode="after")
    def _per_pose_lists(self):
        n = len(self.source.poses)
        for key in ("scan_shifts", "dp_offsets"):
            v = getattr(self.align, key)
            if isinstance(v, list) and len(v) != n:
                raise ValueError(f"align.{key} has {len(v)} entries but there are {n} poses")
        if isinstance(self.correction.pacbed, list) and len(self.correction.pacbed) != n:
            raise ValueError(f"correction.pacbed lists {len(self.correction.pacbed)} files but there are {n} poses "
                             "(give one per pose, or a single frame-0 sum as a string)")
        first = {}
        for j, p in enumerate(self.plugin):
            if p.id in first:
                raise ValueError(f"plugin[{j}].id: {p.id!r} is already the id of plugin[{first[p.id]}] (the id "
                                 "defaults to the type: give each [[plugin]] of the same type its own id)")
            first[p.id] = j
        return self

    @property
    def label(self):
        return self.name if self.name is not None else self.id

    @property
    def origin(self) -> str:
        return self._origin or f"dataset {self.id!r}"

    def where(self, field: str) -> str:
        return f"{self.origin}: {field}"


def _loc(loc) -> str:
    s = ""
    for p in loc:
        s += f"[{p}]" if isinstance(p, int) else (f".{p}" if s else str(p))
    return s


def format_errors(e: ValidationError, origin: str) -> str:
    lines = []
    for err in e.errors():
        msg = err["msg"].removeprefix("Value error, ").removeprefix("Assertion failed, ")
        loc = _loc(err["loc"])
        lines.append(f"{origin}: {loc}: {msg}" if loc else f"{origin}: {msg}")
    return "\n".join(lines)


def parse_v1(data: dict, origin: str, base) -> DatasetConfig:
    """Validate one v1 dataset table; relative paths are resolved against `base`."""
    data = dict(data)
    data.setdefault("id", Path(origin).stem if origin.endswith(".toml") else None)
    try:
        cfg = DatasetConfig.model_validate(data, context={"base": str(base)})
    except ValidationError as e:
        raise ConfigError(format_errors(e, origin)) from None
    cfg._origin = origin
    return cfg


# --------------------------------------------------------------------------- loading
def toml_kind(path) -> str | None:
    """"config", "raw_csr" (a descriptor: a data file), None (some other TOML) or "broken"."""
    try:
        data = tomllib.loads(Path(path).read_text())
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
        return "broken"
    return "config" if "schema" in data or "dataset" in data else "raw_csr" if data.keys() & {"params", "raw_csr"} else None


def read_config(path, options=None) -> list[DatasetConfig | ConfigError]:
    """All datasets of one config file, each validated on its own: a bad one does not hide the others. A data file
    (or raw_csr descriptor) is a dataset of its own; `options` are reader options for it."""
    file = file_part(str(path))
    kind = toml_kind(file) if file.lower().endswith(".toml") else "data"
    if kind is None:
        return [ConfigError(f"{path}: not a stemview config: `schema = 1` is missing")]
    if kind in ("data", "raw_csr"):
        try:
            return [parse_v1(data_config(path, options), str(path), os.getcwd())]
        except ConfigError as e:
            return [e]
        except (OSError, ValueError) as e:
            return [ConfigError(f"{path}: {e}")]
    if options:
        return [ConfigError(f"{path}: --source is for data files; set these keys in the config's [source] table")]
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        return [ConfigError(f"{path}: invalid TOML: {e}")]
    except (OSError, UnicodeDecodeError) as e:
        return [ConfigError(f"{path}: cannot read: {e}")]
    if "schema" in data:
        try:
            return [parse_v1(data, str(path), path.parent)]
        except ConfigError as e:
            return [e]
    return [ConfigError(f"{path}: [[dataset]] tables (stemview 0.1) are not read any more; convert the file once with "
                        "`stemview convert-config` of stemview 0.3.1")]


def as_config(cfg) -> DatasetConfig:
    """A DatasetConfig, or a v1 dict (paths relative to the working directory)."""
    if isinstance(cfg, DatasetConfig):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f"expected a DatasetConfig or dict, got {type(cfg).__name__}")
    return parse_v1(cfg, f"dataset {cfg.get('id')!r}", os.getcwd())


def load_array(ref, where: str, mmap=False) -> np.ndarray:
    """Array for a validated reference (or inline value); errors name `where` (origin: field)."""
    if not isinstance(ref, ArrayRef):
        return np.asarray(ref)
    if not os.path.isfile(ref.path):
        raise ConfigError(f"{where}: file not found: {ref.path}")
    try:
        if ref.path.endswith(".npy"):
            if ref.key:
                raise ConfigError(f"{where}: {ref.path} is an .npy file and has no key {ref.key!r}")
            a = np.load(ref.path, mmap_mode="r" if mmap else None, allow_pickle=False)
        else:
            with np.load(ref.path, allow_pickle=False) as z:
                key = ref.key
                if key is None and len(z.files) != 1:
                    raise ConfigError(f"{where}: {ref.path} holds {', '.join(z.files)}; write 'file.npz:key'")
                key = key or z.files[0]
                if key not in z.files:
                    raise ConfigError(f"{where}: {ref.path} has no array {key!r} (it has {', '.join(z.files)})")
                a = z[key]
        return a if ref.index is None else a[ref.index]
    except ConfigError:
        raise
    except (OSError, ValueError, IndexError, zipfile.BadZipFile) as e:
        raise ConfigError(f"{where}: cannot read {ref}: {e}") from None


# --------------------------------------------------------------------------- writing (stemview init)
def portable(path: str, rel_to) -> str:
    """Absolute path, or relative to `rel_to` if both share a directory below the file-system root."""
    p = os.path.abspath(path)
    r = os.path.abspath(rel_to)
    try:
        common = os.path.commonpath([p, r])
    except ValueError:                          # different drives
        return p
    return p if os.path.dirname(common) == common else os.path.relpath(p, r)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def data_config(location, options=None) -> dict:
    """The v1 dict of a dataset that is just a data file (`location`, may carry an internal path): the reader found
    from the file (or named in `options`), `options` for it, everything else default."""
    options, file = dict(options or {}), file_part(str(location))
    if "poses" in options:
        raise ConfigError(f"{location}: --source poses: the data file is the pose; write a config for several")
    described = "frames" if options.keys() & {"dtype", "sig"} else None       # a raw binary, whatever its suffix
    reader = options.pop("reader", None) or described or reader_for(location)
    return dict(schema=1, id=url_id(Path(file).stem),
                source=dict(reader=reader, poses=[os.path.abspath(file) + str(location)[len(file):]], **options))


def url_id(name: str) -> str:
    """A dataset id made from a file name."""
    return re.sub(r"[/?#]+", "_", name) or "data"


def with_calib(text: str, values: dict) -> str:
    """The text of a config with keys of its [calib] table set and everything else, comments included, as it was. Refuses
    (ConfigError) what a line-by-line edit cannot do safely."""
    nl, want = "\r\n" if "\r\n" in text else "\n", tomllib.loads(text)
    lines = text.removesuffix(nl).split(nl)
    want["calib"] = dict(want.get("calib") or {}, **values)
    head = next((i for i, line in enumerate(lines) if re.match(r"\s*\[\s*calib\s*\]", line)), None)
    if head is None:
        lines += ["", "[calib]"]
        head = len(lines) - 1
    for k, v in values.items():
        end = next((i for i in range(head + 1, len(lines)) if re.match(r"\s*\[", lines[i])), len(lines))
        new = f"{k} = {_toml_value(v)}"
        for at in range(head + 1, end):
            if re.match(rf"\s*{k}\s*=", lines[at]):
                old = re.fullmatch(rf"""(\s*){k}\s*=\s*("[^"]*"|'[^']*'|\[[^\]]*\]|[^#]*?)(\s*#.*)?""", lines[at])
                lines[at] = f"{old[1]}{new}{old[3] or ''}" if old else new
                break
        else:                                                           # after the last value of the table
            lines.insert(1 + max(i for i in range(head, end) if lines[i].strip() and not lines[i].lstrip().startswith("#")), new)
    out = nl.join(lines) + nl
    try:
        same = json.dumps(tomllib.loads(out), sort_keys=True, default=str) == json.dumps(want, sort_keys=True, default=str)
    except tomllib.TOMLDecodeError:
        same = False
    if not same:
        raise ConfigError("cannot edit the [calib] table automatically; set there: " +
                          ", ".join(f"{k} = {_toml_value(v)}" for k, v in values.items()))
    return out


def dump_toml(d: dict) -> str:
    """Minimal TOML writer for config dicts: scalars/lists, one level of tables and arrays of tables."""
    lines = [f"{k} = {_toml_value(v)}" for k, v in d.items() if not isinstance(v, (dict, list)) or
             (isinstance(v, list) and not any(isinstance(x, dict) for x in v))]
    for k, v in d.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {_toml_value(vv)}" for kk, vv in v.items()]
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            for x in v:
                lines += ["", f"[[{k}]]"] + [f"{kk} = {_toml_value(vv)}" for kk, vv in x.items()]
    return "\n".join(lines) + "\n"
