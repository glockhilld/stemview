"""stemview.overlay: the builders plugins use for overlay primitives and info tables (docs/protocol-v1.md)."""
import json
import math

import numpy as np
import pytest

from stemview import overlay as ov


@pytest.mark.parametrize("v,expect", [
    (None, None), (float("nan"), None), (float("inf"), None), (-math.inf, None), (np.float32("nan"), None),
    (np.float64(np.inf), None), (1.5, 1.5), (np.float32(0.25), 0.25), (np.float64(-2.0), -2.0), (3, 3),
    (np.int64(7), 7), (np.uint16(9), 9), (np.int8(-3), -3), (True, 1), (np.True_, 1), (np.array(4), 4),
    (np.array(2.5), 2.5), (np.array(np.nan), None),
])
def test_num(v, expect):
    out = ov.num(v)
    assert out == expect and type(out) is type(expect)


def test_cell_keeps_strings():
    assert ov.cell("(1.00, 2.00)") == "(1.00, 2.00)" and ov.cell(np.nan) is None and ov.cell(np.int32(2)) == 2


def test_primitives():
    c = ov.circle(np.float64(10.0), 20, np.int64(7), group="g", style="muted", key=np.int64(3), dash=1)
    assert c == dict(kind="circle", group="g", style="muted", cy=10.0, cx=20, r=7, dash=True, key=3)
    assert type(c["key"]) is int and type(c["r"]) is int
    m = ov.marker(1, 2, "cross", group="g", style="accent", key="a:1")
    assert m == dict(kind="marker", group="g", style="accent", cy=1, cx=2, shape="cross", key="a:1")
    assert ov.marker(1, 2, group="g") == dict(kind="marker", group="g", style="fg", cy=1, cx=2, shape="plus")
    v = ov.vector(1.0, 2.0, -0.5, np.nan, group="d")
    assert v == dict(kind="vector", group="d", style="secondary", cy=1.0, cx=2.0, dy=-0.5, dx=None)
    lab = ov.label(np.float32(4.5), 5, np.int64(12), group="labels", key=0)
    assert lab == dict(kind="label", group="labels", style="fg", cy=4.5, cx=5, text="12", key=0)
    assert ov.drawable(c) and ov.drawable(m) and ov.drawable(lab) and not ov.drawable(v)
    assert not ov.drawable(ov.circle(np.inf, 0, 3, group="g"))
    for p in (c, m, v, lab):
        json.dumps(p, allow_nan=False)


@pytest.mark.parametrize("make", [
    lambda: ov.circle(0, 0, 1, group="g", style="green"),
    lambda: ov.marker(0, 0, "star", group="g"),
    lambda: ov.label(0, 0, "x", group="g", style=None),
    lambda: ov.row([1], style="primary"),
])
def test_validation(make):
    with pytest.raises(ValueError):
        make()


def test_kv_rows():
    r = ov.kv_row("εxx", np.float64(0.42), "%", sigma=np.float32(0.05), signed=True)
    assert r == dict(label="εxx", value=0.42, unit="%", digits=2, signed=True, warn=False,
                     sigma=pytest.approx(0.05))
    assert "sigma" not in ov.kv_row("x", 1)                                    # no sigma: no key
    assert ov.kv_row("x", np.nan, sigma=np.inf) == dict(label="x", value=None, unit="", digits=2, signed=False,
                                                        warn=False, sigma=None)
    assert ov.kv_row("n", "3 / 4", digits=np.int64(0), warn=np.True_)["value"] == "3 / 4"
    t = ov.kv("strain at pixel", (r for r in [r]), note="no fit")
    assert t == dict(kind="kv", title="strain at pixel", rows=[r], note="no fit")
    json.dumps(t, allow_nan=False)


def test_tables():
    cols = [ov.column("#", digits=0), ov.column("|g|", "k", np.int64(1)), ov.column("res")]
    assert cols[1] == dict(name="|g|", unit="k", digits=1) and type(cols[1]["digits"]) is int
    rows = [ov.row([np.int64(0), np.float32(112.5), np.nan], key=np.int64(0), style="muted", warn=[np.int64(2)]),
            ov.row(["a", None, 2.5], key="k")]
    assert rows[0] == dict(key=0, cells=[0, 112.5, None], style="muted", warn=[2])
    assert rows[1] == dict(key="k", cells=["a", None, 2.5], style=None, warn=[])
    t = ov.table("spots", cols, iter(rows), key_label="spot")
    assert t == dict(kind="table", title="spots", key_label="spot", columns=cols, rows=rows, note=None)
    json.dumps(t, allow_nan=False)
    with pytest.raises(ValueError, match="a row has 2 cells for 3 columns"):
        ov.table("t", cols, [ov.row([1, 2])])
    with pytest.raises(ValueError, match="names a column that does not exist"):
        ov.table("t", cols, [ov.row([1, 2, 3], warn=[3])])
    with pytest.raises(ValueError, match="names a column that does not exist"):
        ov.table("t", cols, [ov.row([1, 2, 3], warn=[-1])])


def test_result_and_merge():
    a = ov.result([ov.marker(1, 1, group="g")], [ov.kv("a", [])])
    b = ov.result(tables=[ov.kv("b", [])])
    assert ov.merge([]) is None and ov.merge([None, None]) is None
    m = ov.merge([None, a, None, b])
    assert m == dict(prims=a["prims"], tables=a["tables"] + b["tables"])
    assert len(a["tables"]) == 1 and len(b["tables"]) == 1                     # inputs untouched
    assert ov.merge(iter([b])) == b and ov.merge([b]) is not b
    assert ov.merge([ov.result()]) == dict(prims=[], tables=[])              # an empty result is not None
