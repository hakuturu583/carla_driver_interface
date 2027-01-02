"""MapFiles.drivable_extent measures every point at once, through a grid of the
lanelets' boxes: the same numbers, to the bit, as measuring each point alone
against every lanelet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_drivable_extent import _write_set

from carla_driver_interface import hdmap
from carla_driver_interface.hdmap import MapFiles

_TOUCH_M = 0.05


def _spans_across(outline, point, normal, reach_m):
    """The per-lanelet measure the batch replaced, as it was."""
    a = outline
    b = np.roll(outline, -1, axis=0)
    px, py = point
    nx, ny = normal
    side_a = nx * (a[:, 1] - py) - ny * (a[:, 0] - px)
    side_b = nx * (b[:, 1] - py) - ny * (b[:, 0] - px)
    hit = (side_a > 0.0) != (side_b > 0.0)
    a, b, side_a, side_b = a[hit], b[hit], side_a[hit], side_b[hit]
    q = a + (side_a / (side_a - side_b))[:, None] * (b - a)
    crossings = np.sort((q[:, 0] - px) * nx + (q[:, 1] - py) * ny)
    spans = []
    for t0, t1 in zip(crossings[0::2], crossings[1::2]):
        if t1 < -reach_m or t0 > reach_m:
            continue
        spans.append((float(max(t0, -reach_m)), float(min(t1, reach_m))))
    return spans


def _road_across(geometry, point, normal, reach_m):
    """One point against every drivable lanelet's box, as it was."""
    x, y = float(point[0]), float(point[1])
    nx, ny = float(normal[0]), float(normal[1])
    ends = np.array(
        [[x - reach_m * nx, y - reach_m * ny], [x + reach_m * nx, y + reach_m * ny]]
    )
    lo_box, hi_box = ends.min(axis=0), ends.max(axis=0)
    b = geometry._drivable_box
    near = np.flatnonzero(
        (b[:, 0] <= hi_box[0])
        & (lo_box[0] <= b[:, 2])
        & (b[:, 1] <= hi_box[1])
        & (lo_box[1] <= b[:, 3])
    )
    spans = []
    for i in near:
        outline = geometry.lanelets[geometry._drivable_ids[i]][0]
        spans += _spans_across(outline, (x, y), (nx, ny), reach_m)
    if not spans:
        return 0.0, 0.0
    spans.sort()
    merged = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + _TOUCH_M:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    for lo, hi in merged:
        if lo - _TOUCH_M <= 0.0 <= hi + _TOUCH_M:
            return max(lo, -reach_m), min(hi, reach_m)
    return 0.0, 0.0


def _reference(map_files, points, headings, reach_m):
    geometry = map_files._lanelet2_geometry()
    xy = np.asarray(points, dtype=np.float64).reshape(len(headings), -1)[:, :2]
    heading = np.asarray(headings, dtype=np.float64).reshape(-1)
    normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
    left = np.zeros(len(heading))
    right = np.zeros(len(heading))
    for i in range(len(heading)):
        lo, hi = _road_across(geometry, xy[i], normal[i], reach_m)
        left[i], right[i] = hi, -lo
    return left, right


def _assert_same_bits(got, want):
    for g, w in zip(got, want):
        assert g.shape == w.shape
        same = (g.view(np.int64) == w.view(np.int64)) | (np.isnan(g) & np.isnan(w))
        assert same.all(), np.flatnonzero(~same)[:10]


def _write_town(directory: Path, seed: int) -> Path:
    """A set of curved roads at random, two or three lanes each, sharing their
    inner bounds, some ways written against travel, some lanes not drivable."""
    rng = np.random.default_rng(seed)
    nodes: dict[int, tuple[float, float]] = {}
    ways: dict[int, list[int]] = {}
    relations: list[str] = []
    next_id = [1]

    def new_id() -> int:
        next_id[0] += 1
        return next_id[0]

    def way(points: np.ndarray) -> int:
        refs = []
        for x, y in points:
            n = new_id()
            nodes[n] = (float(x), float(y))
            refs.append(n)
        w = new_id()
        ways[w] = refs
        return w

    for _ in range(40):
        start = rng.uniform(-300.0, 300.0, 2)
        heading = rng.uniform(-math.pi, math.pi)
        curvature = rng.uniform(-0.03, 0.03)
        length = rng.uniform(15.0, 120.0)
        s = np.linspace(0.0, length, int(rng.integers(2, 40)))
        theta = heading + curvature * s
        centre = start + np.cumsum(
            np.stack([np.cos(theta), np.sin(theta)], axis=1) * np.gradient(s)[:, None],
            axis=0,
        )
        normal = np.stack([-np.sin(theta), np.cos(theta)], axis=1)
        widths = rng.uniform(2.5, 4.0, int(rng.integers(1, 4)))
        offsets = np.concatenate([[0.0], np.cumsum(widths)])
        offsets -= offsets[-1] / 2
        bounds = [
            way(centre + o * normal + rng.normal(0.0, 0.02, centre.shape))
            for o in offsets
        ]
        for k in range(len(widths)):
            left, right = bounds[k + 1], bounds[k]
            if rng.random() < 0.3:
                ways[left] = ways[left][::-1]
            subtype = rng.choice(
                ["road", "road", "road", "highway", "bicycle_lane", "walkway"]
            )
            tags = f'<tag k="type" v="lanelet"/><tag k="subtype" v="{subtype}"/>'
            relations.append(
                f'<relation id="{new_id()}">'
                f'<member type="way" ref="{left}" role="left"/>'
                f'<member type="way" ref="{right}" role="right"/>{tags}</relation>'
            )
    directory = _write_set(directory)
    osm = ["<osm>"]
    osm += [
        f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x!r}"/>'
        f'<tag k="local_y" v="{y!r}"/></node>'
        for i, (x, y) in nodes.items()
    ]
    osm += [
        f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in refs) + "</way>"
        for i, refs in ways.items()
    ]
    osm += relations
    osm.append("</osm>")
    (directory / "lanelet2_map.osm").write_text("".join(osm))
    return directory


def _probe_points(map_files: MapFiles, rng, n: int):
    """Points on lanes, at random, and on the outlines' own vertices and edges."""
    geometry = map_files._lanelet2_geometry()
    outlines = [geometry.lanelets[i][0] for i in geometry._ids]
    every = np.concatenate(outlines)
    lo, hi = every.min(axis=0) - 30.0, every.max(axis=0) + 30.0
    random = lo + rng.random((n, 2)) * (hi - lo)
    vertices = every[rng.integers(0, len(every), n)]
    k = rng.integers(0, len(every) - 1, n)
    on_edges = every[k] + rng.random((n, 1)) * (every[k + 1] - every[k])
    midway = []
    for i in rng.integers(0, len(outlines), n):
        o = outlines[i]
        a, b = o[rng.integers(0, len(o))], o[rng.integers(0, len(o))]
        midway.append((a + b) / 2)
    points = np.vstack([random, vertices, on_edges, np.array(midway)])
    headings = rng.uniform(-math.pi, math.pi, len(points))
    # Headings square to the axes and to the map's own edges, too.
    headings[::7] = rng.choice(
        [0.0, math.pi / 2, -math.pi / 2, math.pi], len(headings[::7])
    )
    return points, headings


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("reach_m", [0.0, 0.5, 5.0, 20.0, 60.0, 1e4, math.inf])
def test_every_point_reads_as_it_did_alone(
    tmp_path: Path, seed: int, reach_m: float
) -> None:
    map_files = MapFiles(_write_town(tmp_path / "set", seed))
    points, headings = _probe_points(map_files, np.random.default_rng(seed), 300)
    got = map_files.drivable_extent(points, headings, reach_m)
    _assert_same_bits(got, _reference(map_files, points, headings, reach_m))
    if reach_m == 20.0:
        assert np.count_nonzero(got[0]) > 100  # the probe finds road


@pytest.mark.parametrize("side", [0.25, 3.0, 32.0, 1000.0])
def test_the_grid_cell_changes_no_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: float
) -> None:
    monkeypatch.setattr(hdmap, "_EXTENT_CELL_M", side)
    map_files = MapFiles(_write_town(tmp_path / "set", 3))
    points, headings = _probe_points(map_files, np.random.default_rng(3), 150)
    for reach_m in (3.0, 20.0):
        _assert_same_bits(
            map_files.drivable_extent(points, headings, reach_m),
            _reference(map_files, points, headings, reach_m),
        )


def test_the_fixture_reads_as_it_did_alone(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    rng = np.random.default_rng(4)
    points = np.stack(
        [rng.uniform(-20.0, 120.0, 2000), rng.uniform(-10.0, 20.0, 2000)], axis=1
    )
    # Exactly on the shared bounds and vertices, as a route along a lane can be.
    points[::5, 1] = rng.choice([-6.0, -3.5, 0.0, 3.5, 6.5, 12.0], 400)
    points[::3, 0] = rng.choice(np.linspace(0.0, 100.0, 11), len(points[::3]))
    headings = rng.choice([0.0, math.pi, math.pi / 3, -math.pi / 2], 2000)
    for reach_m in (3.0, 20.0):
        _assert_same_bits(
            map_files.drivable_extent(points, headings, reach_m),
            _reference(map_files, points, headings, reach_m),
        )


def test_points_past_one_batch(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    n = 3 * hdmap._EXTENT_BATCH + 7
    points = np.stack([np.linspace(0.0, 100.0, n), np.full(n, 1.75)], axis=1)
    left, right = map_files.drivable_extent(points, np.zeros(n))
    _assert_same_bits((left, right), _reference(map_files, points, np.zeros(n), 20.0))


def test_points_and_headings_not_numbers_read_as_no_road(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    points = np.array(
        [
            [math.nan, 1.75],
            [50.0, math.nan],
            [50.0, 1.75],
            [math.inf, 1.75],
            [50.0, 1.75],
        ]
    )
    headings = np.array([0.0, 0.0, math.nan, 0.0, math.inf])
    with np.errstate(invalid="ignore"):  # sin and cos of an infinite heading
        got = map_files.drivable_extent(points, headings)
        want = _reference(map_files, points, headings, 20.0)
    _assert_same_bits(got, want)
    assert not got[0].any() and not got[1].any()
    left, right = map_files.drivable_extent(
        np.array([[50.0, 1.75]]), np.zeros(1), math.nan
    )
    assert (left[0], right[0]) == (0.0, 0.0)


def test_a_map_with_no_drivable_lanelet_has_no_road(tmp_path: Path) -> None:
    strips = {"walk": (0.0, 2.0, {"subtype": "walkway"})}
    map_files = MapFiles(_write_set(tmp_path / "set", strips=strips))
    left, right = map_files.drivable_extent(np.array([[50.0, 1.0]]), np.zeros(1))
    assert (left[0], right[0]) == (0.0, 0.0)


@pytest.mark.parametrize("side", [0.5, 7.0, 40.0, 5000.0])
def test_the_grid_holds_every_box_a_query_meets(side: float) -> None:
    rng = np.random.default_rng(5)
    lo = rng.uniform(-200.0, 200.0, (300, 2))
    boxes = np.hstack([lo, lo + rng.exponential(15.0, (300, 2))])
    grid = hdmap._LaneletGrid(boxes, side)
    q_lo = rng.uniform(-300.0, 300.0, (200, 2))
    q_hi = q_lo + rng.exponential(30.0, (200, 2))
    q_lo[:5] = -math.inf
    q_hi[5:10] = math.inf
    q_lo[10:15] = 1e6  # off the grid, beyond it
    q_hi[10:15] = 2e6
    q_hi[15:20] = -1e6  # and before it
    q_lo[15:20] = -2e6
    query, box = grid.near(q_lo[:, 0], q_lo[:, 1], q_hi[:, 0], q_hi[:, 1])
    found = set(zip(query.tolist(), box.tolist()))
    assert len(found) == len(query)  # each once
    assert list(zip(query.tolist(), box.tolist())) == sorted(found)
    meets = (
        (boxes[None, :, 0] <= q_hi[:, None, 0])
        & (q_lo[:, None, 0] <= boxes[None, :, 2])
        & (boxes[None, :, 1] <= q_hi[:, None, 1])
        & (q_lo[:, None, 1] <= boxes[None, :, 3])
    )
    assert set(zip(*np.nonzero(meets))) <= found


def test_the_grid_gives_a_wide_query_every_box_and_places_any_box() -> None:
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [5.0e6, 5.0e6, 5.0e6 + 3.0, 5.0e6 + 3.0],  # far away: wider cells
            [-math.inf, 0.0, 1.0, 1.0],  # cannot be placed: every query gets it
            [20.0, 20.0, 30.0, 30.0],
        ]
    )
    grid = hdmap._LaneletGrid(boxes, 1.0)
    q = np.array(
        [
            [1.0, 1.0, 2.0, 2.0],
            [-1e9, -1e9, 1e9, 1e9],
            [5.0e6 + 1.0, 5.0e6 + 1.0, 5.0e6 + 2.0, 5.0e6 + 2.0],
            [math.nan, 0.0, 1.0, 1.0],
            [-50.0, -50.0, -40.0, -40.0],
        ]
    )
    query, box = grid.near(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    found = set(zip(query.tolist(), box.tolist()))
    assert {(0, 0), (0, 2)} <= found
    assert {(1, 0), (1, 1), (1, 2), (1, 3)} <= found
    assert (2, 1) in found
    assert not any(k == 3 for k, _ in found)
    empty = hdmap._LaneletGrid(np.array([[math.nan, 0.0, 1.0, 1.0]]), 32.0)
    query, box = empty.near(*np.array([[0.0], [0.0], [1.0], [1.0]]))
    assert (query.tolist(), box.tolist()) == ([0], [0])


class _Int64NotIntp:
    """numpy, but with ``uint64`` for ``int64``.

    Under Pyodide (wasm32) ``intp`` is ``int32``, and an ``int64`` array given
    as counts or indices (``np.repeat``, ``np.bincount``, ...) is refused: it
    does not cast safely. Natively ``int64`` is ``intp`` and passes. ``uint64``
    does not cast safely to a 64-bit ``intp`` either, so with it standing in,
    whatever the code keeps as ``int64`` fails here where it would fail there.
    """

    int64 = np.uint64

    def __getattr__(self, name: str):
        return getattr(np, name)


def test_counts_and_indices_are_intp_as_under_pyodide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_files = MapFiles(_write_town(tmp_path / "set", 6))
    points, headings = _probe_points(map_files, np.random.default_rng(6), 150)
    want = map_files.drivable_extent(points, headings, 20.0)
    monkeypatch.setattr(hdmap, "np", _Int64NotIntp())
    again = MapFiles(tmp_path / "set")
    _assert_same_bits(again.drivable_extent(points, headings, 20.0), want)
    geometry = again._lanelet2_geometry()
    assert geometry._edge_start.dtype == np.intp
    grid = geometry._grid
    assert grid is not None
    box = geometry._drivable_box
    query, lanelet = grid.near(box[:, 0], box[:, 1], box[:, 2], box[:, 3])
    assert query.dtype == np.intp and lanelet.dtype == np.intp
    assert len(query) >= len(box)
