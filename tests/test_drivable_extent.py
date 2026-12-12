"""MapFiles.drivable_extent: how far the road a vehicle drives on reaches either side."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from carla_driver_interface.hdmap import MapFiles

#: Lanelets along +x from x = 0 to 100, each between two y lines, with its tags.
#: Two lanes running opposite ways, a bicycle lane beside one, a walkway beside
#: that, and a road of its own a gap away.
_STRIPS = {
    "road_ahead": (0.0, 3.5, {"subtype": "road"}),
    "road_oncoming": (-3.5, 0.0, {"subtype": "road"}),
    "bicycle": (3.5, 6.5, {"subtype": "bicycle_lane"}),
    "walkway": (6.5, 8.5, {"subtype": "walkway"}),
    "far_road": (12.0, 15.5, {"subtype": "highway"}),
    "lay_by": (-6.0, -3.5, {"subtype": "walkway", "participant:vehicle": "yes"}),
}


def _write_set(
    directory: Path, provided: bool = True, strips: dict | None = None
) -> Path:
    directory.mkdir(parents=True)
    nodes: dict[int, tuple[float, float]] = {}
    ways: dict[int, list[int]] = {}
    relations = []
    for k, (y0, y1, tags) in enumerate((strips or _STRIPS).values()):
        base = 1000 * (k + 1)
        # Bounds with a vertex every 10 m, as a map's polylines have.
        xs = np.linspace(0.0, 100.0, 11)
        left = []
        right = []
        for j, x in enumerate(xs):
            nodes[base + j] = (float(x), y1)
            nodes[base + 100 + j] = (float(x), y0)
            left.append(base + j)
            right.append(base + 100 + j)
        ways[base] = left
        ways[base + 1] = right
        tag_xml = "".join(
            f'<tag k="{key}" v="{value}"/>' for key, value in tags.items()
        )
        relations.append(
            f'<relation id="{base}"><member type="way" ref="{base}" role="left"/>'
            f'<member type="way" ref="{base + 1}" role="right"/>'
            f'<tag k="type" v="lanelet"/>{tag_xml}</relation>'
        )
    osm = ["<osm>"]
    osm += [
        f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
        f'<tag k="local_y" v="{y}"/></node>'
        for i, (x, y) in nodes.items()
    ]
    osm += [
        f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in refs) + "</way>"
        for i, refs in ways.items()
    ]
    osm += relations
    osm.append("</osm>")
    lanelet2: dict[str, object] = {
        "path": "lanelet2_map.osm",
        "trace": "lanelet2_map.osm.trace.json",
    }
    if provided:
        lanelet2["provided"] = True
    files = {
        "manifest.json": {
            "map_id": "Track-000000000000",
            "map_name": "Track",
            "source": "map.xodr",
            "ir": "map.ir.json",
            "read_trace": "map.roadgen.xodr.read.trace.json",
            "formats": {
                "lanelet2": lanelet2,
                "opendrive": {
                    "path": "map.xodr",
                    "trace": "lanelet2_map.osm.trace.json",
                },
            },
        },
        "map.ir.json": {},
        "map.roadgen.xodr.read.trace.json": {"links": []},
        "lanelet2_map.osm.trace.json": {"links": []},
    }
    for name, content in files.items():
        (directory / name).write_text(json.dumps(content))
    (directory / "map.xodr").write_text("<OpenDRIVE/>")
    (directory / "lanelet2_map.osm").write_text("".join(osm))
    return directory


def _extent(
    map_files: MapFiles, x: float, y: float, heading: float, **kwargs
) -> tuple[float, float]:
    left, right = map_files.drivable_extent(
        np.array([[x, y]]), np.array([heading]), **kwargs
    )
    return float(left[0]), float(right[0])


def test_lanes_side_by_side_are_one_road_and_a_bicycle_lane_is_none(
    tmp_path: Path,
) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    left, right = _extent(map_files, 50.0, 1.75, 0.0)
    # Left: to the bicycle lane's bound. Right: across the oncoming lane and
    # the lay-by (participant:vehicle=yes), to the lay-by's far side.
    assert left == pytest.approx(1.75)
    assert right == pytest.approx(7.75)


def test_the_extent_turns_with_the_heading(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    left, right = _extent(map_files, 50.0, 1.75, math.pi)
    assert left == pytest.approx(7.75)
    assert right == pytest.approx(1.75)
    # Square to a heading 60 degrees off the lane, the bound is 1 / cos(60)
    # further away.
    left, _ = _extent(map_files, 50.0, 1.75, math.radians(60.0))
    assert left == pytest.approx(1.75 / math.cos(math.radians(60.0)))


def test_a_point_off_the_road_has_no_room(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    assert _extent(map_files, 50.0, 5.0, 0.0) == (0.0, 0.0)  # the bicycle lane
    assert _extent(map_files, 50.0, 10.0, 0.0) == (0.0, 0.0)  # between the roads
    assert _extent(map_files, 150.0, 1.75, 0.0) == (0.0, 0.0)  # past the map


def test_a_road_a_gap_away_is_another_stretch(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    left, right = _extent(map_files, 50.0, 13.0, 0.0)
    assert left == pytest.approx(2.5)
    assert right == pytest.approx(1.0)


def test_the_extent_stops_at_the_reach(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    left, right = _extent(map_files, 50.0, 1.75, 0.0, reach_m=3.0)
    assert left == pytest.approx(1.75)
    assert right == pytest.approx(3.0)


def test_many_points_at_once(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set"))
    points = np.array([[10.0, 1.75, 0.3], [50.0, 0.5, 0.3], [90.0, -1.75, 0.3]])
    left, right = map_files.drivable_extent(points, np.zeros(3))
    np.testing.assert_allclose(left, [1.75, 3.0, 5.25])
    np.testing.assert_allclose(right, [7.75, 6.5, 4.25])


def test_a_converted_lanelet2_map_is_read_too(tmp_path: Path) -> None:
    map_files = MapFiles(_write_set(tmp_path / "set", provided=False))
    assert _extent(map_files, 50.0, 1.75, 0.0) == pytest.approx((1.75, 7.75))


def test_another_format_is_refused(tmp_path: Path) -> None:
    map_files = MapFiles(
        _write_set(tmp_path / "set", provided=False), format="opendrive"
    )
    with pytest.raises(ValueError, match="Lanelet2"):
        _extent(map_files, 50.0, 1.75, 0.0)
