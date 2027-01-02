"""Read a map set written by a runtime's map export.

The CARLA runtime in autoware_carla_scenario
(https://github.com/autowarefoundation/autoware_carla_scenario) writes these sets with
``autoware_carla_scenario.driver.hdmap_export`` into its ``driver.map_dir``.

The driver half: no roadgen, no CARLA. A :class:`MapFiles` opens one set in
the format a driver reads and turns the traffic lights each step carries --
named by OpenDRIVE -- into :class:`StopLine` records named by that format's
own elements, so a driver never has to know OpenDRIVE was involved.

The translation runs through two roadgen traces the export writes beside the
map: the read trace, from each OpenDRIVE lane (``lane:<road>/<section>/<lane>``)
and signal (``signal:<id>``) to the IR element it became, and the format's
trace, from each IR element to the elements of the format it became. The IR
itself says which rules name a light.

A Lanelet2 map given to the runtime rather than converted
(``driver.lanelet2_path``) comes with an empty trace: nothing relates it to the
OpenDRIVE. Its lights are found on the map instead (:class:`_GivenLanelet2`):
each stop point lies on a lanelet, and the light is the traffic-light
regulatory element of the first lanelet on or ahead of it that carries one.
Its ``local_x`` / ``local_y`` must be the ``local`` frame.

Reading a city's Lanelet2 map takes seconds and, while it is read, hundreds of
megabytes. A process that serves several drivers on one map -- a runtime with a
servicer per scenario document -- opens it with :meth:`MapFiles.shared`, which
reads each set once and hands every caller the same :class:`MapFiles`:

* One per set and format, keyed by the identity of the files it is read from
  (:func:`_set_key`), so a set written again in place is read again.
* At most :func:`shared_maps_size` of them (:data:`SHARED_MAPS_ENV`), the
  least recently used let go first.
* A shared :class:`MapFiles` is read-only: nothing in it changes after it is
  opened but the memo of stop points it has resolved, which is safe to share.
* An open that fails is not kept: the next one asking tries again.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import TrafficLight, TrafficLightArrow, TrafficLightState

__all__ = [
    "DEFAULT_SHARED_MAPS",
    "MapFiles",
    "SHARED_MAPS_ENV",
    "StopLine",
    "shared_maps_size",
]

logger = logging.getLogger(__name__)

#: How many map sets :meth:`MapFiles.shared` keeps open; ``0`` keeps none.
SHARED_MAPS_ENV = "CARLA_DRIVER_INTERFACE_SHARED_MAPS"
#: :data:`SHARED_MAPS_ENV` when it is unset. Small: a city map's lanelets are
#: of the order of a hundred megabytes, and a process rarely drives on more
#: than a map or two at once.
DEFAULT_SHARED_MAPS = 2

_MANIFEST_FILE = "manifest.json"

#: The trace role of the element a format makes of an IR lane, where the
#: format gives a lane several (Lanelet2 also traces its boundaries and centre
#: line to it). A format not listed keeps every element traced to the lane.
_LANE_ROLES = {"lanelet2": "lanelet"}

#: How far ahead of a stop point a given Lanelet2 map is searched for its light.
#: CARLA puts a light's stop points at its trigger volume, a few metres short of
#: the painted line; the light's element may hang off the junction lanes past it.
_LIGHT_SEARCH_M = 50.0
#: Lanelets join where one's end and the next's start are this close (m).
_JOIN_M = 0.3
#: The Lanelet2 subtypes a vehicle drives on, unless the lanelet's
#: ``participant:vehicle`` says otherwise (Lanelet2's defaults, with Autoware's
#: ``road_shoulder``). A ``participant:vehicle=yes`` makes any lanelet one.
_VEHICLE_SUBTYPES = frozenset(
    {"road", "highway", "road_shoulder", "bus_lane", "emergency_lane", "play_street"}
)
#: Lanelets that touch side by side meet within this (m) along a ray across them.
_TOUCH_M = 0.05
#: The side (m) of the grid cells :meth:`_GivenLanelet2.roads_across` finds
#: the lanelets near a point by. Only how fast it finds them: every lanelet
#: in a cell is then tested against the point's box exactly as a scan of
#: every lanelet would be, so the cells decide which lanelets are tested, not
#: which pass. About a lane's length and the width of a measure across one.
_EXTENT_CELL_M = 32.0
#: How many points :meth:`MapFiles.drivable_extent` measures at once: bounds
#: the arrays one batch builds, not what any point reads.
_EXTENT_BATCH = 512


@dataclass(frozen=True)
class StopLine:
    """Where to stop for one traffic light on one lane, and the light's state.

    The ``*_ids`` name elements of the driver's map format, as that format
    numbers them -- for Lanelet2, lanelet, regulatory element and traffic-light
    line string ids.
    """

    #: The light's OpenDRIVE signal id.
    traffic_light_id: str
    state: TrafficLightState
    #: The stop point on the lane's centre line, ``(3,)``, ``local`` frame.
    position_local: np.ndarray
    #: The lane the point lies on, as OpenDRIVE names it.
    road_id: int
    section_id: int
    lane_id: int
    #: The lane the stop point lies on -- the approach to the line -- in the
    #: map format; empty when the format has no such lane.
    lane_ids: tuple[str, ...]
    #: The format's rule elements for this light (Lanelet2: regulatory
    #: elements). They hang off the lanes the light governs, which for a
    #: CARLA town are the junction lanes past the line, not ``lane_ids``.
    rule_ids: tuple[str, ...]
    #: The format's elements for the light itself (Lanelet2: its line strings).
    light_ids: tuple[str, ...]
    #: The light's arrow lamps lit green, beside ``state`` (its round lamp).
    green_arrows: tuple[TrafficLightArrow, ...] = ()


class MapFiles:
    """One map set, opened in one format.

    Args:
        directory: The set's directory, ``<map_dir>/<map_id>``.
        format: A format the set was written in, e.g. ``"lanelet2"``.
    """

    def __init__(self, directory: str | Path, format: str = "lanelet2") -> None:
        self.directory = Path(directory)
        manifest_path = self.directory / _MANIFEST_FILE
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no map set at {self.directory} (no {_MANIFEST_FILE}); the runtime writes "
                "one per map under driver.map_dir -- is the driver's map_dir a copy "
                "of the runtime's?"
            ) from None
        written = manifest.get("formats", {})
        if format not in written:
            raise ValueError(
                f"map {manifest.get('map_id')!r} was not written as {format!r}, only as "
                f"{sorted(written)}; add it to driver.map_formats"
            )
        self.map_id: str = manifest["map_id"]
        self.map_name: str = manifest.get("map_name", "")
        self.format = format
        #: The map file (or, for ClipGT, directory) in ``format``.
        self.path = self.directory / written[format]["path"]
        #: The OpenDRIVE the set was converted from.
        self.opendrive_path = self.directory / manifest["source"]

        ir = json.loads((self.directory / manifest["ir"]).read_text(encoding="utf-8"))
        trace = json.loads(
            (self.directory / written[format]["trace"]).read_text(encoding="utf-8")
        )
        read = json.loads(
            (self.directory / manifest["read_trace"]).read_text(encoding="utf-8")
        )
        self._from_opendrive = _read_trace(read)
        self._rules_by_object = _ir_rules_by_object(ir)
        self._refs = _trace_refs(trace)
        self._lane_role = _LANE_ROLES.get(format)
        #: A Lanelet2 map given as it is: its lights are found on the map.
        self._given = (
            _GivenLanelet2(self.path)
            if format == "lanelet2" and written[format].get("provided")
            else None
        )
        #: The Lanelet2 map's lanelets, read when :meth:`drivable_extent` first
        #: asks (the given map's, else roadgen's conversion).
        self._geometry: _GivenLanelet2 | None = self._given
        self._geometry_lock = threading.Lock()

    @classmethod
    def open(
        cls, map_dir: str | Path, map_id: str, format: str = "lanelet2"
    ) -> MapFiles:
        """The set ``map_id`` under ``map_dir``, opened for this caller alone."""
        return cls(Path(map_dir) / map_id, format)

    @classmethod
    def shared(
        cls, map_dir: str | Path, map_id: str, format: str = "lanelet2"
    ) -> MapFiles:
        """The set ``map_id`` under ``map_dir``, opened once in this process.

        Every caller asking for the same set in the same format while it is
        held gets the same :class:`MapFiles`; see the module docstring. Raises
        as :meth:`open` does, and keeps nothing when it does.
        """
        return _shared_maps.get(Path(map_dir) / map_id, format)

    def stop_lines(self, lights: Iterable[TrafficLight]) -> list[StopLine]:
        """Each light's stop points as stop lines in this format, in arrival order."""
        stop_lines = []
        for light in lights:
            if self._given is not None:
                stop_lines += self._given.stop_lines(light)
                continue
            objects = self._from_opendrive.get(f"signal:{light.opendrive_id}", ())
            rules = dict.fromkeys(
                r for obj in objects for r in self._rules_by_object.get(obj, ())
            )
            rule_ids = tuple(ref for rule in rules for ref in self._ids(rule))
            light_ids = tuple(ref for obj in objects for ref in self._ids(obj))
            for point in light.stop_points:
                lanes = self._from_opendrive.get(
                    f"lane:{point.road_id}/{point.section_id}/{point.lane_id}", ()
                )
                p = point.position_local
                stop_lines.append(
                    StopLine(
                        traffic_light_id=light.opendrive_id,
                        state=light.state,
                        green_arrows=tuple(light.green_arrows),
                        position_local=np.array([p.x, p.y, p.z], dtype=np.float64),
                        road_id=point.road_id,
                        section_id=point.section_id,
                        lane_id=point.lane_id,
                        lane_ids=tuple(
                            ref
                            for lane in lanes
                            for ref in self._ids(lane, self._lane_role)
                        ),
                        rule_ids=rule_ids,
                        light_ids=light_ids,
                    )
                )
        return stop_lines

    def drivable_extent(
        self,
        points: np.ndarray,
        headings: np.ndarray,
        reach_m: float = 20.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """How far the road a vehicle may drive on reaches either side of each point.

        The road is every lanelet a vehicle drives on, whichever way it runs (a
        Lanelet2 ``road``, ``highway``, ``road_shoulder``, ``bus_lane``,
        ``emergency_lane`` or ``play_street``, or any lanelet with
        ``participant:vehicle=yes``; not a ``bicycle_lane`` or a ``walkway``),
        taken together: lanes side by side are one stretch of road. Each point's
        extent is measured square to its heading, to the edge of the stretch the
        point is on.

        Args:
            points: ``(N, 2)`` or ``(N, 3)`` points in the ``local`` frame (the
                map's ``local_x``/``local_y``); ``z`` is ignored.
            headings: ``(N,)`` headings in radians, anticlockwise from ``+x``.
            reach_m: The furthest an extent is measured; a wider road reads as
                this.

        Returns:
            ``(left, right)``, each ``(N,)`` and in metres, not negative: how
            far the road reaches to the left and to the right of each point. A
            point on no such lanelet gets ``0`` both ways.

        Raises:
            ValueError: If the set has no Lanelet2 map.
        """
        geometry = self._lanelet2_geometry()
        xy = np.asarray(points, dtype=np.float64).reshape(len(headings), -1)[:, :2]
        heading = np.asarray(headings, dtype=np.float64).reshape(-1)
        normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
        left = np.zeros(len(heading))
        right = np.zeros(len(heading))
        for start in range(0, len(heading), _EXTENT_BATCH):
            batch = slice(start, start + _EXTENT_BATCH)
            lo, hi = geometry.roads_across(xy[batch], normal[batch], reach_m)
            left[batch], right[batch] = hi, -lo
        return left, right

    def _lanelet2_geometry(self) -> _GivenLanelet2:
        if self._geometry is None:
            if self.format != "lanelet2":
                raise ValueError(
                    f"map {self.map_id!r} is open as {self.format!r}; the drivable "
                    "extent reads its Lanelet2 map: open it with format='lanelet2'"
                )
            # A shared set may be asked from several threads at once: read once.
            with self._geometry_lock:
                if self._geometry is None:
                    self._geometry = _GivenLanelet2(self.path)
        return self._geometry

    def _ids(self, ir_id: str, role: str | None = None) -> tuple[str, ...]:
        """The format's ids for one IR element, optionally of one role only."""
        return tuple(
            ref
            for ref, ref_role in self._refs.get(ir_id, ())
            if role is None or ref_role == role
        )


def _read_trace(trace: dict) -> dict[str, list[str]]:
    """OpenDRIVE element (``signal:943``, ``lane:21/0/-1``) -> the IR elements it became."""
    became: dict[str, list[str]] = defaultdict(list)
    for link in trace.get("links", ()):
        if link["ir"] not in became[link["ref"]]:
            became[link["ref"]].append(link["ir"])
    return became


def _ir_rules_by_object(ir: dict) -> dict[str, list[str]]:
    """IR object id -> the IR rules that name it, each once."""
    rules: dict[str, list[str]] = defaultdict(list)
    for rule in ir.get("rules", ()):
        for obj in dict.fromkeys(rule.get("objects", ())):
            rules[obj].append(rule["id"])
    return rules


def _trace_refs(trace: dict) -> dict[str, list[tuple[str, str | None]]]:
    """IR id -> ``(format id, role)`` for each element it became, ``kind:`` stripped."""
    refs: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    for link in trace.get("links", ()):
        ref = str(link["ref"]).split(":", 1)[-1]
        refs[link["ir"]].append((ref, link.get("role")))
    return refs


def shared_maps_size() -> int:
    """How many map sets :meth:`MapFiles.shared` keeps (:data:`SHARED_MAPS_ENV`).

    Raises:
        ValueError: Naming the variable, when it is not a whole number >= 0.
    """
    text = os.environ.get(SHARED_MAPS_ENV, "").strip()
    if not text:
        return DEFAULT_SHARED_MAPS
    try:
        size = int(text)
    except ValueError:
        size = -1
    if size < 0:
        raise ValueError(f"{SHARED_MAPS_ENV} must be a whole number >= 0, got {text!r}")
    return size


def _file_identity(path: Path) -> tuple[str, int, int, int, int]:
    """What *path* is now -- ``(real path, device, inode, size, mtime)``: an
    edited or replaced file has another.

    Raises:
        OSError: If there is no such file.
    """
    stat = path.stat()
    return (
        str(path.resolve()),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
    )


def _set_key(directory: Path, format: str) -> Hashable:
    """What decides the :class:`MapFiles` of *directory* in *format*: the format
    and the identity of each file the constructor reads (the manifest, the IR,
    the read trace, and the format's map and trace).

    Raises:
        OSError, ValueError, KeyError, TypeError: If the set cannot be opened
            in *format*; :class:`MapFiles` itself says why.
    """
    manifest_path = directory / _MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    written = manifest["formats"][format]
    files = (
        manifest_path,
        directory / manifest["ir"],
        directory / manifest["read_trace"],
        directory / written["path"],
        directory / written["trace"],
    )
    return (format, tuple(_file_identity(f) for f in files))


class _SharedMaps:
    """Opened map sets by :func:`_set_key`, the most recently used last.

    One lock is held while a set is opened, so threads asking for the same one
    wait for a single read. Those asking for different sets wait for each
    other too, which costs little: parsing the XML holds the GIL.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[Hashable, MapFiles] = OrderedDict()
        self._lock = threading.Lock()
        if hasattr(os, "register_at_fork"):
            # A lock another thread held when the process forked would never
            # be released in the child.
            os.register_at_fork(after_in_child=self._renew_lock)

    def _renew_lock(self) -> None:
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, directory: Path, format: str) -> MapFiles:
        """The set at *directory* in *format*, opened when it is not held.

        The least recently used set is let go before another is opened, not
        after, so that no more than :func:`shared_maps_size` are ever held.
        """
        size = shared_maps_size()
        try:
            key = _set_key(directory, format)
        except (OSError, ValueError, KeyError, TypeError):
            # Not a set that opens in this format: let the constructor say why.
            return MapFiles(directory, format)
        with self._lock:
            held = self._entries.get(key)
            if held is not None:
                self._entries.move_to_end(key)
                return held
            while self._entries and len(self._entries) >= size:
                self._entries.popitem(last=False)
            map_files = MapFiles(directory, format)
            if size:
                self._entries[key] = map_files
            logger.info("opened map %s from %s", map_files.map_id, directory)
            return map_files

    def clear(self) -> None:
        """Let every set go."""
        with self._lock:
            self._entries.clear()


#: The process's shared map sets (:meth:`MapFiles.shared`).
_shared_maps = _SharedMaps()


class _GivenLanelet2:
    """A Lanelet2 map's lanelets and traffic lights, read for resolving lights.

    Only what that takes: each lanelet's outline, which lanelets follow it and
    its traffic-light regulatory elements (with the line strings they refer to).
    """

    def __init__(self, path: Path) -> None:
        root = ET.parse(path).getroot()
        xy: dict[str, tuple[float, float]] = {}
        for node in root.iter("node"):
            tags = _tags(node)
            if "local_x" in tags and "local_y" in tags:
                xy[node.get("id", "")] = (
                    float(tags["local_x"]),
                    float(tags["local_y"]),
                )
        ways = {
            way.get("id", ""): [nd.get("ref", "") for nd in way.iter("nd")]
            for way in root.iter("way")
        }
        relations = list(root.iter("relation"))
        #: Traffic-light element id -> the line strings it refers to (the lights).
        self.lights: dict[str, tuple[str, ...]] = {
            rel.get("id", ""): tuple(
                m.get("ref", "")
                for m in rel.iter("member")
                if m.get("role") == "refers"
            )
            for rel in relations
            if _tags(rel).get("subtype") == "traffic_light"
        }
        #: Lanelet id -> (outline ``(N, 2)``, centre-line length, its light elements).
        self.lanelets: dict[str, tuple[np.ndarray, float, tuple[str, ...]]] = {}
        #: The lanelets a vehicle drives on (:data:`_VEHICLE_SUBTYPES`).
        self.drivable: set[str] = set()
        starts: dict[tuple[int, int], list[str]] = defaultdict(list)
        ends: dict[str, np.ndarray] = {}
        for rel in relations:
            if _tags(rel).get("type") != "lanelet":
                continue
            members = {m.get("role"): m.get("ref", "") for m in rel.iter("member")}
            try:
                left = np.array([xy[n] for n in ways[members["left"]]])
                right = np.array([xy[n] for n in ways[members["right"]]])
            except KeyError:
                continue  # a lanelet without both bounds, or off the local frame
            # The right bound runs with the left.
            if np.linalg.norm(left[0] - right[-1]) + np.linalg.norm(
                left[-1] - right[0]
            ) < np.linalg.norm(left[0] - right[0]) + np.linalg.norm(
                left[-1] - right[-1]
            ):
                right = right[::-1]
            # And the lanelet runs the way Lanelet2 reads it: with its left bound
            # on the left, whichever order the ways are written in. A writer that
            # shares one way between lanes running opposite ways -- roadgen does --
            # writes a backward lane's bounds against its travel. Left bound on,
            # right bound back, the outline turns clockwise when the left bound is
            # on the left.
            if _signed_area(np.vstack([left, right[::-1]])) > 0:
                left, right = left[::-1], right[::-1]
            lanelet = rel.get("id", "")
            if _drivable(_tags(rel)):
                self.drivable.add(lanelet)
            rules = tuple(
                m.get("ref", "")
                for m in rel.iter("member")
                if m.get("role") == "regulatory_element" and m.get("ref") in self.lights
            )
            centre = (left[[0, -1]] + right[[0, -1]]) / 2
            length = 0.5 * (_length(left) + _length(right))
            self.lanelets[lanelet] = (np.vstack([left, right[::-1]]), length, rules)
            starts[_cell(centre[0])].append(lanelet)
            ends[lanelet] = centre[1]
        #: Each lanelet's outline's bounding box, ``(N, 4)``: min x, min y, max x, max y.
        self._ids = list(self.lanelets)
        self._boxes = np.array(
            [
                [*outline.min(axis=0), *outline.max(axis=0)]
                for outline, _, _ in self.lanelets.values()
            ]
        ).reshape(-1, 4)
        #: The drivable lanelets and their outlines' boxes, as :attr:`_boxes`.
        self._drivable_ids = [i for i in self._ids if i in self.drivable]
        self._drivable_box = np.array(
            [
                [*self.lanelets[i][0].min(axis=0), *self.lanelets[i][0].max(axis=0)]
                for i in self._drivable_ids
            ]
        ).reshape(-1, 4)
        #: Each drivable lanelet's outline as edges, from ``(_edge_ax, _edge_ay)``
        #: to ``(_edge_bx, _edge_by)``; lanelet ``k``'s are
        #: ``_edge_start[k]:_edge_start[k + 1]``.
        outlines = [self.lanelets[i][0] for i in self._drivable_ids]
        self._edge_start = np.cumsum([0] + [len(o) for o in outlines], dtype=np.intp)
        a = np.concatenate(outlines) if outlines else np.zeros((0, 2))
        b = (
            np.concatenate([np.roll(o, -1, axis=0) for o in outlines])
            if outlines
            else np.zeros((0, 2))
        )
        self._edge_ax, self._edge_ay = a[:, 0].copy(), a[:, 1].copy()
        self._edge_bx, self._edge_by = b[:, 0].copy(), b[:, 1].copy()
        #: The drivable lanelets' boxes by the cells they meet.
        self._grid = (
            _LaneletGrid(self._drivable_box, _EXTENT_CELL_M) if outlines else None
        )
        #: A light's stop point -> its lanelets and light elements; the points do
        #: not move, and every step asks again. The one thing that changes after
        #: the map is read; each entry is worked out from the map alone, so two
        #: threads filling one in at once write the same.
        self._resolved: dict[
            tuple[float, float], tuple[tuple[str, ...], tuple[str, ...]]
        ] = {}
        #: Lanelet id -> the lanelets that start where it ends.
        self.successors: dict[str, list[str]] = {}
        for lanelet, end in ends.items():
            cx, cy = _cell(end)
            near = [
                other
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for other in starts.get((cx + dx, cy + dy), ())
            ]
            self.successors[lanelet] = [
                other
                for other in near
                if other != lanelet
                and np.linalg.norm(self._start(other) - end) < _JOIN_M
            ]

    def roads_across(
        self, points: np.ndarray, normals: np.ndarray, reach_m: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The stretch of drivable road on each line ``points[k] + t * normals[k]``.

        ``(lo, hi)``, each ``(N,)``: the ``t`` where the stretch around
        ``t = 0`` starts and ends, within ``[-reach_m, reach_m]``; ``0`` both
        ways where a point is on none.

        Each line is crossed with the outline of every drivable lanelet whose
        box meets the box of the line's ``[-reach_m, reach_m]`` part (found
        through :attr:`_grid`); even-odd, the crossings pair up, in order, into
        the stretches inside each outline. Stretches that meet (lanelets side
        by side) are one. All lines' crossings are worked out in one pass.
        """
        n = len(points)
        lo_out = np.zeros(n)
        hi_out = np.zeros(n)
        if n == 0 or self._grid is None:
            return lo_out, hi_out
        px = points[:, 0]
        py = points[:, 1]
        nx = normals[:, 0]
        ny = normals[:, 1]
        # The box of each line's reach: its two ends, the lower and the higher.
        x0, y0 = px - reach_m * nx, py - reach_m * ny
        x1, y1 = px + reach_m * nx, py + reach_m * ny
        box_lo_x, box_hi_x = np.minimum(x0, x1), np.maximum(x0, x1)
        box_lo_y, box_hi_y = np.minimum(y0, y1), np.maximum(y0, y1)
        point, lanelet = self._grid.near(box_lo_x, box_lo_y, box_hi_x, box_hi_y)
        b = self._drivable_box[lanelet]
        meets = (
            (b[:, 0] <= box_hi_x[point])
            & (box_lo_x[point] <= b[:, 2])
            & (b[:, 1] <= box_hi_y[point])
            & (box_lo_y[point] <= b[:, 3])
        )
        point, lanelet = point[meets], lanelet[meets]
        if not len(point):
            return lo_out, hi_out
        # Every edge of every (point, lanelet) pair, pairs in order.
        first = self._edge_start[lanelet]
        count = self._edge_start[lanelet + 1] - first
        pair = np.repeat(np.arange(len(point)), count)
        ends = np.cumsum(count)
        edge = np.arange(len(pair)) - np.repeat(ends - count, count)
        edge += np.repeat(first, count)
        ax, ay = self._edge_ax[edge], self._edge_ay[edge]
        bx, by = self._edge_bx[edge], self._edge_by[edge]
        p = point[pair]
        epx, epy, enx, eny = px[p], py[p], nx[p], ny[p]
        # Which side of the line each end is on, half-open as the even-odd
        # point test is: an edge crosses when its ends are on different sides,
        # so a line through a vertex counts it once, however the vertex rounds.
        side_a = enx * (ay - epy) - eny * (ax - epx)
        side_b = enx * (by - epy) - eny * (bx - epx)
        hit = (side_a > 0.0) != (side_b > 0.0)
        pair, side_a, side_b = pair[hit], side_a[hit], side_b[hit]
        ax, ay, bx, by = ax[hit], ay[hit], bx[hit], by[hit]
        epx, epy, enx, eny = epx[hit], epy[hit], enx[hit], eny[hit]
        f = side_a / (side_a - side_b)
        qx = ax + f * (bx - ax)
        qy = ay + f * (by - ay)
        t = (qx - epx) * enx + (qy - epy) * eny
        # Each pair's crossings in order; the first with the second, the third
        # with the fourth, and so on (an odd last one pairs with none).
        order = np.lexsort((t, pair))
        pair, t = pair[order], t[order]
        crossings = np.bincount(pair, minlength=len(point))
        rank = np.arange(len(pair)) - np.repeat(
            np.cumsum(crossings) - crossings, crossings
        )
        starts = np.flatnonzero((rank % 2 == 0) & (rank + 1 < crossings[pair]))
        t0, t1 = t[starts], t[starts + 1]
        span_point = point[pair[starts]]
        # A stretch wholly beyond the reach is none; one running past it ends there.
        keep = ~((t1 < -reach_m) | (t0 > reach_m))
        t0, t1, span_point = t0[keep], t1[keep], span_point[keep]
        span_lo = np.where(-reach_m > t0, -reach_m, t0)
        span_hi = np.where(reach_m < t1, reach_m, t1)
        # Per point: its stretches, in order, merged where they meet.
        cuts = np.flatnonzero(np.diff(span_point)) + 1
        for k, los, his in zip(
            span_point[np.r_[0, cuts]].tolist(),
            np.split(span_lo, cuts),
            np.split(span_hi, cuts),
        ):
            lo_out[k], hi_out[k] = _stretch_at_zero(
                list(zip(los.tolist(), his.tolist())), reach_m
            )
        return lo_out, hi_out

    def _start(self, lanelet: str) -> np.ndarray:
        outline = self.lanelets[lanelet][0]
        return (outline[0] + outline[-1]) / 2

    def lanelets_at(self, point: tuple[float, float]) -> list[str]:
        """The lanelets whose outline holds ``point``."""
        x, y = point
        b = self._boxes
        near = np.flatnonzero(
            (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
        )
        return [
            self._ids[i] for i in near if _inside(point, self.lanelets[self._ids[i]][0])
        ]

    def rules_ahead(self, lanelets: Iterable[str]) -> list[str]:
        """The light elements of the first lanelets on or ahead that carry one.

        Each branch stops at its first lanelet with a light, or once
        ``_LIGHT_SEARCH_M`` of lanelets past ``lanelets`` lie behind it: a stop
        point sits near the end of its own lanelet, however long that is.
        """
        found: dict[str, None] = {}
        start = set(lanelets)
        # (lanelet, metres of lanelets between the start's end and it)
        queue = [(lanelet, 0.0) for lanelet in start]
        seen = set()
        while queue:
            lanelet, travelled = queue.pop(0)
            if lanelet in seen:
                continue
            seen.add(lanelet)
            _, length, rules = self.lanelets[lanelet]
            if rules:
                found.update(dict.fromkeys(rules))
                continue
            ahead = travelled if lanelet in start else travelled + length
            if ahead <= _LIGHT_SEARCH_M:
                queue += [(nxt, ahead) for nxt in self.successors[lanelet]]
        return list(found)

    def stop_lines(self, light: TrafficLight) -> list[StopLine]:
        """``light``'s stop points, named by this map's lanelets and elements."""
        points = []
        rules: dict[str, None] = {}
        for point in light.stop_points:
            p = (point.position_local.x, point.position_local.y)
            if p not in self._resolved:
                lanes = tuple(self.lanelets_at(p))
                self._resolved[p] = (lanes, tuple(self.rules_ahead(lanes)))
            lanes, ahead = self._resolved[p]
            rules.update(dict.fromkeys(ahead))
            points.append((point, lanes))
        rule_ids = tuple(rules)
        light_ids = tuple(
            dict.fromkeys(ref for rule in rule_ids for ref in self.lights[rule])
        )
        return [
            StopLine(
                traffic_light_id=light.opendrive_id,
                state=light.state,
                green_arrows=tuple(light.green_arrows),
                position_local=np.array(
                    [
                        point.position_local.x,
                        point.position_local.y,
                        point.position_local.z,
                    ],
                    dtype=np.float64,
                ),
                road_id=point.road_id,
                section_id=point.section_id,
                lane_id=point.lane_id,
                lane_ids=lanes,
                rule_ids=rule_ids,
                light_ids=light_ids,
            )
            for point, lanes in points
        ]


def _drivable(tags: dict[str, str]) -> bool:
    """Whether a lanelet with these tags is one a vehicle drives on."""
    vehicle = tags.get("participant:vehicle")
    if vehicle is not None:
        return vehicle == "yes"
    return tags.get("subtype", "road") in _VEHICLE_SUBTYPES


def _stretch_at_zero(
    spans: list[tuple[float, float]], reach_m: float
) -> tuple[float, float]:
    """Of a line's stretches inside lanelets, ``(t0, t1)``, the one around ``t = 0``.

    Lanelets side by side share a bound: their stretches meet, and are one.
    ``(0, 0)`` when none is around ``t = 0``.
    """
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


class _LaneletGrid:
    """Boxes by the square cells they meet, to find those near a query box fast.

    A box that meets a query box shares a cell with it: each cell holds every
    box that meets it, and a cell is ``floor((x - origin) / side)`` of each
    coordinate, which never decreases as the coordinate grows. So the boxes in
    a query's cells include every box that meets it; which of those do is the
    caller's to test, and the cells change nothing but how many it tests.

    Only cells that hold a box are kept. A query box over more cells than that
    is given every box, as is any box not finite, so no query costs more than
    testing every box would.
    """

    #: The most cells along either side: a wider map gets wider cells.
    _MAX_CELLS = 1 << 20

    def __init__(self, boxes: np.ndarray, side: float) -> None:
        self._boxes = len(boxes)
        finite = np.flatnonzero(np.isfinite(boxes).all(axis=1))
        #: The boxes every query is given: those the grid cannot place.
        self._always = np.setdiff1d(np.arange(len(boxes)), finite)
        placed = boxes[finite]
        self._origin = placed[:, :2].min(axis=0) if len(placed) else np.zeros(2)
        extent = float((placed[:, 2:] - self._origin).max()) if len(placed) else 0.0
        self._side = max(side, extent / (self._MAX_CELLS - 1))
        lo = self._cell_of(placed[:, 0], placed[:, 1]).astype(np.int64)
        hi = self._cell_of(placed[:, 2], placed[:, 3]).astype(np.int64)
        self._top = hi.max(axis=0) if len(placed) else np.zeros(2, dtype=np.int64)
        cells, rows = self._expand(lo, hi)
        order = np.lexsort((rows, cells))
        cells = cells[order]
        #: The cells that hold a box, ascending, and each one's boxes, ascending:
        #: cell ``_cells[k]`` holds ``_box[_start[k]:_start[k + 1]]``.
        self._cells, first = np.unique(cells, return_index=True)
        self._start = np.append(first, len(cells))
        self._box = finite[rows[order]]

    def _cell_of(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The ``(N, 2)`` cell of each point, as floats: unbounded, maybe infinite."""
        return np.floor((np.stack([x, y], axis=1) - self._origin) / self._side)

    def _expand(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every ``(cell id, row)`` with ``lo[row] <= cell <= hi[row]``, rows in order.

        ``lo`` and ``hi`` are ``int64`` (a cell id may pass ``2**31``); the counts
        and rows are ``intp``, which ``np.repeat`` and indexing take (``int32``
        under Pyodide, where ``int64`` counts are refused).
        """
        wide = hi - lo + 1
        many = (wide[:, 0] * wide[:, 1]).astype(np.intp)
        rows = np.repeat(np.arange(len(lo)), many)
        within = np.arange(len(rows)) - np.repeat(np.cumsum(many) - many, many)
        cx = lo[rows, 0] + within // wide[rows, 1]
        cy = lo[rows, 1] + within % wide[rows, 1]
        return cx * (self._top[1] + 1) + cy, rows

    def near(
        self, lo_x: np.ndarray, lo_y: np.ndarray, hi_x: np.ndarray, hi_y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(query, box)`` for each box sharing a cell with each query box, in
        order of query then box, each once. A query box with a coordinate that
        is not a number meets no box, as no comparison with it holds."""
        query = np.flatnonzero(
            ~(np.isnan(lo_x) | np.isnan(lo_y) | np.isnan(hi_x) | np.isnan(hi_y))
        )
        lo = self._cell_of(lo_x[query], lo_y[query])
        hi = self._cell_of(hi_x[query], hi_y[query])
        # A query box wholly off the grid meets no box in it; the rest are
        # clipped to it, and those over more cells than hold a box get every box.
        on = np.all(hi >= 0, axis=1) & np.all(lo <= self._top, axis=1)
        lo = np.clip(lo, 0, self._top)
        hi = np.clip(hi, 0, self._top)
        over = np.prod(hi - lo + 1, axis=1)
        wide = on & (over > len(self._cells))
        narrow = on & ~wide
        owners = [np.repeat(query[wide], self._boxes)]
        boxes = [np.tile(np.arange(self._boxes), int(wide.sum()))]
        cells, rows = self._expand(
            lo[narrow].astype(np.int64), hi[narrow].astype(np.int64)
        )
        k = np.searchsorted(self._cells, cells)
        held = k < len(self._cells)
        held[held] = self._cells[k[held]] == cells[held]
        k, rows = k[held], rows[held]
        first = self._start[k]
        count = self._start[k + 1] - first
        owners.append(np.repeat(query[narrow][rows], count))
        boxes.append(
            self._box[
                np.arange(int(count.sum()))
                - np.repeat(np.cumsum(count) - count, count)
                + np.repeat(first, count)
            ]
        )
        owners.append(np.repeat(query, len(self._always)))
        boxes.append(np.tile(self._always, len(query)))
        # int64: queries times boxes may pass what an int32 intp holds.
        key = np.unique(
            np.concatenate(owners).astype(np.int64) * self._boxes
            + np.concatenate(boxes)
        )
        # Back to intp: the caller counts and indexes with them.
        return (key // self._boxes).astype(np.intp), (key % self._boxes).astype(np.intp)


def _tags(element: ET.Element) -> dict[str, str]:
    return {t.get("k", ""): t.get("v", "") for t in element.iter("tag")}


def _length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _signed_area(polygon: np.ndarray) -> float:
    """The shoelace area of a closed ``(N, 2)`` outline: positive anticlockwise."""
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _cell(point: np.ndarray) -> tuple[int, int]:
    return (math.floor(point[0]), math.floor(point[1]))


def _inside(point: tuple[float, float], outline: np.ndarray) -> bool:
    """Even-odd test of ``point`` against the closed polygon ``outline``."""
    x, y = point
    xs, ys = outline[:, 0], outline[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    crosses = (ys > y) != (yn > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = xs + (y - ys) * (xn - xs) / (yn - ys)
    return bool(np.count_nonzero(crosses & (x < at)) % 2)
