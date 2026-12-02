"""A policy fed T4Scenes: :class:`T4SceneDriver`, a :class:`BaseDriver` like any other.

tier4/e2e-devkit wraps a trained model as a *T4 driver*
(``t4_e2e_devkit.driver.T4Driver``; ``AbstractT4Driver`` before it): a
``T4Scene`` goes in, an
ego-frame plan comes out, and the model is fed exactly the window it was
trained on.  :class:`T4SceneDriver` puts one behind the egodriver contract.
The runtime sends the rollout so far as a scene with every drive
(``CarlaRendererData.t4_scene``, ``driver.t4_scene``), and the map it
references once, as the map set's ``t4`` format; this class decodes both, hands
the scene to the T4 driver under the session's id, and returns its plan as a
:class:`DriveResult` like any other policy's.  The scene and the map are
tier4/T4Scene's exchange contract (``t4_scene.proto``, package
``t4scene.protobuf``), decoded with that repository's ``t4scene`` package.

Nothing else changes: the session still records every observation, so a
subclass can read ``ctx.session`` beside the scene, and a policy that does not
read scenes keeps subclassing :class:`BaseDriver` itself.

Needs ``t4scene`` (tier4/T4Scene, with its ``maps`` extra for a map),
imported when the first scene is decoded: this package does not depend on it.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from .driver import BaseDriver, DriveContext, DriveResult, SessionState, TurnIndicator
from .geometry import Pose, Trajectory

if TYPE_CHECKING:
    from .hdmap import MapFiles

__all__ = ["T4_MAP_FORMAT", "T4SceneDriver"]


def scene_proto() -> Any:
    """T4Scene's protobuf codec, ``t4scene.protobuf`` (tier4/T4Scene).

    Only that one: the devkit's earlier codecs (``t4_scene_proto``,
    ``t4_e2e_devkit.serialization.protobuf``) are another contract, package
    ``t4.devkit.experimental.v1`` with other field numbers, and would misread
    the scenes the runtime sends.
    """
    try:
        from t4scene import protobuf
    except ImportError as error:
        raise ImportError(
            "T4SceneDriver decodes scenes with the t4scene package (tier4/T4Scene): "
            "pip install 't4scene[maps] @ git+https://github.com/tier4/T4Scene.git@v0.1.0'"
        ) from error
    return protobuf


logger = logging.getLogger(__name__)

#: The devkit's public turn indicators that are commands here: disabled, left
#: and right, the same values as :class:`TurnIndicator`'s. Unknown and hazard
#: are no command.
_COMMANDS = frozenset(
    (TurnIndicator.DISABLE, TurnIndicator.ENABLE_LEFT, TurnIndicator.ENABLE_RIGHT)
)

#: The map set format holding the scene's map resource: a serialized T4Scene
#: ``MapResource`` (Lanelet2 OSM in Autoware's ``map`` frame).
T4_MAP_FORMAT = "t4"


class T4SceneDriver(BaseDriver):
    """Drives with a devkit T4 driver over the scene the runtime sends.

    Args:
        scene_driver: The model, as a ``t4_e2e_devkit.driver.T4Driver`` (or an
            ``AbstractT4Driver`` of an earlier devkit).
        map_dir: Your copy of the runtime's ``driver.map_dir``, where the scene's
            map resource is (the ``t4`` format); ``None`` for a model that reads
            no map.
        name: Reported as the policy's name; the T4 driver's own by default.

    The plan the T4 driver returns is in the ego frame of the scene's current
    row, the rig at ``time_now_us``; pose ``i`` is ``(i + 1)`` sampling
    intervals later.  A devkit ``Driver`` (tier4/e2e-devkit#141) returns it as
    its ``DriverOutput``'s ``planner_output``: the turn indicator is that
    output's ``turn_indicator`` (the devkit's public vocabulary, whose
    disabled / left / right are :class:`TurnIndicator`'s values; ``None`` or
    unknown is no command), and ``debug_scalars`` (a ``str -> float``
    mapping) its ``extra``'s.  An earlier ``T4Driver``'s output carries both
    in its ``extras``.  The result passes them on; the servicer drops a value
    of either it cannot send, keeping the plan.

    One drive at a time: a T4 driver holds a model and per-session state that
    concurrent drives would share.
    """

    map_format: str = T4_MAP_FORMAT

    def __init__(
        self,
        scene_driver: Any,
        *,
        map_dir: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        self.scene_driver = scene_driver
        self.map_dir = map_dir
        if name is None:
            # A T4Driver names itself with an attribute; an AbstractT4Driver
            # of an earlier devkit, with a method.
            named = scene_driver.name
            name = named() if callable(named) else named
        self.name = str(name)
        #: The map resources registered, one store for every map.
        self._store: Any = None
        #: Each map set's resource, read once, by map id.
        self._read: Dict[str, Any] = {}
        self._lock = threading.Lock()

    # -- sessions -------------------------------------------------------------

    def on_session_start(self, session: SessionState) -> None:
        self.scene_driver.start_session(session.uuid)

    def on_session_close(self, session: SessionState) -> None:
        self.scene_driver.close_session(session.uuid)

    # -- the decision -----------------------------------------------------------

    def drive(self, ctx: DriveContext) -> DriveResult:
        with self._lock:
            output = self.scene_driver.drive(
                self.scene(ctx), session_id=ctx.session.uuid
            )
        return self.result(output, ctx)

    def scene(self, ctx: DriveContext) -> Any:
        """The step's ``T4Scene``, its map resolved.

        Raises:
            RuntimeError: when the runtime sent no scene; it sends one only when
                asked to (``driver.t4_scene``).
        """
        payload = None if ctx.renderer_data is None else ctx.renderer_data.t4_scene
        if not payload:
            raise RuntimeError(
                f"{self.name} plans from T4Scenes, and this drive carries none: run the "
                "runtime with driver.t4_scene on"
            )
        codec = scene_proto()
        message = codec.t4_scene_pb2.T4Scene.FromString(payload)
        store = self._map_store(ctx.map)
        try:
            return codec.from_proto(message, map_resources=store)
        except KeyError as error:
            # The store keeps the most recent maps; one it let go is
            # registered again from the copy read.
            if ctx.map is None or "not registered" not in str(error):
                raise
            store.register(self._read[ctx.map.map_id])
            return codec.from_proto(message, map_resources=store)

    def result(self, output: Any, ctx: DriveContext) -> DriveResult:
        """A T4 driver's ``DriverOutput`` as the egodriver's result, in the rig frame."""
        trajectory, extras, indicator = self._plan_of(output)
        poses = np.asarray(trajectory.poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 3:
            raise ValueError(
                f"{self.name} returned poses of shape {poses.shape}, not (N, 3) x, y, heading"
            )
        step_us = int(
            round(float(trajectory.trajectory_sampling.interval_length) * 1e6)
        )
        if step_us <= 0:
            raise ValueError(
                f"{self.name} returned a plan sampled every {step_us} us; "
                "its poses would all be at the anchor"
            )
        plan = Trajectory.empty()
        for index, (x, y, yaw) in enumerate(poses, start=1):
            plan.append(
                ctx.time_now_us + index * step_us, Pose.from_xyz_yaw(x, y, 0.0, yaw)
            )
        return DriveResult(
            trajectory_in_rig=plan,
            turn_indicator=indicator,
            debug_scalars=dict(extras.get("debug_scalars") or {}),
        )

    def _plan_of(self, output: Any) -> tuple[Any, Dict[str, Any], Any]:
        """``(trajectory, extras, turn indicator)`` of either devkit's output."""
        if not hasattr(output, "planner_output"):
            # An earlier T4Driver's: the plan, and both values in its extras.
            extras = output.extras or {}
            return (
                output.trajectory,
                extras,
                extras.get("turn_indicator", TurnIndicator.NO_COMMAND),
            )
        planned = output.planner_output
        if planned is None:
            raise ValueError(
                f"{self.name} returned no plan: the egodriver contract carries plans, "
                "not control commands"
            )
        public = planned.turn_indicator
        commanded = TurnIndicator.NO_COMMAND
        if public is not None and int(public) in _COMMANDS:
            commanded = TurnIndicator(int(public))
        return planned.trajectory, dict(planned.extra or {}), commanded

    def _map_store(self, map_files: Optional["MapFiles"]) -> Any:
        """The store holding the step's map resource; ``None`` without a map set.

        Each set's resource is read and registered once: it does not change
        under its id.
        """
        if map_files is None:
            return None
        codec = scene_proto()
        if self._store is None:
            # Room for every map a server is likely to meet.
            self._store = codec.MapResourceStore(max_maps=64)
        if map_files.map_id not in self._read:
            resource = codec.t4_scene_pb2.MapResource.FromString(
                Path(map_files.path).read_bytes()
            )
            self._store.register(resource)
            self._read[map_files.map_id] = resource
            logger.info("registered the T4 map of %s", map_files.map_id)
        return self._store
