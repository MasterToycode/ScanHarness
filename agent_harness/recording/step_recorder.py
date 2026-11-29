"""Unified A–F per-step recorder for M4-2.2A (M4-2.2A Phase 4).

One loop step owns one directory (see :mod:`agent_harness.recording.schema`).
This module is the *only* writer of that directory: every artefact goes through
:mod:`agent_harness.recording.atomic` so a killed process cannot leave a
half-written file, and every artefact's SHA256 is recorded in ``step.json``.

Design rules
------------
* ``step.json`` is written **last** and is the only index: it lists every
  section file with its relative POSIX path, SHA256 and byte size.  Consumers
  (integrity validator, replay tools) must trust the index, not the directory
  listing.
* Nothing is invented.  A field the simulator/agent did not provide is either
  omitted or recorded as ``{"section", "item", "reason"}`` in ``unavailable``.
  Velocities, joint velocities, pose covariance and end-effector poses are
  typically ``None`` in this project and therefore end up there.
* Ground truth never enters the recording.  Any input mapping whose *key* is or
  contains ``ground_truth`` / ``gt_`` raises :class:`ValueError` (GT isolation);
  ``SensorFrame.poses.ground_truth`` is dropped without being read.
* NPZ payloads are written with a byte-deterministic zip layout (fixed entry
  timestamps), so writing the same arrays twice yields the same SHA256.  That
  is what makes the cross-step ``map_before``/``map_after`` chain checkable.

Attempt file layout (one decision attempt)
------------------------------------------
``decisions/attempt_NN/decision.json``   decision payload + ``attempt_index`` /
                                         ``fallback`` (+ ``rejected_reason``);
                                         ``based_on.snapshot_id`` is anchored to
                                         the explicit ``snapshot_id`` argument
                                         when the decision does not carry one.
``decisions/attempt_NN/request.json``    request payload (+ ``attempt_index``)
``decisions/attempt_NN/response.json``   response payload (+ ``reasoning_config``)
``decisions/attempt_NN/candidates.json`` candidate pool / list
``decisions/attempt_NN/tools.json``      ``{"tool_calls": [...], "count": n}``
``decisions/attempt_NN/validation.json`` validator output (must carry ``ok``)
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import io
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..decisions import iter_key_paths
from . import atomic, schema
from .ids import EpisodeIdSpace

STEP_RECORDER_VERSION = "m4-2.2a.step-recorder.1"

#: Key fragments that mark ground-truth payloads (GT isolation, hard rule).
_GT_KEY_FRAGMENTS = ("ground_truth", "gt_")
_GT_KEY_EXACT = ("gt",)

#: Fixed timestamp for every NPZ zip member: reproducible bytes for identical
#: arrays, which is required by the step-to-step map chain check.
_NPZ_DATE_TIME = (1980, 1, 1, 0, 0, 0)

#: Array key order inside a map NPZ (canonical, used for the content hash).
_MAP_ARRAY_KEYS = ("state", "dirs", "done", "lo_m", "dims", "res_m")

#: Fields accepted through the ``attempt=`` mapping shortcut.
_ATTEMPT_FIELDS = (
    "attempt_index",
    "decision",
    "snapshot_id",
    "request",
    "response",
    "reasoning_config",
    "tool_calls",
    "validation",
    "rejected_reason",
    "candidates",
    "fallback",
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping or an object (duck-typed contract)."""

    if value is None:
        return default
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _to_jsonable(value: Any) -> Any:
    """Convert arrays/objects/paths into JSON-friendly structures."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [_to_jsonable(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "as_dict") and callable(value.as_dict):
        return _to_jsonable(value.as_dict())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _to_jsonable(value.tolist())
    return str(value)


def _gt_key_hits(payload: Any) -> list[str]:
    """Return the dotted paths of ground-truth-looking keys (empty == clean)."""

    hits: list[str] = []
    for path, key, _ in iter_key_paths(payload):
        lowered = key.lower()
        if lowered in _GT_KEY_EXACT or any(
            fragment in lowered for fragment in _GT_KEY_FRAGMENTS
        ):
            hits.append(path)
    return hits


def _assert_clean_jsonable(data: Any, *, where: str) -> None:
    hits = _gt_key_hits(data)
    if hits:
        raise ValueError(
            f"ground-truth keys are forbidden in {where} (GT isolation): "
            + ", ".join(sorted(hits))
        )


def assert_no_ground_truth(payload: Any, *, where: str = "payload") -> None:
    """Raise ``ValueError`` if any mapping key looks like ground truth."""

    _assert_clean_jsonable(_to_jsonable(payload), where=where)


def _pose_matrix(value: Any) -> np.ndarray | None:
    """4x4 float64 matrix from a ``Transform``, an array or ``None``."""

    if value is None:
        return None
    matrix = getattr(value, "matrix", None)
    if callable(matrix):
        array = np.asarray(matrix(), dtype=np.float64)
    else:
        array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"a pose must be 4x4, got shape {array.shape}")
    return array


def _intrinsics_dict(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    out: dict[str, float] = {}
    for name in ("fx", "fy", "cx", "cy", "width", "height"):
        item = _field(value, name)
        if item is None:
            return None
        out[name] = float(item)
    return out


def _yaw_from_matrix(matrix: np.ndarray) -> float:
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def _map_arrays(value: Any, *, what: str) -> dict[str, np.ndarray] | None:
    """Extract the canonical voxel-map arrays from a VoxelMap or a mapping."""

    if value is None:
        return None
    state = _field(value, "state")
    dirs = _field(value, "dirs")
    done = _field(value, "done")
    if state is None or dirs is None or done is None:
        raise TypeError(f"{what} must expose state/dirs/done (VoxelMap or mapping)")
    lo = _field(value, "lo", _field(value, "lo_m"))
    dims = _field(value, "dims")
    res = _field(value, "res", _field(value, "res_m"))
    if lo is None or dims is None or res is None:
        raise TypeError(f"{what} must expose lo/dims/res (VoxelMap or mapping)")
    arrays = {
        "state": np.asarray(state, dtype=np.uint8).reshape(-1),
        "dirs": np.asarray(dirs, dtype=np.uint32).reshape(-1),
        "done": np.asarray(done, dtype=np.uint8).reshape(-1),
        "lo_m": np.asarray(lo, dtype=np.float64).reshape(3),
        "dims": np.asarray(dims, dtype=np.int32).reshape(3),
        "res_m": np.asarray(float(res), dtype=np.float64).reshape(1),
    }
    n = int(arrays["state"].size)
    for key in ("dirs", "done"):
        if int(arrays[key].size) != n:
            raise ValueError(f"{what}: {key} has {arrays[key].size} entries, expected {n}")
    expected = int(np.prod(arrays["dims"], dtype=np.int64))
    if expected != n:
        raise ValueError(f"{what}: dims {arrays['dims'].tolist()} imply {expected} voxels, got {n}")
    return arrays


def _map_content_hash(arrays: Mapping[str, np.ndarray]) -> str:
    """Canonical digest of the map payload (labels + dtype + shape + bytes)."""

    digest = hashlib.sha256()
    for key in _MAP_ARRAY_KEYS:
        if key not in arrays:
            continue
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("ascii"))
        digest.update(b"|")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"|")
        digest.update(str(array.shape).encode("ascii"))
        digest.update(b"|")
        digest.update(array.tobytes(order="C"))
        digest.update(b";")
    return digest.hexdigest()


def _map_delta(
    before: Mapping[str, np.ndarray],
    after: Mapping[str, np.ndarray],
    *,
    map_version_before: int | None,
    map_version_after: int | None,
) -> dict[str, np.ndarray]:
    """Changed voxels only: flat indices plus before/after values."""

    if before["state"].shape != after["state"].shape:
        raise ValueError("map_before and map_after have different voxel counts")
    changed = np.zeros(before["state"].shape[0], dtype=bool)
    for key in ("state", "dirs", "done"):
        changed |= before[key] != after[key]
    index = np.flatnonzero(changed).astype(np.int64)
    arrays: dict[str, np.ndarray] = {
        "changed_index": index,
        "state_before": before["state"][index],
        "state_after": after["state"][index],
        "dirs_before": before["dirs"][index],
        "dirs_after": after["dirs"][index],
        "done_before": before["done"][index],
        "done_after": after["done"][index],
        "map_version_before": np.asarray(
            -1 if map_version_before is None else int(map_version_before), dtype=np.int64
        ).reshape(1),
        "map_version_after": np.asarray(
            -1 if map_version_after is None else int(map_version_after), dtype=np.int64
        ).reshape(1),
    }
    return arrays


def _npz_bytes(arrays: Mapping[str, np.ndarray], *, compress: bool) -> bytes:
    """Deterministic NPZ bytes (fixed zip timestamps, no pickle)."""

    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=compression, allowZip64=True) as archive:
        for name in sorted(arrays):
            array = np.ascontiguousarray(arrays[name])
            payload = io.BytesIO()
            np.lib.format.write_array(payload, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_NPZ_DATE_TIME)
            info.compress_type = compression
            archive.writestr(info, payload.getvalue())
    return buffer.getvalue()


def _write_bytes_atomic(path: Path, data: bytes) -> str:
    """Atomic byte write; returns the SHA256 of the written bytes.

    ``atomic.write_json_atomic`` writes bytes verbatim when handed bytes (its
    ``(bytes, bytearray)`` branch), so it doubles as the atomic payload writer
    here and keeps the tmp+fsync+replace discipline in one place.
    """

    return atomic.write_json_atomic(path, data)


def _validation_ok(validation: Any) -> bool | None:
    """Best-effort ``ok`` flag of a validator output (``None`` when unknown)."""

    if validation is None:
        return None
    if isinstance(validation, Mapping):
        value = validation.get("ok")
        return None if value is None else bool(value)
    value = getattr(validation, "ok", None)
    if isinstance(value, bool):
        return value
    if hasattr(validation, "as_dict") and callable(validation.as_dict):
        return _validation_ok(validation.as_dict())
    return None


# --------------------------------------------------------------------------- #
# recorder
# --------------------------------------------------------------------------- #
class StepRecorder:
    """Owns ``<root>/steps/step_NNNN/`` for one episode."""

    def __init__(
        self,
        root: str | Path,
        *,
        episode_id: str,
        run_id: str | None,
        ids: EpisodeIdSpace | None = None,
        map_store: Any = None,
        compress: bool = True,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.episode_id = str(episode_id)
        self.run_id = None if run_id is None else str(run_id)
        self.ids = (
            ids
            if ids is not None
            else EpisodeIdSpace(episode_id=self.episode_id, run_id=self.run_id)
        )
        if self.ids.episode_id != self.episode_id:
            raise ValueError(
                f"ids.episode_id {self.ids.episode_id!r} != episode_id {self.episode_id!r}"
            )
        self.map_store = map_store
        self.compress = bool(compress)
        self._open: dict[int, StepHandle] = {}

    # -- lifecycle -----------------------------------------------------
    def begin(self, step: int) -> "StepHandle":
        step = int(step)
        if step < 0:
            raise ValueError("step must be >= 0")
        if step in self._open:
            raise RuntimeError(f"step {step} is already being recorded")
        index_path = self.root / self.ids.record_relpath(step, schema.STEP_INDEX_FILE)
        if index_path.exists():
            raise RuntimeError(
                f"step {step} was already finalized at {index_path.as_posix()!r}"
            )
        handle = StepHandle(self, step)
        self._open[step] = handle
        return handle

    def handles(self) -> tuple[int, ...]:
        return tuple(sorted(self._open))

    def _release(self, step: int) -> None:
        self._open.pop(int(step), None)


class StepHandle:
    """Records sections A–F of one loop step, then finalises ``step.json``."""

    def __init__(self, recorder: StepRecorder, step: int) -> None:
        self.recorder = recorder
        self.step = int(step)
        self.source = recorder  # explicit alias (recorder.ids / recorder.root)
        self.step_dir = Path(self._abs(schema.STEP_INDEX_FILE)).parent
        self.step_dir.mkdir(parents=True, exist_ok=True)
        self.started_utc = _utc_now()

        self._sections: dict[str, dict[str, dict[str, Any]] | None] = {
            key: None for key in schema.SECTION_KEYS
        }
        self._unavailable: list[dict[str, str]] = []
        self._observation_ids: list[str] = []
        self._decision_ids: list[str] = []
        self._executions: list[str] = []
        self._attempt_indices: set[int] = set()
        self._snapshot_id: str | None = None
        self._frame_id: str | None = None
        self._versions: dict[str, int | None] = {
            "map": None,
            "env": None,
            "state": None,
            "evidence": None,
        }
        self._finalized = False

    # -- paths / bookkeeping ------------------------------------------
    def _rel(self, name: str) -> str:
        return self.recorder.ids.record_relpath(self.step, name)

    def _abs(self, name: str) -> Path:
        return self.recorder.root / self._rel(name)

    def _require_open(self) -> None:
        if self._finalized:
            raise RuntimeError(f"step {self.step} is already finalized")

    def _unavailable_entry(self, section: str, item: str, reason: str) -> None:
        entry = {"section": str(section), "item": str(item), "reason": str(reason)}
        if entry not in self._unavailable:
            self._unavailable.append(entry)

    def _track(self, section: str, relpath: str, *, sha256: str, kind: str) -> None:
        bucket = self._sections[section]
        if bucket is None:
            bucket = self._sections[section] = {}
        path = self.recorder.root / relpath
        bucket[relpath] = {
            "sha256": str(sha256),
            "bytes": int(path.stat().st_size),
            "kind": kind,
        }

    def _write_json(self, section: str, name: str, payload: Any, *, where: str) -> str:
        data = _to_jsonable(payload)
        _assert_clean_jsonable(data, where=where)
        relpath = self._rel(name)
        digest = atomic.write_json_atomic(self.recorder.root / relpath, data)
        self._track(section, relpath, sha256=digest, kind="json")
        return relpath

    def _write_npz(
        self, section: str, name: str, arrays: Mapping[str, Any], *, where: str
    ) -> str | None:
        clean: dict[str, np.ndarray] = {}
        for key, value in arrays.items():
            if value is None:
                continue
            clean[str(key)] = np.asarray(value)
        if not clean:
            return None
        _assert_clean_jsonable({key: None for key in clean}, where=where)
        relpath = self._rel(name)
        data = _npz_bytes(clean, compress=self.recorder.compress)
        digest = _write_bytes_atomic(self.recorder.root / relpath, data)
        self._track(section, relpath, sha256=digest, kind="npz")
        return relpath

    # -- A: observation ------------------------------------------------
    def record_observation(
        self,
        observation_bundle: Any = None,
        *,
        observation_id: str,
        frame_id: str,
        sensor_frame: Any = None,
        raw: Any = None,
    ) -> dict[str, Any]:
        """Record the sensor payload for this step.

        ``sensor/observation.npz`` carries whatever the frame has (``rgb``,
        ``depth``, ``target_mask``, ``intrinsics`` = fx,fy,cx,cy,width,height
        and the ``pose_planned`` / ``pose_actual`` / ``pose_mapping`` 4x4
        matrices).  The oracle pose is never read.
        """

        self._require_open()
        oid = str(observation_id)
        fid = str(frame_id)
        if oid in self._observation_ids:
            raise ValueError(f"duplicate observation id {oid!r} in step {self.step}")
        self._observation_ids.append(oid)
        if self._frame_id is None:
            self._frame_id = fid

        sensor = sensor_frame if sensor_frame is not None else _field(observation_bundle, "sensor")
        if sensor is None:
            if raw is None:
                self._unavailable_entry(
                    "observation", "sensor_frame", "no sensor frame or observation bundle supplied"
                )
                return {"observation_id": oid, "frame_id": fid, "files": {}}
            self._unavailable_entry(
                "observation", "sensor_frame", "only a raw payload was supplied"
            )

        arrays: dict[str, Any] = {}
        intrinsics = _intrinsics_dict(_field(sensor, "intrinsics"))
        poses: dict[str, np.ndarray] = {}
        if sensor is not None:
            arrays["rgb"] = _field(sensor, "rgb")
            arrays["depth"] = _field(sensor, "depth")
            arrays["target_mask"] = _field(sensor, "target_mask")
            if intrinsics is None:
                self._unavailable_entry("observation", "intrinsics", "sensor frame has no complete intrinsics")
            else:
                arrays["intrinsics"] = np.array(
                    [
                        intrinsics["fx"],
                        intrinsics["fy"],
                        intrinsics["cx"],
                        intrinsics["cy"],
                        intrinsics["width"],
                        intrinsics["height"],
                    ],
                    dtype=np.float64,
                )
            pose_set = _field(sensor, "poses")
            for role in ("planned", "actual", "mapping"):
                matrix = _pose_matrix(_field(pose_set, role))
                if matrix is None:
                    if role != "planned":
                        self._unavailable_entry(
                            "observation", f"poses.{role}", f"frame has no {role} pose"
                        )
                    continue
                poses[role] = matrix
                arrays[f"pose_{role}"] = matrix

        quality = _to_jsonable(_field(sensor, "quality"))
        frame_age = _field(raw, "frame_age_steps")
        if frame_age is None:
            frame_age = _field(sensor, "frame_age_steps")
        if frame_age is None:
            frame_age = _field(observation_bundle, "frame_age_steps")
        if frame_age is None:
            self._unavailable_entry(
                "observation", "frame_age_steps", "neither the sensor frame nor the bundle reports frame age"
            )

        npz_rel = self._write_npz("observation", schema.OBSERVATION_NPZ, arrays, where="observation.npz")

        for key, item, reason in (
            ("rgb", "rgb", "sensor frame has no rgb image"),
            ("depth", "depth", "sensor frame has no depth image"),
            ("target_mask", "target_mask", "sensor frame has no target mask"),
        ):
            if arrays.get(key) is None:
                self._unavailable_entry("observation", item, reason)

        bundle_camera = _pose_matrix(_field(observation_bundle, "camera_pose"))
        cloud = _field(observation_bundle, "accumulated_target_cloud")
        meta = {
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "observation_id": oid,
            "frame_id": fid,
            "simulation_frame_id": _field(sensor, "simulation_frame_id"),
            "timestamp_s": _field(sensor, "timestamp"),
            "valid": bool(_field(sensor, "observation_valid", False)),
            "invalid_reason": _field(sensor, "invalid_reason"),
            "quality": quality,
            "frame_age_steps": None if frame_age is None else int(frame_age),
            "depth_valid_pixels": _field(sensor, "depth_valid_pixels"),
            "target_valid_pixels": _field(sensor, "target_valid_pixels"),
            "target_mask_source": _field(sensor, "target_mask_source"),
            "intrinsics": intrinsics,
            "intrinsics_order": ["fx", "fy", "cx", "cy", "width", "height"],
            "poses_recorded": sorted(poses),
            "camera_pose_world_optical": None if bundle_camera is None else bundle_camera,
            "accumulated_target_points": None if cloud is None else int(len(cloud)),
            "raw": raw,
        }
        json_rel = self._write_json(
            "observation", schema.OBSERVATION_JSON, meta, where="observation.json"
        )
        return {
            "observation_id": oid,
            "frame_id": fid,
            "files": {"npz": npz_rel, "json": json_rel},
            "shapes": {
                key: list(np.asarray(value).shape)
                for key, value in arrays.items()
                if value is not None
            },
        }

    # -- B: robot ------------------------------------------------------
    def record_robot(self, robot_sensor_state: Any = None, *, observation: Any = None) -> dict[str, Any]:
        """Record ``robot/robot.json`` (base/arm/camera/transforms/velocity/...)."""

        self._require_open()
        if robot_sensor_state is None and observation is None:
            self._unavailable_entry("robot", "state", "no robot state or observation supplied")
            return {"written": None}

        if robot_sensor_state is not None:
            payload, missing = self._robot_from_state(robot_sensor_state)
        else:
            payload, missing = self._robot_from_observation(observation)
        for item, reason in missing:
            self._unavailable_entry("robot", item, reason)
        payload["unavailable"] = [
            entry["item"] for entry in self._unavailable if entry["section"] == "robot"
        ]
        payload["episode_id"] = self.recorder.episode_id
        payload["run_id"] = self.recorder.run_id
        payload["step"] = self.step
        relpath = self._write_json("robot", schema.ROBOT_JSON, payload, where="robot.json")
        return {"written": relpath, "unavailable": list(payload["unavailable"])}

    def _robot_from_state(self, state: Any) -> tuple[dict[str, Any], list[tuple[str, str]]]:
        data = _to_jsonable(state.as_dict())
        base = dict(data.get("base_pose") or {})
        arm = dict(data.get("arm") or {})
        camera = dict(data.get("camera") or {})
        meta = dict(data.get("meta") or {})
        declared = [str(item) for item in (data.get("unavailable") or ())]
        for item in declared:
            self._unavailable_entry(
                "robot", item, "declared unavailable by the robot-sensor layer"
            )
        missing: list[tuple[str, str]] = []
        payload = {
            "source": "robot_sensor_state",
            "layer_status": meta.get("status"),
            "base": {
                "position_m": base.get("position_m"),
                "yaw_rad": base.get("yaw_rad"),
                "matrix_world_base": base.get("matrix_world_base"),
            },
            "arm": {
                "joint_positions_rad": arm.get("joint_positions_rad"),
                "end_effector_pose_world": arm.get("end_effector_pose_world"),
                "joint_limit_margin_rad": arm.get("joint_limit_margin_rad"),
            },
            "camera": camera,
            "transforms": data.get("transforms") or {},
            "commanded": data.get("commanded_camera_pose_world_optical"),
            "velocity": {
                "base_linear_mps": base.get("linear_velocity_mps"),
                "base_angular_radps": base.get("angular_velocity_radps"),
                "joint_radps": arm.get("joint_velocities_radps"),
            },
            "execution": {
                "status": data.get("execution_status"),
                "last": data.get("last_execution") or {},
            },
            "consistency": data.get("consistency") or {},
            "pose_uncertainty_m": data.get("pose_uncertainty_m"),
        }
        checks = (
            (("velocity", "base_linear_mps"), "base_velocity_mps", "simulator does not measure base linear velocity"),
            (("velocity", "base_angular_radps"), "base_angular_velocity_radps", "simulator does not measure base angular velocity"),
            (("velocity", "joint_radps"), "joint_velocities_radps", "simulator does not measure joint velocities"),
            (("arm", "end_effector_pose_world"), "ee_pose_world", "no forward-kinematics chain available"),
            (("commanded",), "commanded_camera_pose", "no commanded pose recorded for this step"),
            (("pose_uncertainty_m",), "pose_uncertainty_m", "simulator reports no pose covariance"),
        )
        for path, item, reason in checks:
            if item in declared:
                continue
            if _dig(payload, path) is None:
                missing.append((item, reason))
        version = meta.get("version")
        if version is not None:
            self._versions["state"] = int(version)
        return payload, missing

    def _robot_from_observation(self, observation: Any) -> tuple[dict[str, Any], list[tuple[str, str]]]:
        bundle = observation
        robot = _field(bundle, "robot")
        sensor = _field(bundle, "sensor")
        base_matrix = _pose_matrix(_field(robot, "base_pose"))
        camera_matrix = _pose_matrix(_field(robot, "camera_pose"))
        if camera_matrix is None:
            camera_matrix = _pose_matrix(_field(bundle, "camera_pose"))
        joints = _field(robot, "joint_positions_rad")
        intrinsics = _intrinsics_dict(_field(sensor, "intrinsics"))
        actual = _pose_matrix(_field(_field(sensor, "poses"), "actual"))
        consistency: dict[str, Any] = {}
        if camera_matrix is not None and actual is not None:
            delta = float(np.max(np.abs(camera_matrix - actual)))
            consistency = {"camera_pose_vs_sensor_actual_max_abs_delta_m": delta, "ok": bool(delta < 1e-6)}
        depth = _field(sensor, "depth")
        depth_ratio = None
        if depth is not None:
            size = int(np.asarray(depth).size)
            if size:
                depth_ratio = float(_field(sensor, "depth_valid_pixels", 0)) / float(size)
        payload = {
            "source": "observation_bundle",
            "base": {
                "position_m": None if base_matrix is None else base_matrix[:3, 3].tolist(),
                "yaw_rad": None if base_matrix is None else _yaw_from_matrix(base_matrix),
                "matrix_world_base": None if base_matrix is None else base_matrix,
            },
            "arm": {
                "joint_positions_rad": None if joints is None else np.asarray(joints, dtype=np.float64).tolist(),
                "end_effector_pose_world": None,
                "joint_limit_margin_rad": None,
            },
            "camera": {
                "pose_world_optical": camera_matrix,
                "intrinsics": intrinsics,
                "timestamp_s": _field(sensor, "timestamp"),
                "observation_valid": bool(_field(sensor, "observation_valid", False)),
                "frame_age_steps": None,
                "depth_valid_ratio": depth_ratio,
            },
            "transforms": {},
            "commanded": None,
            "velocity": {"base_linear_mps": None, "base_angular_radps": None, "joint_radps": None},
            "execution": {
                "status": _field(_field(bundle, "previous_action_result"), "execution_status"),
                "last": _field(bundle, "previous_action_result") or {},
            },
            "consistency": consistency,
            "pose_uncertainty_m": None,
        }
        missing = [
            ("base_pose_world", "observation bundle carries no robot base pose") if base_matrix is None else None,
            ("camera_pose_world_optical", "observation bundle carries no robot camera pose") if camera_matrix is None else None,
            ("base_velocity_mps", "simulator does not measure base linear velocity"),
            ("base_angular_velocity_radps", "simulator does not measure base angular velocity"),
            ("joint_velocities_radps", "simulator does not measure joint velocities"),
            ("ee_pose_world", "no forward-kinematics chain available"),
            ("commanded_camera_pose", "no commanded pose recorded for this step"),
            ("pose_uncertainty_m", "simulator reports no pose covariance"),
            ("frame_age_steps", "observation bundle does not report frame age"),
        ]
        return payload, [item for item in missing if item is not None]

    # -- C: reconstruction --------------------------------------------
    def record_reconstruction(
        self,
        *,
        map_before: Any = None,
        map_after: Any = None,
        camera_points: Any = None,
        world_points: Any = None,
        delta: Any = None,
        evidence: Any = None,
        observation_quality: Any = None,
        map_version_before: int | None = None,
        map_version_after: int | None = None,
    ) -> dict[str, Any]:
        """Record maps, cloud, delta, evidence and the quality sidecar."""

        self._require_open()
        supplied_anything = any(
            value is not None
            for value in (
                map_before,
                map_after,
                camera_points,
                world_points,
                delta,
                evidence,
                observation_quality,
                map_version_before,
                map_version_after,
            )
        )
        if not supplied_anything:
            self._unavailable_entry(
                "reconstruction", "section", "no reconstruction data supplied for this step"
            )
            return {"json": None, "map_before": None, "map_after": None, "delta": None, "clouds": None, "n_changed": None}
        before = _map_arrays(map_before, what="map_before")
        after = _map_arrays(map_after, what="map_after")
        before_rel = self._write_npz(
            "reconstruction", schema.MAP_BEFORE_NPZ, before or {}, where="map_before.npz"
        )
        after_rel = self._write_npz(
            "reconstruction", schema.MAP_AFTER_NPZ, after or {}, where="map_after.npz"
        )

        delta_arrays: dict[str, np.ndarray] | None = None
        delta_source = None
        if delta is not None:
            if isinstance(delta, Mapping) and "changed_index" in delta:
                delta_arrays = {str(k): np.asarray(v) for k, v in delta.items()}
                delta_source = "supplied"
            else:
                delta_arrays = _map_arrays(delta, what="delta")
                delta_source = "supplied_map"
        elif before is not None and after is not None:
            delta_arrays = _map_delta(
                before,
                after,
                map_version_before=map_version_before,
                map_version_after=map_version_after,
            )
            delta_source = "computed_from_maps"
        elif self.recorder.map_store is not None:
            delta_arrays = self._delta_from_store(map_version_before, map_version_after)
            delta_source = "computed_from_map_store" if delta_arrays is not None else None
        delta_rel = self._write_npz(
            "reconstruction", schema.MAP_DELTA_NPZ, delta_arrays or {}, where="delta.npz"
        )

        clouds = {
            "camera_points": None if camera_points is None else np.asarray(camera_points),
            "world_points": None if world_points is None else np.asarray(world_points),
        }
        clouds_rel = self._write_npz(
            "reconstruction", schema.CLOUDS_NPZ, clouds, where="clouds.npz"
        )

        if map_version_after is not None:
            self._versions["map"] = int(map_version_after)
        elif map_version_before is not None:
            self._versions["map"] = int(map_version_before)

        evidence_doc = None
        if evidence is not None:
            evidence_doc = _to_jsonable(evidence)
            version = _field(evidence, "map_version")
            if version is not None:
                self._versions["evidence"] = int(version)

        if before_rel is None:
            self._unavailable_entry("reconstruction", "map_before", "no map_before supplied for this step")
        if after_rel is None:
            self._unavailable_entry("reconstruction", "map_after", "no map_after supplied for this step")
        if delta_rel is None:
            self._unavailable_entry(
                "reconstruction", "delta", "no delta supplied and it could not be derived"
            )
        if clouds_rel is None:
            self._unavailable_entry("reconstruction", "clouds", "no camera/world points supplied")
        if evidence_doc is None:
            self._unavailable_entry("reconstruction", "evidence", "no reconstruction evidence supplied")
        if observation_quality is None:
            self._unavailable_entry(
                "reconstruction", "observation_quality", "no quality gate result supplied"
            )

        doc = {
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "map_version_before": None if map_version_before is None else int(map_version_before),
            "map_version_after": None if map_version_after is None else int(map_version_after),
            "map_before": _array_summary(before_rel, before),
            "map_after": _array_summary(after_rel, after),
            "delta": _delta_summary(delta_rel, delta_arrays, delta_source),
            "clouds": {
                "file": clouds_rel,
                "n_camera_points": None if camera_points is None else int(len(camera_points)),
                "n_world_points": None if world_points is None else int(len(world_points)),
            },
            "evidence": evidence_doc,
            "observation_quality": _to_jsonable(observation_quality),
            "unavailable": [
                entry["item"] for entry in self._unavailable if entry["section"] == "reconstruction"
            ],
        }
        json_rel = self._write_json(
            "reconstruction", schema.RECON_JSON, doc, where="reconstruction.json"
        )
        return {
            "json": json_rel,
            "map_before": before_rel,
            "map_after": after_rel,
            "delta": delta_rel,
            "clouds": clouds_rel,
            "n_changed": None if delta_arrays is None else int(np.asarray(delta_arrays["changed_index"]).size),
        }

    def _delta_from_store(
        self, map_version_before: int | None, map_version_after: int | None
    ) -> dict[str, np.ndarray] | None:
        """Optional convenience: derive the delta from an injected map store."""

        if map_version_before is None or map_version_after is None:
            return None
        loader = getattr(self.recorder.map_store, "load_target", None)
        if not callable(loader):
            return None
        try:
            before = _map_arrays(loader(int(map_version_before)), what="map_store.before")
            after = _map_arrays(loader(int(map_version_after)), what="map_store.after")
        except Exception:  # a store that cannot serve this range is not an error here
            return None
        if before is None or after is None:
            return None
        return _map_delta(
            before,
            after,
            map_version_before=map_version_before,
            map_version_after=map_version_after,
        )

    # -- D: environment ------------------------------------------------
    def record_environment(
        self, env_snapshot: Any = None, *, env_version: int, occupancy: Any = None
    ) -> dict[str, Any]:
        """Record the environment layer snapshot and optional occupancy array."""

        self._require_open()
        version = int(env_version)
        self._versions["env"] = version
        if env_snapshot is None and occupancy is None:
            self._unavailable_entry(
                "environment", "section", "no environment snapshot or occupancy supplied"
            )
            return {"json": None, "npz": None, "env_version": version}
        npz_rel = None
        if occupancy is not None:
            if isinstance(occupancy, Mapping) and set(occupancy) == {"occupancy"}:
                arrays = {"occupancy": np.asarray(occupancy["occupancy"])}
            elif isinstance(occupancy, Mapping) and "state" in occupancy:
                arrays = dict(_map_arrays(occupancy, what="occupancy") or {})
                arrays["env_version"] = np.asarray(version, dtype=np.int64).reshape(1)
            else:
                arrays = {"occupancy": np.asarray(occupancy)}
            npz_rel = self._write_npz("environment", schema.ENV_NPZ, arrays, where="environment.npz")
        if env_snapshot is None:
            self._unavailable_entry("environment", "snapshot", "no environment layer snapshot supplied")
        if npz_rel is None:
            self._unavailable_entry("environment", "occupancy", "no occupancy array supplied")

        snapshot_doc = None if env_snapshot is None else _to_jsonable(env_snapshot)
        snapshot_version = _field(_field(env_snapshot, "meta"), "version")
        doc = {
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "env_version": version,
            "snapshot_version": None if snapshot_version is None else int(snapshot_version),
            "version_match": None if snapshot_version is None else bool(int(snapshot_version) == version),
            "snapshot": snapshot_doc,
            "occupancy": {
                "file": npz_rel,
                "unknown_included": True,
            },
            "unavailable": [
                entry["item"] for entry in self._unavailable if entry["section"] == "environment"
            ],
        }
        json_rel = self._write_json(
            "environment", schema.ENV_JSON, doc, where="environment.json"
        )
        return {"json": json_rel, "npz": npz_rel, "env_version": version}

    # -- quality / multires (M4-2.3A) ---------------------------------
    def record_quality(self, report: Any, *, evidence_version: int | None = None) -> dict[str, Any]:
        """Record the per-observation quality report (estimator output)."""

        self._require_open()
        if report is None:
            self._unavailable_entry("quality", "report", "no quality report supplied")
            return {"json": None}
        payload = report.as_dict() if hasattr(report, "as_dict") else _to_jsonable(report)
        doc = {
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "evidence_version": evidence_version,
            "quality": payload,
            "unavailable": [
                entry["item"] for entry in self._unavailable if entry["section"] == "quality"
            ],
        }
        rel = self._write_json("quality", schema.QUALITY_JSON, doc, where="quality.json")
        return {"json": rel}

    def record_multires(self, view: Any) -> dict[str, Any]:
        """Record the multires snapshot segment used for this decision."""

        self._require_open()
        if view is None:
            self._unavailable_entry("multires", "view", "no multires view supplied")
            return {"json": None}
        payload = view.as_dict() if hasattr(view, "as_dict") else _to_jsonable(view)
        doc = {
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "multires": payload,
            "unavailable": [
                entry["item"] for entry in self._unavailable if entry["section"] == "multires"
            ],
        }
        rel = self._write_json("multires", schema.MULTIRES_JSON, doc, where="multires.json")
        return {"json": rel}

    # -- E: decisions --------------------------------------------------
    def record_decision_attempt(
        self,
        attempt: Any = None,
        *,
        decision: Any = None,
        snapshot_id: str,
        request: Any = None,
        response: Any = None,
        reasoning_config: Any = None,
        tool_calls: Iterable[Any] = (),
        validation: Any = None,
        rejected_reason: str | None = None,
        candidates: Any = None,
        fallback: bool = False,
        attempt_index: int | None = None,
    ) -> dict[str, Any]:
        """Record one decision attempt under ``decisions/attempt_NN/``.

        A rejected attempt must carry both a ``validation`` document stating
        ``ok=false`` and a ``rejected_reason``; either one alone raises
        ``ValueError`` so a rejection can never be recorded silently.
        """

        self._require_open()
        snapshot_id = str(snapshot_id)
        if attempt is not None:
            supplied, attempt_index, snapshot_id = _merge_attempt(
                attempt,
                attempt_index=attempt_index,
                snapshot_id=snapshot_id,
            )
            decision = _first_not_none(decision, supplied.get("decision"))
            request = _first_not_none(request, supplied.get("request"))
            response = _first_not_none(response, supplied.get("response"))
            reasoning_config = _first_not_none(reasoning_config, supplied.get("reasoning_config"))
            if not tuple(tool_calls):
                tool_calls = supplied.get("tool_calls", ())
            validation = _first_not_none(validation, supplied.get("validation"))
            rejected_reason = _first_not_none(rejected_reason, supplied.get("rejected_reason"))
            candidates = _first_not_none(candidates, supplied.get("candidates"))
            fallback = bool(fallback or supplied.get("fallback", False))

        index = len(self._attempt_indices) if attempt_index is None else int(attempt_index)
        if index < 0:
            raise ValueError("attempt_index must be >= 0")
        if index in self._attempt_indices:
            raise ValueError(f"attempt {index} already recorded for step {self.step}")

        ok_flag = _validation_ok(validation)
        is_rejected = rejected_reason is not None or ok_flag is False
        if is_rejected:
            if validation is None:
                raise ValueError("a rejected attempt must record its validation document")
            if ok_flag is None:
                raise ValueError("a rejected attempt's validation must state ok=false")
            if ok_flag is True:
                raise ValueError("validation says ok=true but the attempt is marked rejected")
            if rejected_reason is None:
                raise ValueError("a rejected attempt must record a rejected_reason")
        elif ok_flag is None and validation is not None:
            raise ValueError("validation must carry an 'ok' flag")

        self._attempt_indices.add(index)
        attempt_rel = schema.ATTEMPT_DIR_FMT.format(attempt=index)
        files: dict[str, str] = {}

        if decision is not None or validation is not None or rejected_reason is not None:
            doc = _to_jsonable(decision) if decision is not None else {}
            if not isinstance(doc, dict):
                doc = {"decision": doc}
            based = doc.get("based_on")
            if not isinstance(based, Mapping):
                doc["based_on"] = {"snapshot_id": snapshot_id}
            elif not based.get("snapshot_id"):
                doc["based_on"] = {**dict(based), "snapshot_id": snapshot_id}
            doc["attempt_index"] = index
            doc["fallback"] = bool(fallback)
            if rejected_reason is not None:
                doc["rejected_reason"] = str(rejected_reason)
            decision_id = str(doc.get("decision_id") or "")
            if not decision_id:
                decision_id = self.recorder.ids.decision_id(self.step, index)
                doc["decision_id"] = decision_id
            if decision_id in self._decision_ids:
                raise ValueError(f"duplicate decision id {decision_id!r} in step {self.step}")
            files["decision"] = self._write_json(
                "decisions", f"{attempt_rel}/decision.json", doc, where="decision.json"
            )
            self._decision_ids.append(decision_id)

        if request is not None:
            payload = _to_jsonable(request)
            if isinstance(payload, Mapping):
                payload = dict(payload)
                payload.setdefault("attempt_index", index)
            else:
                payload = {"attempt_index": index, "request": payload}
            files["request"] = self._write_json(
                "decisions", f"{attempt_rel}/request.json", payload, where="request.json"
            )
        if response is not None:
            payload = _to_jsonable(response)
            if isinstance(payload, Mapping):
                payload = dict(payload)
                payload.setdefault("attempt_index", index)
                if reasoning_config is not None:
                    payload.setdefault("reasoning_config", reasoning_config)
            else:
                payload = {"attempt_index": index, "response": payload}
            files["response"] = self._write_json(
                "decisions", f"{attempt_rel}/response.json", payload, where="response.json"
            )
        if candidates is not None:
            files["candidates"] = self._write_json(
                "decisions",
                f"{attempt_rel}/candidates.json",
                _candidates_payload(candidates),
                where="candidates.json",
            )
        calls = [_to_jsonable(call) for call in tool_calls]
        tools_payload: dict[str, Any] = {"tool_calls": calls, "count": len(calls)}
        if reasoning_config is not None:
            tools_payload["reasoning_config"] = _to_jsonable(reasoning_config)
        files["tools"] = self._write_json(
            "decisions", f"{attempt_rel}/tools.json", tools_payload, where="tools.json"
        )
        if validation is not None:
            files["validation"] = self._write_json(
                "decisions", f"{attempt_rel}/validation.json", validation, where="validation.json"
            )

        if self._snapshot_id is None:
            self._snapshot_id = snapshot_id
        return {
            "attempt_dir": self.recorder.ids.record_relpath(self.step, attempt_rel),
            "attempt_index": index,
            "snapshot_id": snapshot_id,
            "rejected": bool(is_rejected),
            "files": files,
        }

    # -- F: motion -----------------------------------------------------
    def record_motion(
        self,
        *,
        plan: Any = None,
        execution: Any = None,
        ik: Any = None,
        recovery: Any = None,
        observation_id: str | None = None,
        observation_fresh: bool | None = None,
    ) -> dict[str, Any]:
        """Record ``motion/plan.json`` and ``motion/execution.json``."""

        self._require_open()
        plan_rel = None
        if plan is not None or ik is not None or recovery is not None:
            doc = {
                "plan": _to_jsonable(plan),
                "ik": _to_jsonable(ik),
                "recovery": _to_jsonable(recovery),
                "step": self.step,
                "unavailable": [
                    name
                    for name, value in (("plan", plan), ("ik", ik), ("recovery", recovery))
                    if value is None
                ],
            }
            plan_rel = self._write_json("motion", schema.PLAN_JSON, doc, where="plan.json")
        for name, value, reason in (
            ("plan", plan, "no motion plan supplied"),
            ("ik", ik, "no IK result supplied"),
            ("recovery", recovery, "no recovery record supplied"),
        ):
            if value is None:
                self._unavailable_entry("motion", name, reason)

        execution_rel = None
        execution_id = None
        if execution is not None:
            doc = _to_jsonable(execution)
            if not isinstance(doc, dict):
                doc = {"execution": doc}
            else:
                doc = dict(doc)
            doc.setdefault("step", self.step)
            # D1 P0-3: the observation the execution is attributed to.  It is
            # the basis frame the decision was made against; never invent one.
            if observation_id is not None:
                doc["observation_id"] = str(observation_id)
            if observation_fresh is not None:
                doc["observation_fresh"] = bool(observation_fresh)
            if not doc.get("decision_id") and len(self._decision_ids) == 1:
                doc["decision_id"] = self._decision_ids[0]
                doc["decision_id_origin"] = "single_decision_in_step"
            execution_id = str(doc.get("execution_id") or "")
            if not execution_id:
                execution_id = self.recorder.ids.execution_id(
                    self.step, len(self._executions)
                )
                doc["execution_id"] = execution_id
            if execution_id in self._executions:
                raise ValueError(f"duplicate execution id {execution_id!r} in step {self.step}")
            self._executions.append(execution_id)
            execution_rel = self._write_json(
                "motion", schema.EXECUTION_JSON, doc, where="execution.json"
            )
        else:
            self._unavailable_entry("motion", "execution", "no execution result supplied")

        return {"plan": plan_rel, "execution": execution_rel, "execution_id": execution_id}

    # -- index ---------------------------------------------------------
    def finalize(
        self,
        *,
        status: str = "ok",
        termination: Any = None,
        notes: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Write ``step.json`` (last) and return the index that was written."""

        self._require_open()
        for section, files in self._sections.items():
            if not files:
                self._unavailable_entry(section, "section", "no data recorded for this section")

        file_count = 0
        total_bytes = 0
        for files in self._sections.values():
            if not files:
                continue
            file_count += len(files)
            total_bytes += sum(int(entry["bytes"]) for entry in files.values())

        index = {
            "schema_version": schema.STEP_RECORD_SCHEMA_VERSION,
            "recorder_version": STEP_RECORDER_VERSION,
            "episode_id": self.recorder.episode_id,
            "run_id": self.recorder.run_id,
            "step": self.step,
            "ids": {
                "snapshot": self._snapshot_id,
                "observations": list(self._observation_ids),
                "decision_ids": list(self._decision_ids),
                "executions": list(self._executions),
                "frame": self._frame_id,
            },
            "versions": dict(self._versions),
            "sections": {key: value for key, value in self._sections.items()},
            "unavailable": list(self._unavailable),
            "status": str(status),
            "termination": _to_jsonable(termination),
            "notes": [str(note) for note in notes],
            "file_count": file_count,
            "total_bytes": total_bytes,
            "started_utc": self.started_utc,
            "finished_utc": _utc_now(),
        }
        data = _to_jsonable(index)
        assert_no_ground_truth(data, where="step.json")
        atomic.write_json_atomic(self._abs(schema.STEP_INDEX_FILE), data)
        self._finalized = True
        self.recorder._release(self.step)
        return data

    # -- introspection -------------------------------------------------
    def unavailable(self) -> list[dict[str, str]]:
        return [dict(entry) for entry in self._unavailable]

    def versions(self) -> dict[str, int | None]:
        return dict(self._versions)

    def sections(self) -> dict[str, dict[str, dict[str, Any]] | None]:
        return {key: (None if value is None else dict(value)) for key, value in self._sections.items()}


# --------------------------------------------------------------------------- #
# module-level helpers used by StepHandle
# --------------------------------------------------------------------------- #
def _dig(payload: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _array_summary(relpath: str | None, arrays: Mapping[str, np.ndarray] | None) -> dict[str, Any] | None:
    if relpath is None or arrays is None:
        return None
    return {
        "file": relpath,
        "content_sha256": _map_content_hash(arrays),
        "n_voxels": int(arrays["state"].size),
        "dims": [int(v) for v in arrays["dims"]],
        "res_m": float(arrays["res_m"][0]),
    }


def _delta_summary(
    relpath: str | None,
    arrays: Mapping[str, np.ndarray] | None,
    source: str | None,
) -> dict[str, Any] | None:
    if relpath is None or arrays is None:
        return None
    return {
        "file": relpath,
        "source": source,
        "n_changed": int(np.asarray(arrays["changed_index"]).size),
    }


def _candidates_payload(candidates: Any) -> Any:
    payload = _to_jsonable(candidates)
    if isinstance(payload, Mapping):
        return payload
    return {"candidates": payload}


def _first_not_none(primary: Any, secondary: Any) -> Any:
    return primary if primary is not None else secondary


def _merge_attempt(
    attempt: Any, *, attempt_index: int | None, snapshot_id: str
) -> tuple[dict[str, Any], int | None, str]:
    """Normalise the ``attempt=`` shortcut (an index or a field mapping)."""

    if isinstance(attempt, Mapping):
        unknown = sorted(str(key) for key in attempt if str(key) not in _ATTEMPT_FIELDS)
        if unknown:
            raise ValueError(f"unknown attempt fields: {', '.join(unknown)}")
        supplied = {str(key): value for key, value in attempt.items()}
        index = supplied.get("attempt_index")
        if attempt_index is None and index is not None:
            attempt_index = int(index)
        sid = supplied.get("snapshot_id")
        if sid is not None:
            snapshot_id = str(sid)
        return supplied, attempt_index, snapshot_id
    if attempt is not None and not isinstance(attempt, (int, np.integer)):
        # ``record_decision_attempt(decision, snapshot_id=...)`` is the natural
        # reading of the positional slot; only indices and mappings are attempts.
        return {"decision": attempt}, attempt_index, snapshot_id
    if attempt_index is None and attempt is not None:
        attempt_index = int(attempt)
    return {}, attempt_index, snapshot_id


__all__ = [
    "STEP_RECORDER_VERSION",
    "StepHandle",
    "StepRecorder",
    "assert_no_ground_truth",
]
