"""Direct visuomotor prompting (DVP): the no-harness arm of the M5 comparison.

What this policy is allowed to see
----------------------------------
* the current RGB frame (plus its intrinsics),
* the depth-derived world bounding box of the target pixels in that frame,
* the current camera pose,
* the last few look-at points it asked for,
* the task sentence.

What it never sees
------------------
voxel map, surface/free/unknown states, evidence snapshots, region tables,
candidate pools, completeness metrics, completion gate. That is the whole
point of the D arm: if the model can scan without the harness's 3-D state,
the harness has to earn its keep.

Action contract
---------------
The model answers one JSON object::

    {"action": "move", "look_at_world": [x, y, z], "standoff_m": 0.45,
     "from_azimuth_deg": 30.0, "from_elevation_deg": 15.0, "reason": "..."}
    {"action": "stop", "reason": "..."}

``ActionType.MOVE_TO_VIEW`` on this platform requires an absolute camera pose,
so this policy converts the model's intent into one with the *shared* helper the
harness arm uses (``camera_optical_from_look_at``): the camera is placed
``standoff_m`` away from the point the model named, along the direction the model
chose. The direction is, in order of precedence, an explicit ``from_direction``
unit vector, ``from_azimuth_deg``/``from_elevation_deg`` (world +Z up, azimuth
measured from +X towards +Y), or — when the model says nothing — the side the
camera is already on. That last default matters: it means a lazy answer cannot
teleport the camera to a better side, and it is recorded per step.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from m2b.platform.action import ActionType, RobotAction, ActionResult
from m2b.platform.observation import ObservationBundle
from m2b.platform.policy import PolicyDecision
from rgbd_recon.geometry import depth_to_camera_points, transform_camera_points_to_world
from rgbd_recon.robot.camera_mount import camera_optical_from_look_at

#: system prompt kept model-agnostic: no coordinate tricks, no hidden state.
SYSTEM_PROMPT = """You steer a wrist-mounted RGB-D camera on a mobile manipulator.
Your job: photograph as much of one target object as possible, from useful new
angles, using as few moves as you can.

Every turn you get one RGB frame, the current camera pose, and the axis-aligned
world bounding box of the target pixels visible in that frame.

Answer with ONE JSON object and nothing else:
  {"action":"move","look_at_world":[x,y,z],"standoff_m":0.45,"reason":"..."}
  {"action":"move","look_at_world":[x,y,z],"standoff_m":0.45,
   "from_azimuth_deg":30,"from_elevation_deg":15,"reason":"..."}
  {"action":"stop","reason":"..."}

Rules:
- look_at_world is a point in metres in the world frame, on or near the target.
- standoff_m is how far the camera should sit from that point: 0.35 to 0.90.
- from_azimuth_deg / from_elevation_deg are optional: the bearing the camera
  should shoot from, around the world +Z axis (azimuth 0 = +X, 90 = +Y) and the
  elevation above the horizon. Omit them to stay on the side you are already on.
- Choose a viewpoint that reveals surface you have not covered yet. Repeating a
  viewpoint you already used wastes a step.
- Say stop only when you believe no useful new surface is reachable.
"""


@dataclass(frozen=True)
class DirectVLMConfig:
    """Everything the D arm may tune; mirrors RealVLMConfig's transport knobs."""

    name: str = "direct_vlm"
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    temperature: float = 0.0
    timeout_s: float = 180.0
    max_retries: int = 2
    max_tokens: int = 2000
    image_side: int = 768
    send_images: bool = True
    history_len: int = 5
    min_standoff_m: float = 0.35
    max_standoff_m: float = 0.90
    wall_clock_budget_s: float | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"


#: Fingerprint of :data:`SYSTEM_PROMPT`; editing the prompt invalidates every
#: pre-registered D-arm run by design.
PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def config_sha256(config: DirectVLMConfig) -> str:
    """Pre-registration fingerprint of every knob that changes D-arm behaviour.

    Two runs with the same fingerprint made the same decisions available to the
    model; a changed image policy, standoff window, budget or prompt gives a
    different hash, so a run can never be mistaken for the pre-registered one.
    ``api_key_env`` is excluded: it names a credential, not a behaviour.
    """
    payload = {
        "name": config.name,
        "model": config.model,
        "base_url": config.base_url,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "image_side": config.image_side,
        "send_images": config.send_images,
        "history_len": config.history_len,
        "min_standoff_m": config.min_standoff_m,
        "max_standoff_m": config.max_standoff_m,
        "wall_clock_budget_s": config.wall_clock_budget_s,
        "prompt_sha256": PROMPT_SHA256,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_api_key(env: str = "DEEPSEEK_API_KEY") -> tuple[str | None, str]:
    """Same resolution order as the harness policy: env, then the dsh store."""
    value = os.environ.get(env)
    if value:
        return value.strip(), "env"
    try:  # the harness already has a reader; reuse it rather than re-implement
        from agent_harness.vlm_live import load_api_key as _harness_loader

        key, source = _harness_loader()
        return key, f"harness:{source}"
    except Exception:  # noqa: BLE001 - a missing key is reported, not raised
        return None, "missing"


class DirectVLMPolicy:
    """ScanPolicy that asks a model for a look-at point, nothing more."""

    def __init__(
        self,
        config: DirectVLMConfig | None = None,
        *,
        api_key: str | None = None,
        log: Callable[[str], None] = print,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or DirectVLMConfig()
        self.name = f"direct[{self.config.model}]"
        self._log = log
        self._urlopen = urlopen or urllib.request.urlopen
        if api_key is None:
            api_key, source = load_api_key(self.config.api_key_env)
            self.api_key_source = source
        else:
            self.api_key_source = "provided"
        self._api_key = api_key

        self.calls = 0
        self.attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.parse_failures = 0
        self._history: list[dict[str, Any]] = []
        self._task: dict[str, Any] = {}
        self._started = time.time()
        self._stop_reason: str | None = None
        self.last_request: dict[str, Any] = {}
        self.last_response: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []

    # -- ScanPolicy ------------------------------------------------------
    def reset(self, task: dict[str, Any] | None = None) -> None:
        self._task = dict(task or {})
        self._history.clear()
        self.records.clear()
        self.calls = 0
        self.attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.parse_failures = 0
        self._stop_reason = None
        self._started = time.time()

    def act(self, observation: ObservationBundle) -> PolicyDecision:
        elapsed = time.time() - self._started
        budget = self.config.wall_clock_budget_s
        if budget is not None and elapsed >= float(budget):
            return self._stop(f"wall_clock_budget:{elapsed:.0f}s>={float(budget):.0f}s")

        text = self._user_text(observation, elapsed)
        images = self._images(observation)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._content(text, images)},
        ]
        self.last_request = {
            "model": self.config.model,
            "base_url": self.config.base_url,
            "messages": messages,
            "image_count": len(images),
            "text_chars": len(text),
        }
        try:
            payload = self._post(messages)
        except Exception as exc:  # noqa: BLE001 - a transport failure is a step, not a crash
            self._log(f"[direct] api failure: {type(exc).__name__}: {exc}")
            return self._stop(f"api_failure:{type(exc).__name__}")

        choice = self._parse(payload)
        self.last_response = {"choice": choice, "usage": payload.get("usage")}
        usage = payload.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)

        if choice.get("action") == "stop":
            return self._stop(f"model_stop:{str(choice.get('reason') or '')[:120]}")
        look_at = choice.get("look_at_world")
        if not (isinstance(look_at, Sequence) and len(look_at) == 3):
            return self._stop("model_output_unusable:no_look_at")

        standoff = float(choice.get("standoff_m") or 0.45)
        standoff = min(max(standoff, self.config.min_standoff_m), self.config.max_standoff_m)
        target = np.asarray([float(look_at[0]), float(look_at[1]), float(look_at[2])])
        eye = self._eye_for(choice, target, standoff, observation)
        pose = camera_optical_from_look_at(eye, target)
        action = RobotAction(
            action_id=f"direct_s{len(self._history):03d}",
            action_type=ActionType.MOVE_TO_VIEW,
            target_camera_pose_world=pose,
            look_at_world=(float(target[0]), float(target[1]), float(target[2])),
            standoff_m=standoff,
            parameters={"source": "direct_vlm", "reason": str(choice.get("reason") or "")[:200]},
        )
        self._history.append(
            {"look_at": [float(v) for v in look_at], "standoff_m": standoff}
        )
        self.records.append(
            {
                "step_index": len(self._history) - 1,
                "elapsed_s": round(elapsed, 2),
                "look_at_world": [float(v) for v in look_at],
                "standoff_m": standoff,
                "eye_world_m": [float(value) for value in eye],
                "bearing_source": getattr(self, "_last_bearing_source", "implicit_current_side"),
                "reason": str(choice.get("reason") or "")[:400],
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        )
        return PolicyDecision(
            action=action,
            reason=f"direct:{str(choice.get('reason') or '')[:120]}",
            diagnostics={
                "source": "direct_vlm",
                "history_len": len(self._history),
                "eye_world_m": [float(value) for value in eye],
            },
        )

    def update(self, action_result: ActionResult) -> None:
        if self._history:
            self._history[-1]["execution_status"] = action_result.execution_status
            self._history[-1]["position_error_m"] = None

    # -- prompt ----------------------------------------------------------
    def _eye_for(
        self,
        choice: Mapping[str, Any],
        target: np.ndarray,
        standoff_m: float,
        observation: ObservationBundle,
    ) -> np.ndarray:
        """Where the camera should stand, from the model's own bearing choice.

        Precedence: explicit ``from_direction`` -> ``from_azimuth_deg`` /
        ``from_elevation_deg`` -> the side the camera is already on. The last
        fallback is deliberate: an answer that names only a point must not be
        able to silently jump the camera to a better side of the object.
        """

        direction: np.ndarray | None = None
        self._last_bearing_source = "implicit_current_side"
        raw = choice.get("from_direction")
        if isinstance(raw, Sequence) and not isinstance(raw, str) and len(raw) == 3:
            vector = np.asarray([float(value) for value in raw], dtype=float)
            norm = float(np.linalg.norm(vector))
            if norm > 1e-9:
                direction = vector / norm
                self._last_bearing_source = "from_direction"

        if direction is None and choice.get("from_azimuth_deg") is not None:
            try:
                azimuth = math.radians(float(choice["from_azimuth_deg"]))
                elevation = math.radians(float(choice.get("from_elevation_deg", 15.0)))
                direction = np.array(
                    [
                        math.cos(elevation) * math.cos(azimuth),
                        math.cos(elevation) * math.sin(azimuth),
                        math.sin(elevation),
                    ]
                )
                self._last_bearing_source = "from_azimuth_elevation"
            except (TypeError, ValueError):
                direction = None

        if direction is None:
            eye_now = np.asarray(observation.camera_pose.translation, dtype=float)
            away = eye_now - target
            norm = float(np.linalg.norm(away))
            direction = away / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])

        return target + float(standoff_m) * direction

    def _stop(self, reason: str) -> PolicyDecision:
        self._stop_reason = reason
        self.records.append({"step_index": len(self._history), "stop": reason})
        return PolicyDecision(
            action=RobotAction(action_id=f"direct_stop_{len(self._history):03d}", action_type=ActionType.STOP),
            reason=reason,
            diagnostics={"source": "direct_vlm", "stop_reason": reason},
        )

    def _user_text(self, observation: ObservationBundle, elapsed: float) -> str:
        sensor = observation.sensor
        pose = sensor.poses.mapping
        eye = np.asarray(pose.translation, dtype=float)
        forward = np.asarray(pose.rotation, dtype=float) @ np.array([0.0, 0.0, 1.0])
        bbox, stats = self._target_bbox(sensor)
        lines = [
            f"Task: {observation.task_description}",
            f"Step: {len(self._history)}  elapsed: {elapsed:.0f}s",
            "Camera position (world, m): "
            f"[{eye[0]:.3f}, {eye[1]:.3f}, {eye[2]:.3f}]",
            "Camera forward (world unit vector): "
            f"[{forward[0]:.3f}, {forward[1]:.3f}, {forward[2]:.3f}]",
            f"Visible target pixels: {stats['pixels']}  depth-valid: {stats['valid_pixels']}",
        ]
        if bbox is None:
            lines.append(
                "Target bbox in this frame: none (no target pixel with valid depth). "
                "Move to where the object should be, or stop."
            )
        else:
            lo, hi, centre = bbox
            lines.append(
                "Target bbox in this frame (world, m): "
                f"min [{lo[0]:.3f}, {lo[1]:.3f}, {lo[2]:.3f}] "
                f"max [{hi[0]:.3f}, {hi[1]:.3f}, {hi[2]:.3f}] "
                f"centre [{centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f}]"
            )
        if self._history:
            recent = self._history[-int(self.config.history_len):]
            lines.append("Viewpoints already used (look_at, standoff):")
            for item in recent:
                look = item["look_at"]
                lines.append(
                    f"  - [{look[0]:.3f}, {look[1]:.3f}, {look[2]:.3f}], "
                    f"{item['standoff_m']:.2f} m"
                )
        else:
            lines.append("Viewpoints already used: none (this is the first move).")
        lines.append('Reply with one JSON object: {"action":"move","look_at_world":[x,y,z],"standoff_m":0.45,"reason":"..."} or {"action":"stop","reason":"..."}')
        return "\n".join(lines)

    def _target_bbox(
        self, sensor: Any
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict[str, int]]:
        """World AABB of the target pixels visible in this frame, from depth only.

        Uses the project's own unprojection so the D arm sees exactly the same
        geometry the harness arm builds its map from — the difference between
        the arms is what they *keep*, not how they turn depth into 3-D.
        """

        depth = np.asarray(sensor.depth, dtype=np.float32)
        mask = np.asarray(sensor.target_mask, dtype=bool) if sensor.target_mask is not None else None
        stats = {"pixels": 0, "valid_pixels": 0}
        if mask is None or depth.size == 0:
            return None, stats
        stats["pixels"] = int(np.count_nonzero(mask))
        points_camera, pixel_uv, _depth_stats = depth_to_camera_points(depth, sensor.intrinsics)
        stats["valid_pixels"] = int(points_camera.shape[0])
        if points_camera.shape[0] == 0 or stats["pixels"] == 0:
            return None, stats
        height, width = mask.shape[:2]
        rows = pixel_uv[:, 1].astype(np.int64)
        cols = pixel_uv[:, 0].astype(np.int64)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        if not bool(inside.all()):
            points_camera = points_camera[inside]
            rows, cols = rows[inside], cols[inside]
        selected = mask[rows, cols]
        if not bool(np.any(selected)):
            return None, stats
        points_world = transform_camera_points_to_world(points_camera[selected], sensor.poses.mapping)
        lo = points_world.min(axis=0)
        hi = points_world.max(axis=0)
        return (lo, hi, (lo + hi) / 2.0), stats

    def _images(self, observation: ObservationBundle) -> list[dict[str, Any]]:
        if not self.config.send_images:
            return []
        rgb = np.asarray(observation.sensor.rgb)
        if rgb.size == 0:
            return []
        try:
            from PIL import Image
        except Exception:  # noqa: BLE001 - no PIL means text-only, reported upstream
            return []
        image = Image.fromarray(rgb.astype("uint8"), mode="RGB")
        side = int(self.config.image_side)
        if side > 0 and max(image.size) > side:
            scale = side / float(max(image.size))
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.BILINEAR,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return [{"mime": "image/png", "b64": encoded, "side": list(image.size)}]

    @staticmethod
    def _content(text: str, images: list[dict[str, Any]]) -> Any:
        if not images:
            return text
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for image in images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image['mime']};base64,{image['b64']}"},
                }
            )
        return parts

    # -- transport -------------------------------------------------------
    def _post(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": float(self.config.temperature),
            "max_tokens": int(self.config.max_tokens),
        }
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        last: Exception | None = None
        for attempt in range(int(self.config.max_retries) + 1):
            self.attempts += 1
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with self._urlopen(request, timeout=self.config.timeout_s) as response:
                    self.calls += 1
                    return json.loads(response.read().decode("utf-8", "replace"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                if exc.code in (429, 500, 502, 503, 504) and attempt < int(self.config.max_retries):
                    time.sleep(2.0 * (attempt + 1))
                    last = RuntimeError(f"HTTP {exc.code}: {detail}")
                    continue
                raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
            except Exception as exc:  # noqa: BLE001 - retried, then reported
                last = exc
                if attempt < int(self.config.max_retries):
                    time.sleep(1.0 + attempt)
                    continue
                raise
        raise RuntimeError(f"request failed: {last}")

    # -- parsing ---------------------------------------------------------
    def _parse(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        message = ((payload.get("choices") or [{}])[0].get("message") or {})
        text = message.get("content")
        if isinstance(text, list):  # some providers return content parts
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        raw = str(text or "").strip()
        if not raw:
            self.parse_failures += 1
            return {}
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:]
        start = raw.find("{")
        while start != -1:
            depth = 0
            for index in range(start, len(raw)):
                if raw[index] == "{":
                    depth += 1
                elif raw[index] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(raw[start : index + 1])
                        except json.JSONDecodeError:
                            break
                        if isinstance(parsed, dict):
                            return parsed
                        break
            start = raw.find("{", start + 1)
        self.parse_failures += 1
        return {}

    # -- reporting -------------------------------------------------------
    def usage(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "attempts": self.attempts,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "parse_failures": self.parse_failures,
            "stop_reason": self._stop_reason,
            "api_key_source": self.api_key_source,
            "model": self.config.model,
            "base_url": self.config.base_url,
        }
