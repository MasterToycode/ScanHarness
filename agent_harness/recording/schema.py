"""On-disk layout for one recorded loop step (M4-2.2A Phase 3).

One loop step owns one directory::

    steps/step_0003/
        step.json                  # index: ids, versions, section map, unavailable
        sensor/observation.npz     # rgb, depth, target_mask, intrinsics, poses
        sensor/observation.json    # meta: quality, validity, frame ids
        robot/robot.json           # base/arm/camera/velocity/execution
        reconstruction/map_before.npz
        reconstruction/map_after.npz
        reconstruction/delta.npz   # changed voxels only
        reconstruction/clouds.npz  # camera/world points (target only)
        reconstruction/reconstruction.json
        environment/environment.npz + environment.json
        decisions/attempt_00/{decision,request,response,candidates,tools,validation}.json
        motion/{plan,execution}.json

Every JSON that references a file records its SHA256 in ``step.json`` so the
integrity validator can prove content, not mere existence.
"""

from __future__ import annotations

STEP_RECORD_SCHEMA_VERSION = "m4-2.2a.step-record.1"
SENSOR_DIR = "sensor"
ROBOT_DIR = "robot"
RECON_DIR = "reconstruction"
ENV_DIR = "environment"
DECISION_DIR = "decisions"
MOTION_DIR = "motion"

STEP_INDEX_FILE = "step.json"
OBSERVATION_NPZ = f"{SENSOR_DIR}/observation.npz"
OBSERVATION_JSON = f"{SENSOR_DIR}/observation.json"
ROBOT_JSON = f"{ROBOT_DIR}/robot.json"
MAP_BEFORE_NPZ = f"{RECON_DIR}/map_before.npz"
MAP_AFTER_NPZ = f"{RECON_DIR}/map_after.npz"
MAP_DELTA_NPZ = f"{RECON_DIR}/delta.npz"
CLOUDS_NPZ = f"{RECON_DIR}/clouds.npz"
RECON_JSON = f"{RECON_DIR}/reconstruction.json"
ENV_NPZ = f"{ENV_DIR}/environment.npz"
ENV_JSON = f"{ENV_DIR}/environment.json"
QUALITY_DIR = "quality"
QUALITY_JSON = f"{QUALITY_DIR}/quality.json"
MULTIRES_DIR = "multires"
MULTIRES_JSON = f"{MULTIRES_DIR}/multires.json"
PLAN_JSON = f"{MOTION_DIR}/plan.json"
EXECUTION_JSON = f"{MOTION_DIR}/execution.json"

ATTEMPT_DIR_FMT = "decisions/attempt_{attempt:02d}"
ATTEMPT_FILES = ("decision.json", "request.json", "response.json", "candidates.json",
                 "tools.json", "validation.json")

#: Sections every step index must declare (values may be ``None`` when the
#: section does not apply, e.g. a stop decision has no motion section).
SECTION_KEYS = (
    "observation",
    "robot",
    "reconstruction",
    "environment",
    "quality",
    "multires",
    "decisions",
    "motion",
)
