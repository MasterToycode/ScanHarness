"""Batch 2A version system (M2-A .. M2-E).

Everything here is opt-in: when ``versioning.enabled`` is false the harness keeps
its pre-Batch-2A behaviour byte for byte.  The package deliberately has no
``m2b``/``isaacsim``/``omni`` imports — adapters pass array views in.
"""

from __future__ import annotations

from .config import VersioningConfig
from .contracts import (
    AVAILABLE,
    DEGRADED,
    FRESH,
    STALE,
    UNKNOWN,
    UNAVAILABLE,
    CommittedVersions,
    Freshness,
    StagedDelta,
    StateFingerprint,
    StaleReport,
    VersionEntry,
    VersionVector,
    as_optional_int,
    availability_for,
    canonical_json,
    matrix_digest,
    round_float,
    sha256_hex,
    short_hash,
)
from .env_store import (
    EnvironmentMapStore,
    EnvironmentStoreError,
    EnvVersionRecord,
    occupancy_summary,
)
from .evidence_version import (
    SIGNATURE_FIELDS,
    EvidenceDeps,
    EvidenceDerivation,
    EvidenceVersionTracker,
    dependencies_drift,
    fields_from_arrays,
)
from .map_content import MapContentTracker
from .pool import (
    CandidateIdentity,
    PoolCommitResult,
    PoolRevisionManager,
    geometry_hash,
    logical_target_key,
    payload_signature,
    pool_signature,
)
from .runtime import VersioningRuntime
from .snapshot_identity import (
    OrdinalEpisodeMismatch,
    OrdinalError,
    OrdinalLockContended,
    OrdinalRegression,
    OrdinalState,
    SnapshotOrdinalAllocator,
)
from .stale import (
    CODE_FOR_VERSION,
    COMPARED_NAMES,
    DecisionBasis,
    StaleDecisionGuard,
    basis_from_snapshot,
)
from .state_fingerprint import DEFAULT_JOINT_ORDER, StateFingerprinter, quaternion_from_matrix
from .step_versions import (
    SCHEMA as STEP_VERSIONS_SCHEMA,
    build_step_versions,
    build_vector,
    compose_snapshot_id,
    parse_snapshot_id,
    read_step_versions,
    write_step_versions,
)

__all__ = [
    "AVAILABLE",
    "DEGRADED",
    "FRESH",
    "STALE",
    "UNKNOWN",
    "UNAVAILABLE",
    "CandidateIdentity",
    "CODE_FOR_VERSION",
    "COMPARED_NAMES",
    "CommittedVersions",
    "DEFAULT_JOINT_ORDER",
    "DecisionBasis",
    "EnvironmentMapStore",
    "EnvironmentStoreError",
    "EnvVersionRecord",
    "EvidenceDeps",
    "EvidenceDerivation",
    "EvidenceVersionTracker",
    "Freshness",
    "MapContentTracker",
    "OrdinalEpisodeMismatch",
    "OrdinalError",
    "OrdinalLockContended",
    "OrdinalRegression",
    "OrdinalState",
    "PoolCommitResult",
    "PoolRevisionManager",
    "SIGNATURE_FIELDS",
    "STEP_VERSIONS_SCHEMA",
    "SnapshotOrdinalAllocator",
    "StagedDelta",
    "StaleDecisionGuard",
    "StaleReport",
    "StateFingerprint",
    "StateFingerprinter",
    "VersionEntry",
    "VersionVector",
    "VersioningConfig",
    "VersioningRuntime",
    "as_optional_int",
    "availability_for",
    "basis_from_snapshot",
    "build_step_versions",
    "build_vector",
    "canonical_json",
    "compose_snapshot_id",
    "dependencies_drift",
    "fields_from_arrays",
    "geometry_hash",
    "logical_target_key",
    "matrix_digest",
    "occupancy_summary",
    "parse_snapshot_id",
    "payload_signature",
    "pool_signature",
    "quaternion_from_matrix",
    "read_step_versions",
    "round_float",
    "sha256_hex",
    "short_hash",
    "write_step_versions",
]
