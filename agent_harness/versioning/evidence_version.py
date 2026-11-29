"""Independent evidence version: signature-driven, never call-count driven.

``evidence_version`` changes only when the *inputs* to the evidence computation
change (the five contract fields) or when the evidence configuration changes.
``state_version`` (a CALL_COUNT) is deliberately not an input; it may change
every frame without affecting evidence.

Dependency versions (``map_content_version`` / ``env_content_version``) are
recorded for cache invalidation and provenance, and are read before and after
the computation so a mid-flight fusion can be detected.  They are not part of
the signature: two frames with the same evidence inputs have the same evidence
version even if the map changed elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .config import VersioningConfig
from .contracts import (
    DET_EVIDENCE_DIFF,
    SEM_EVIDENCE,
    VersionEntry,
    canonical_json,
    sha256_hex,
)

SIGNATURE_FIELDS = (
    "observation_count_by_patch",
    "observed_directions",
    "completeness_score",
    "boundary_fraction",
    "sample_counts_by_patch",
)


@dataclass(frozen=True)
class EvidenceDeps:
    map_content_version: int | None
    env_content_version: int | None

    def as_dict(self) -> dict[str, int | None]:
        return {
            "map_content_version": self.map_content_version,
            "env_content_version": self.env_content_version,
        }


@dataclass(frozen=True)
class EvidenceDerivation:
    version: int
    changed: bool
    signature: str | None
    cache_key: tuple
    availability: str = "AVAILABLE"
    reason: str | None = None


@dataclass
class EvidenceVersionTracker:
    """Signature -> version mapping with explicit cache keys."""

    config: VersioningConfig
    evidence_config: Mapping[str, Any] = field(default_factory=dict)
    version: int = 0
    signature: str | None = None
    config_digest: str = ""
    dependencies: EvidenceDeps = EvidenceDeps(None, None)
    update_count: int = 0
    last_fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.config_digest = self.configuration_digest(self.evidence_config, self.config.evidence_config_keys)

    @staticmethod
    def configuration_digest(config: Mapping[str, Any], keys: tuple[str, ...] | None = None) -> str:
        selected = {key: config.get(key) for key in (keys or ())}
        return sha256_hex(canonical_json(selected))[:16]

    @staticmethod
    def compute_signature(fields: Mapping[str, Any]) -> str:
        payload = {key: fields.get(key) for key in SIGNATURE_FIELDS}
        return sha256_hex(canonical_json(payload))[:16]

    def cache_key(self, *, frame_id: str | None = None) -> tuple:
        return (
            self.signature,
            self.dependencies.map_content_version,
            self.dependencies.env_content_version,
            self.config_digest,
            frame_id,
        )

    def derive(
        self,
        fields: Mapping[str, Any],
        *,
        deps: EvidenceDeps,
        frame_id: str | None = None,
    ) -> EvidenceDerivation:
        signature = self.compute_signature(fields)
        changed = signature != self.signature
        if changed:
            self.version += 1
            self.signature = signature
        self.dependencies = deps
        self.last_fields = dict(fields)
        self.update_count += 1
        return EvidenceDerivation(
            version=self.version,
            changed=changed,
            signature=signature,
            cache_key=self.cache_key(frame_id=frame_id),
        )

    def mark_unavailable(self, reason: str) -> EvidenceDerivation:
        return EvidenceDerivation(
            version=self.version,
            changed=False,
            signature=self.signature,
            cache_key=self.cache_key(),
            availability="UNAVAILABLE",
            reason=reason,
        )

    def entry(self, *, availability: str = "AVAILABLE", note: str | None = None) -> VersionEntry:
        return VersionEntry(
            value=self.version if availability == "AVAILABLE" else None,
            semantics=SEM_EVIDENCE,
            detection=DET_EVIDENCE_DIFF,
            availability=availability,
            note=note,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "signature": self.signature,
            "config_digest": self.config_digest,
            "dependencies": self.dependencies.as_dict(),
            "update_count": self.update_count,
        }


def dependencies_drift(before: EvidenceDeps, after: EvidenceDeps) -> bool:
    return (
        before.map_content_version != after.map_content_version
        or before.env_content_version != after.env_content_version
    )


def fields_from_arrays(
    *,
    patch_ordinals: Any,
    observation_counts: Any,
    directions_digest: str | None,
    completeness_score: float | None,
    boundary_fraction: float | None,
    sample_counts_by_patch: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Build the five contract fields from map arrays (cheap, vectorised).

    ``patch_ordinals`` is ``SurfacePatchIndex.voxel_patch_ordinals()`` (length n,
    ``-1`` outside patches); ``observation_counts`` is
    ``voxel_history["obs_count"]``.  Per-patch counts use ``bincount`` so no
    Python loop touches the 2.7M voxels.
    """

    import numpy as np

    counts = None
    if patch_ordinals is not None and observation_counts is not None:
        try:
            ordinals = np.asarray(patch_ordinals)
            obs = np.asarray(observation_counts)
            mask = ordinals >= 0
            if obs.shape == ordinals.shape and np.any(mask):
                bins = int(ordinals[mask].max()) + 1
                per_patch = np.bincount(ordinals[mask], weights=obs[mask].astype(np.float64), minlength=bins)
                counts = tuple(int(round(float(x))) for x in per_patch)
        except Exception:
            counts = None
    return {
        "observation_count_by_patch": counts,
        "observed_directions": directions_digest,
        "completeness_score": None if completeness_score is None else round(float(completeness_score), 6),
        "boundary_fraction": None if boundary_fraction is None else round(float(boundary_fraction), 6),
        "sample_counts_by_patch": (
            None
            if sample_counts_by_patch is None
            else {str(k): round(float(v), 6) for k, v in sorted(sample_counts_by_patch.items())}
        ),
    }
