"""Atomic departed-sender freeze engine with closed-inventory SHA-256 hashes.

Serializes departed-sender freezes and live sender effects on one shared
per-``(organization_id, sender_email)`` advisory lock. Freezing a departed
sender atomically halts active enrollments, pending approvals, queued or
running pre-generation jobs, and scheduled dispatches while leaving external
provider tasks untouched as read-only evidence.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from sender_lifecycle_guard.advisory_lock import (
    SENDER_DEPARTED_REASON,
    AdvisoryLockPort,
    SenderDepartedFreezeError,
)
from sender_lifecycle_guard.routing import (
    DomainAliasMap,
    EnrollmentRecord,
    EnrollmentStatus,
    ProposalRecord,
    ProposalStatus,
    canonicalize_sender_email,
    emails_share_identity,
    enrollment_sender_email,
    normalize_email,
)

if TYPE_CHECKING:
    from sender_lifecycle_guard.transition import TransitionPlanRecord

INVENTORY_SCHEMA_VERSION: str = "sender_freeze_inventory.v1"

CLOSED_INVENTORY_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "sender_email",
        "enrollments",
        "lanes",
        "proposals",
        "approvals",
        "pre_generation_jobs",
        "scheduled_dispatches",
        "provider_tasks",
    }
)

FUTURE_PROPOSAL_STATUSES: frozenset[ProposalStatus] = frozenset(
    {
        ProposalStatus.PENDING,
        ProposalStatus.APPROVED,
        ProposalStatus.AUTO_APPROVED,
    }
)

TRANSITION_ELIGIBLE_ENROLLMENT_STATUSES: frozenset[EnrollmentStatus] = frozenset(
    {
        EnrollmentStatus.ACTIVE,
        EnrollmentStatus.PAUSED,
    }
)


class ApprovalStatus(StrEnum):
    """Lifecycle states of an approval item awaiting human or policy review."""

    PENDING = "pending"
    FROZEN = "frozen"
    WITHDRAWN = "withdrawn"
    APPROVED = "approved"
    REJECTED = "rejected"


class PreGenerationJobStatus(StrEnum):
    """Lifecycle states of an outbound content pre-generation job."""

    QUEUED = "queued"
    RUNNING = "running"
    FROZEN = "frozen"
    CANCELLED = "cancelled"
    REARMED = "rearmed"
    COMPLETED = "completed"


class ScheduledDispatchStatus(StrEnum):
    """Lifecycle states of a scheduled outbound message dispatch."""

    SCHEDULED = "scheduled"
    FROZEN = "frozen"
    CANCELLED = "cancelled"
    SENT = "sent"


@dataclass(frozen=True)
class RefillLaneRecord:
    """Sequence refill lane owned by a rep."""

    lane_id: str
    organization_id: str
    owner_email: str
    retired: bool = False


@dataclass(frozen=True)
class ApprovalRecord:
    """Pending or frozen approval task tied to a proposal and enrollment."""

    approval_id: str
    organization_id: str
    proposal_id: str
    enrollment_id: str
    sender_email: str
    status: ApprovalStatus = ApprovalStatus.PENDING


@dataclass(frozen=True)
class PreGenerationJobRecord:
    """Background content pre-generation job for an upcoming step."""

    job_id: str
    organization_id: str
    enrollment_id: str
    sender_email: str
    status: PreGenerationJobStatus = PreGenerationJobStatus.QUEUED


@dataclass(frozen=True)
class ScheduledDispatchRecord:
    """Scheduled outbound send queued for dispatch."""

    dispatch_id: str
    organization_id: str
    enrollment_id: str
    proposal_id: str
    sender_email: str
    status: ScheduledDispatchStatus = ScheduledDispatchStatus.SCHEDULED


@dataclass(frozen=True)
class ProviderTaskEvidence:
    """Read-only record of an external CRM or provider task (never mutated)."""

    link_id: str
    organization_id: str
    provider: str
    external_task_id: str
    enrollment_id: str
    status: str = "open"


def canonical_json_value(value: Any) -> Any:
    """Convert domain values into deterministic JSON-compatible primitives."""

    if is_dataclass(value) and not isinstance(value, type):
        return canonical_json_value(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): canonical_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list | tuple):
        return [canonical_json_value(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(canonical_json_value(item) for item in value)
    return value


def canonical_sha256(value: Any) -> str:
    """Return a deterministic SHA-256 hex digest over canonical JSON bytes."""

    payload = json.dumps(
        canonical_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cleanup_fingerprint(receipt: Mapping[str, Any]) -> str:
    """Hash durable cleanup intent while excluding ephemeral observation metadata."""

    stable = {
        str(key): value
        for key, value in receipt.items()
        if str(key) not in {"digest", "roster_observed_at"}
    }
    return canonical_sha256(stable)


def freeze_json(value: Any) -> Any:
    """Deeply freeze JSON-like structures into ``MappingProxyType`` and tuples."""

    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(freeze_json(item) for item in value)
    return value


def validate_closed_inventory(inventory: Mapping[str, Any]) -> dict[str, Any]:
    """Validate that an inventory mapping conforms strictly to the closed schema."""

    payload = canonical_json_value(dict(inventory))
    if not isinstance(payload, dict) or set(payload) != CLOSED_INVENTORY_FIELDS:
        raise ValueError("sender departure inventory contract is not closed")
    if payload.get("schema_version") != INVENTORY_SCHEMA_VERSION:
        raise ValueError("unsupported sender departure inventory schema")
    sender = normalize_email(payload.get("sender_email"))
    if not sender:
        raise ValueError("sender departure inventory requires sender_email")
    payload["sender_email"] = sender
    return payload


@dataclass(frozen=True)
class FreezeRecord:
    """Durable non-resumable departure freeze record."""

    freeze_id: str
    organization_id: str
    sender_email: str
    reason_code: str
    source_provider: str
    source_reference: str
    detected_at: str
    evidence: Mapping[str, Any]
    inventory: Mapping[str, Any]
    inventory_hash: str
    policy_hash: str
    lane_hash: str
    cleanup_hash: str


@dataclass(frozen=True)
class FreezeResult:
    """Atomic outcome emitted by :func:`freeze_departed_sender`."""

    freeze_id: str
    created: bool
    sender_email: str
    inventory: Mapping[str, Any]
    inventory_hash: str
    policy_hash: str
    lane_hash: str
    cleanup_hash: str
    frozen_enrollment_ids: tuple[str, ...]
    frozen_approval_ids: tuple[str, ...]
    frozen_pre_generation_job_ids: tuple[str, ...]
    frozen_scheduled_dispatch_ids: tuple[str, ...]


class InMemoryLifecycleStore:
    """Transactional in-memory store with real snapshot/rollback semantics."""

    def __init__(self) -> None:
        self.enrollments: dict[str, EnrollmentRecord] = {}
        self.proposals: dict[str, ProposalRecord] = {}
        self.lanes: dict[str, RefillLaneRecord] = {}
        self.approvals: dict[str, ApprovalRecord] = {}
        self.pre_generation_jobs: dict[str, PreGenerationJobRecord] = {}
        self.scheduled_dispatches: dict[str, ScheduledDispatchRecord] = {}
        self.provider_tasks: dict[str, ProviderTaskEvidence] = {}
        self.freezes: dict[tuple[str, str], FreezeRecord] = {}
        self.sender_capacities: dict[tuple[str, str], Decimal] = {}
        self.transition_plans: dict[str, TransitionPlanRecord] = {}
        self.plan_ids_by_key: dict[tuple[str, str], str] = {}
        self._atomic_depth: int = 0

    @property
    def in_atomic_block(self) -> bool:
        """True while inside an active :meth:`atomic` transaction block."""

        return self._atomic_depth > 0

    def _snapshot(self) -> dict[str, Any]:
        return {
            "enrollments": dict(self.enrollments),
            "proposals": dict(self.proposals),
            "lanes": dict(self.lanes),
            "approvals": dict(self.approvals),
            "pre_generation_jobs": dict(self.pre_generation_jobs),
            "scheduled_dispatches": dict(self.scheduled_dispatches),
            "provider_tasks": dict(self.provider_tasks),
            "freezes": dict(self.freezes),
            "sender_capacities": dict(self.sender_capacities),
            "transition_plans": dict(self.transition_plans),
            "plan_ids_by_key": dict(self.plan_ids_by_key),
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        self.enrollments = snap["enrollments"]
        self.proposals = snap["proposals"]
        self.lanes = snap["lanes"]
        self.approvals = snap["approvals"]
        self.pre_generation_jobs = snap["pre_generation_jobs"]
        self.scheduled_dispatches = snap["scheduled_dispatches"]
        self.provider_tasks = snap["provider_tasks"]
        self.freezes = snap["freezes"]
        self.sender_capacities = snap["sender_capacities"]
        self.transition_plans = snap["transition_plans"]
        self.plan_ids_by_key = snap["plan_ids_by_key"]

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """Run mutations atomically; roll back every collection on error."""

        snap = self._snapshot()
        self._atomic_depth += 1
        try:
            yield
        except BaseException:
            self._restore(snap)
            raise
        finally:
            self._atomic_depth -= 1

    def add_enrollment(self, record: EnrollmentRecord) -> None:
        self.enrollments[record.enrollment_id] = record

    def add_proposal(self, record: ProposalRecord) -> None:
        self.proposals[record.proposal_id] = record

    def add_lane(self, record: RefillLaneRecord) -> None:
        self.lanes[record.lane_id] = record

    def add_approval(self, record: ApprovalRecord) -> None:
        self.approvals[record.approval_id] = record

    def add_pre_generation_job(self, record: PreGenerationJobRecord) -> None:
        self.pre_generation_jobs[record.job_id] = record

    def add_scheduled_dispatch(self, record: ScheduledDispatchRecord) -> None:
        self.scheduled_dispatches[record.dispatch_id] = record

    def add_provider_task(self, record: ProviderTaskEvidence) -> None:
        self.provider_tasks[record.link_id] = record

    def set_sender_capacity(
        self,
        *,
        organization_id: str,
        sender_email: str,
        capacity_units: Decimal | str | int | float,
        alias_map: DomainAliasMap | None = None,
    ) -> None:
        canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
        if not organization_id or not canonical:
            raise ValueError("organization_id and valid sender_email are required")
        amount = Decimal(str(capacity_units)).quantize(Decimal("0.01"))
        if amount < 0:
            raise ValueError("capacity_units must be zero or greater")
        self.sender_capacities[(organization_id, canonical)] = amount


def _sender_enrollments(
    store: InMemoryLifecycleStore,
    *,
    organization_id: str,
    sender_email: str,
    alias_map: DomainAliasMap | None = None,
) -> list[EnrollmentRecord]:
    matched = [
        enrollment
        for enrollment in store.enrollments.values()
        if enrollment.organization_id == organization_id
        and emails_share_identity(
            enrollment_sender_email(enrollment, alias_map=alias_map),
            sender_email,
            alias_map=alias_map,
        )
    ]
    return sorted(matched, key=lambda row: row.enrollment_id)


def build_affected_work_inventory(
    store: InMemoryLifecycleStore,
    *,
    organization_id: str,
    sender_email: str,
    alias_map: DomainAliasMap | None = None,
) -> dict[str, Any]:
    """Build the deterministic closed work inventory for one sender."""

    canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
    if not organization_id or not canonical:
        raise ValueError("organization_id and valid sender_email are required")

    enrollments = _sender_enrollments(
        store,
        organization_id=organization_id,
        sender_email=canonical,
        alias_map=alias_map,
    )
    enrollment_ids = {row.enrollment_id for row in enrollments}
    active_or_paused_ids = sorted(
        row.enrollment_id
        for row in enrollments
        if row.status in TRANSITION_ELIGIBLE_ENROLLMENT_STATUSES
    )

    lane_ids = sorted(
        lane.lane_id
        for lane in store.lanes.values()
        if lane.organization_id == organization_id
        and not lane.retired
        and emails_share_identity(lane.owner_email, canonical, alias_map=alias_map)
    )

    proposal_ids = sorted(
        proposal.proposal_id
        for proposal in store.proposals.values()
        if proposal.enrollment_id in enrollment_ids
        and proposal.status in FUTURE_PROPOSAL_STATUSES
    )

    approval_ids = sorted(
        approval.approval_id
        for approval in store.approvals.values()
        if approval.organization_id == organization_id
        and approval.status in {ApprovalStatus.PENDING, ApprovalStatus.FROZEN}
        and (
            approval.enrollment_id in enrollment_ids
            or emails_share_identity(approval.sender_email, canonical, alias_map=alias_map)
        )
    )

    pre_gen_ids = sorted(
        job.job_id
        for job in store.pre_generation_jobs.values()
        if job.organization_id == organization_id
        and job.status
        in {
            PreGenerationJobStatus.QUEUED,
            PreGenerationJobStatus.RUNNING,
            PreGenerationJobStatus.FROZEN,
        }
        and (
            job.enrollment_id in enrollment_ids
            or emails_share_identity(job.sender_email, canonical, alias_map=alias_map)
        )
    )

    dispatch_ids = sorted(
        dispatch.dispatch_id
        for dispatch in store.scheduled_dispatches.values()
        if dispatch.organization_id == organization_id
        and dispatch.status
        in {ScheduledDispatchStatus.SCHEDULED, ScheduledDispatchStatus.FROZEN}
        and (
            dispatch.enrollment_id in enrollment_ids
            or emails_share_identity(dispatch.sender_email, canonical, alias_map=alias_map)
        )
    )

    provider_tasks = [
        {
            "external_task_id": task.external_task_id,
            "link_id": task.link_id,
            "provider": task.provider,
        }
        for task in sorted(
            (
                item
                for item in store.provider_tasks.values()
                if item.organization_id == organization_id
                and item.enrollment_id in enrollment_ids
            ),
            key=lambda item: item.link_id,
        )
    ]

    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "sender_email": canonical,
        "enrollments": active_or_paused_ids,
        "lanes": lane_ids,
        "proposals": proposal_ids,
        "approvals": approval_ids,
        "pre_generation_jobs": pre_gen_ids,
        "scheduled_dispatches": dispatch_ids,
        "provider_tasks": provider_tasks,
    }


def is_sender_frozen(
    store: InMemoryLifecycleStore,
    *,
    organization_id: str,
    sender_email: str,
    alias_map: DomainAliasMap | None = None,
) -> bool:
    """Return True when ``sender_email`` has an active departure freeze."""

    canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
    if not organization_id or not canonical:
        return False
    record = store.freezes.get((organization_id, canonical))
    return record is not None and record.reason_code == SENDER_DEPARTED_REASON


def ensure_sender_not_frozen(
    store: InMemoryLifecycleStore,
    *,
    organization_id: str,
    sender_email: str,
    alias_map: DomainAliasMap | None = None,
) -> None:
    """Raise :class:`SenderDepartedFreezeError` if the sender is frozen."""

    if is_sender_frozen(
        store,
        organization_id=organization_id,
        sender_email=sender_email,
        alias_map=alias_map,
    ):
        raise SenderDepartedFreezeError(SENDER_DEPARTED_REASON)


@contextmanager
def sender_effect_guard(
    store: InMemoryLifecycleStore,
    lock_port: AdvisoryLockPort,
    *,
    organization_id: str,
    sender_email: str,
    bounded: bool = True,
    timeout_ms: int | None = None,
    alias_map: DomainAliasMap | None = None,
) -> Iterator[tuple[int, int] | None]:
    """Serialize a sender effect under the advisory lock and check freeze state.

    A blank sender yields ``None`` without acquiring a lock because a departure
    freeze is always keyed by a concrete sender address.
    """

    canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
    if not canonical:
        yield None
        return
    with lock_port.acquire(
        organization_id=organization_id,
        sender_email=canonical,
        bounded=bounded,
        timeout_ms=timeout_ms,
    ) as keys:
        ensure_sender_not_frozen(
            store,
            organization_id=organization_id,
            sender_email=canonical,
            alias_map=alias_map,
        )
        yield keys


def lock_and_ensure_sender_not_frozen(
    store: InMemoryLifecycleStore,
    lock_port: AdvisoryLockPort,
    *,
    organization_id: str,
    sender_email: str,
    bounded: bool = True,
    timeout_ms: int | None = None,
    alias_map: DomainAliasMap | None = None,
) -> tuple[int, int] | None:
    """Guard a local mutation already running inside ``store.atomic()``."""

    if not store.in_atomic_block:
        raise RuntimeError("sender freeze lock requires an atomic transaction")
    if not organization_id:
        raise ValueError("organization_id is required")
    canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
    if not canonical:
        return None
    with lock_port.acquire(
        organization_id=organization_id,
        sender_email=canonical,
        bounded=bounded,
        timeout_ms=timeout_ms,
    ) as keys:
        ensure_sender_not_frozen(
            store,
            organization_id=organization_id,
            sender_email=canonical,
            alias_map=alias_map,
        )
        return keys


def freeze_departed_sender(
    store: InMemoryLifecycleStore,
    lock_port: AdvisoryLockPort,
    *,
    organization_id: str,
    sender_email: str,
    source_provider: str = "",
    source_reference: str = "",
    detected_at: datetime | None = None,
    evidence: Mapping[str, Any] | None = None,
    policy_snapshot: Mapping[str, Any] | None = None,
    cleanup_receipt: Mapping[str, Any] | None = None,
    bounded: bool = True,
    timeout_ms: int | None = None,
    alias_map: DomainAliasMap | None = None,
) -> FreezeResult:
    """Atomically freeze all live work for a departed sender under advisory lock.

    Halts active enrollments (moving ``active`` -> ``paused`` with
    ``frozen_reason="sender_departed"``), freezes pending approvals, queued or
    running pre-generation jobs, and scheduled dispatches, and seals the closed
    inventory with four deterministic SHA-256 hashes (``inventory_hash``,
    ``policy_hash``, ``lane_hash``, ``cleanup_hash``).

    Calling this repeatedly for the same ``(organization_id, sender_email)`` is
    idempotent: the durable freeze record is preserved with ``created=False``.
    """

    org = str(organization_id or "").strip()
    if not org:
        raise ValueError("organization_id is required")
    canonical = canonicalize_sender_email(sender_email, alias_map=alias_map)
    if not canonical:
        raise ValueError("sender_email must be a valid normalized email")

    policy_data = canonical_json_value(dict(policy_snapshot or {}))
    cleanup_data = canonical_json_value(
        dict(cleanup_receipt if cleanup_receipt is not None else {"mode": "dry_run"})
    )

    with lock_port.acquire(
        organization_id=org,
        sender_email=canonical,
        bounded=bounded,
        timeout_ms=timeout_ms,
    ):
        with store.atomic():
            enrollments = _sender_enrollments(
                store,
                organization_id=org,
                sender_email=canonical,
                alias_map=alias_map,
            )
            enrollment_ids = {row.enrollment_id for row in enrollments}

            frozen_enrollments: list[str] = []
            for row in enrollments:
                if row.status is EnrollmentStatus.ACTIVE:
                    store.enrollments[row.enrollment_id] = replace(
                        row,
                        status=EnrollmentStatus.PAUSED,
                        frozen_reason=SENDER_DEPARTED_REASON,
                    )
                    frozen_enrollments.append(row.enrollment_id)
                elif row.status is EnrollmentStatus.PAUSED and not row.frozen_reason:
                    store.enrollments[row.enrollment_id] = replace(
                        row,
                        frozen_reason=SENDER_DEPARTED_REASON,
                    )
                    frozen_enrollments.append(row.enrollment_id)

            frozen_approvals: list[str] = []
            for approval_id, approval in sorted(store.approvals.items()):
                if approval.organization_id != org:
                    continue
                if approval.status is ApprovalStatus.PENDING and (
                    approval.enrollment_id in enrollment_ids
                    or emails_share_identity(
                        approval.sender_email, canonical, alias_map=alias_map
                    )
                ):
                    store.approvals[approval_id] = replace(
                        approval, status=ApprovalStatus.FROZEN
                    )
                    frozen_approvals.append(approval_id)

            frozen_jobs: list[str] = []
            for job_id, job in sorted(store.pre_generation_jobs.items()):
                if job.organization_id != org:
                    continue
                if job.status in {
                    PreGenerationJobStatus.QUEUED,
                    PreGenerationJobStatus.RUNNING,
                } and (
                    job.enrollment_id in enrollment_ids
                    or emails_share_identity(
                        job.sender_email, canonical, alias_map=alias_map
                    )
                ):
                    store.pre_generation_jobs[job_id] = replace(
                        job, status=PreGenerationJobStatus.FROZEN
                    )
                    frozen_jobs.append(job_id)

            frozen_dispatches: list[str] = []
            for dispatch_id, dispatch in sorted(store.scheduled_dispatches.items()):
                if dispatch.organization_id != org:
                    continue
                if dispatch.status is ScheduledDispatchStatus.SCHEDULED and (
                    dispatch.enrollment_id in enrollment_ids
                    or emails_share_identity(
                        dispatch.sender_email, canonical, alias_map=alias_map
                    )
                ):
                    store.scheduled_dispatches[dispatch_id] = replace(
                        dispatch, status=ScheduledDispatchStatus.FROZEN
                    )
                    frozen_dispatches.append(dispatch_id)

            inventory = validate_closed_inventory(
                build_affected_work_inventory(
                    store,
                    organization_id=org,
                    sender_email=canonical,
                    alias_map=alias_map,
                )
            )
            lane_snapshot = [
                {
                    "lane_id": lane_id,
                    "owner_email": canonicalize_sender_email(
                        store.lanes[lane_id].owner_email, alias_map=alias_map
                    ),
                }
                for lane_id in inventory["lanes"]
                if lane_id in store.lanes
            ]

            inventory_hash = canonical_sha256(inventory)
            policy_hash = canonical_sha256(policy_data)
            lane_hash = canonical_sha256(lane_snapshot)
            cleanup_hash = cleanup_fingerprint(cleanup_data)

            existing = store.freezes.get((org, canonical))
            created = existing is None
            freeze_id = existing.freeze_id if existing is not None else str(uuid.uuid4())
            detected_iso = (
                existing.detected_at
                if existing is not None
                else canonical_json_value(detected_at or datetime.now(tz=UTC))
            )
            evidence_frozen = (
                existing.evidence
                if existing is not None and not evidence
                else freeze_json(canonical_json_value(dict(evidence or {})))
            )

            record = FreezeRecord(
                freeze_id=freeze_id,
                organization_id=org,
                sender_email=canonical,
                reason_code=SENDER_DEPARTED_REASON,
                source_provider=(
                    existing.source_provider
                    if existing is not None and not source_provider
                    else str(source_provider or "").strip().lower()
                ),
                source_reference=(
                    existing.source_reference
                    if existing is not None and not source_reference
                    else str(source_reference or "").strip()
                ),
                detected_at=str(detected_iso),
                evidence=evidence_frozen,
                inventory=freeze_json(inventory),
                inventory_hash=inventory_hash,
                policy_hash=policy_hash,
                lane_hash=lane_hash,
                cleanup_hash=cleanup_hash,
            )
            store.freezes[(org, canonical)] = record

            return FreezeResult(
                freeze_id=freeze_id,
                created=created,
                sender_email=canonical,
                inventory=record.inventory,
                inventory_hash=inventory_hash,
                policy_hash=policy_hash,
                lane_hash=lane_hash,
                cleanup_hash=cleanup_hash,
                frozen_enrollment_ids=tuple(sorted(frozen_enrollments)),
                frozen_approval_ids=tuple(sorted(frozen_approvals)),
                frozen_pre_generation_job_ids=tuple(sorted(frozen_jobs)),
                frozen_scheduled_dispatch_ids=tuple(sorted(frozen_dispatches)),
            )
