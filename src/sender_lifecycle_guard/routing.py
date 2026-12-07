"""Pin-first multi-rep sender identity routing with domain-alias equivalence.

Eliminates UI-versus-dispatch drift ("shows Rep A in approvals, sends as Rep B
at dispatch") by resolving proposals, UI previews, dispatchers, and SQL filters
through one shared precedence contract:

1. Authoritative proposal pin (``reviewer_pick`` in any status, or ``resolved``
   once frozen at ``approved``, ``auto_approved``, or ``sent`` when
   ``enrollment.sender_mode`` is set).
2. Enrollment cascade: ``sender_email_override`` -> ``assigned_rep_email`` ->
   ``assigned_variant_sender_email`` -> ``refill_lane_owner_email``.
3. Optional sequence-owner fallback when ``owner_fallback_enabled=True``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")


class SenderMode(StrEnum):
    """Explicit routing modes that participate in lock-at-approval pinning."""

    PIN_FIRST = "pin_first"
    OWNER_ROUTED = "owner_routed"
    EXPLICIT = "explicit"


class PinSource(StrEnum):
    """Provenance of a sender pinned on a proposal."""

    REVIEWER_PICK = "reviewer_pick"
    RESOLVED = "resolved"


class ProposalStatus(StrEnum):
    """Lifecycle states of an outbound content proposal."""

    PENDING = "pending"
    APPROVED = "approved"
    AUTO_APPROVED = "auto_approved"
    SENT = "sent"
    REJECTED = "rejected"


class EnrollmentStatus(StrEnum):
    """Lifecycle states of a sequence enrollment."""

    ACTIVE = "active"
    PAUSED = "paused"
    STOPPED = "stopped"
    COMPLETED = "completed"


FROZEN_PROPOSAL_STATUSES: frozenset[ProposalStatus] = frozenset(
    {
        ProposalStatus.APPROVED,
        ProposalStatus.AUTO_APPROVED,
        ProposalStatus.SENT,
    }
)

DEFAULT_SQL_COLUMNS: Mapping[str, str] = {
    "sender_mode": "e.sender_mode",
    "status": "p.status",
    "pinned_sender_email": "p.pinned_sender_email",
    "pinned_sender_source": "p.pinned_sender_source",
    "sender_email_override": "e.sender_email_override",
    "assigned_rep_email": "e.assigned_rep_email",
    "assigned_variant_sender_email": "e.assigned_variant_sender_email",
    "refill_lane_owner_email": "e.refill_lane_owner_email",
    "sequence_owner_email": "e.sequence_owner_email",
}


def normalize_email(value: Any) -> str:
    """Return a trimmed lowercase email address, or empty string if invalid."""

    candidate = str(value or "").strip().lower()
    if candidate and _EMAIL_RE.match(candidate):
        return candidate
    return ""


def _normalize_domain(value: str) -> str:
    domain = str(value or "").strip().lower().lstrip("@")
    if not domain or "@" in domain or not _DOMAIN_RE.match(domain):
        raise ValueError(f"invalid domain alias: {value!r}")
    return domain


class DomainAliasMap:
    """Bidirectional domain equivalence map between corporate and send domains.

    Example: ``DomainAliasMap({"acme.example": "send.acme.example"})`` treats
    ``rep@acme.example`` and ``rep@send.acme.example`` as one sender identity
    while canonicalizing outbound addresses to ``rep@send.acme.example``.
    """

    def __init__(self, alias_to_canonical: Mapping[str, str] | None = None) -> None:
        forward: dict[str, str] = {}
        groups: dict[str, set[str]] = {}
        for raw_alias, raw_canonical in (alias_to_canonical or {}).items():
            alias_domain = _normalize_domain(raw_alias)
            canonical_domain = _normalize_domain(raw_canonical)
            forward[alias_domain] = canonical_domain
            group = groups.setdefault(canonical_domain, {canonical_domain})
            group.add(alias_domain)
        self._forward = forward
        self._groups = {
            canonical: tuple(sorted(members)) for canonical, members in groups.items()
        }

    def canonicalize(self, value: Any) -> str:
        """Rewrite an email onto its canonical sending domain when configured."""

        normalized = normalize_email(value)
        if not normalized:
            return ""
        local_part, _, domain = normalized.partition("@")
        target_domain = self._forward.get(domain, domain)
        return f"{local_part}@{target_domain}"

    def aliases_for(self, value: Any) -> tuple[str, ...]:
        """Return every equivalent address for ``value``, canonical first."""

        normalized = normalize_email(value)
        if not normalized:
            return ()
        local_part, _, domain = normalized.partition("@")
        canonical_domain = self._forward.get(domain, domain)
        canonical_email = f"{local_part}@{canonical_domain}"
        candidates: list[str] = [canonical_email]
        if normalized not in candidates:
            candidates.append(normalized)
        for member in self._groups.get(canonical_domain, ()):
            candidate = f"{local_part}@{member}"
            if candidate not in candidates:
                candidates.append(candidate)
        return tuple(candidates)

    def share_identity(self, left: Any, right: Any) -> bool:
        """Return True when two emails map to the same sender identity."""

        left_set = set(self.aliases_for(left))
        right_set = set(self.aliases_for(right))
        return bool(left_set and right_set and left_set.intersection(right_set))


def canonicalize_sender_email(
    value: Any, *, alias_map: DomainAliasMap | None = None
) -> str:
    """Normalize and optionally rewrite a sender address to its send domain."""

    if alias_map is not None:
        return alias_map.canonicalize(value)
    return normalize_email(value)


def email_alias_candidates(
    value: Any, *, alias_map: DomainAliasMap | None = None
) -> tuple[str, ...]:
    """Return all alias-equivalent lowercase addresses for ``value``."""

    if alias_map is not None:
        return alias_map.aliases_for(value)
    normalized = normalize_email(value)
    return (normalized,) if normalized else ()


def emails_share_identity(
    left: Any, right: Any, *, alias_map: DomainAliasMap | None = None
) -> bool:
    """Return True when ``left`` and ``right`` identify the same sender."""

    if alias_map is not None:
        return alias_map.share_identity(left, right)
    left_email = normalize_email(left)
    right_email = normalize_email(right)
    return bool(left_email and right_email and left_email == right_email)


@dataclass(frozen=True)
class SenderIdentity:
    """Resolved effective sender identity and its provenance source."""

    name: str
    email: str
    source: str


@dataclass(frozen=True)
class EnrollmentRecord:
    """Immutable enrollment snapshot carrying multi-tier sender metadata."""

    enrollment_id: str
    organization_id: str
    sequence_id: str = ""
    status: EnrollmentStatus = EnrollmentStatus.ACTIVE
    sender_mode: SenderMode | None = SenderMode.PIN_FIRST
    sender_email_override: str = ""
    sender_name_override: str = ""
    assigned_rep_email: str = ""
    assigned_rep_name: str = ""
    assigned_rep_role: str = ""
    assigned_variant_sender_email: str = ""
    refill_lane_id: str = ""
    refill_lane_owner_email: str = ""
    sequence_owner_email: str = ""
    current_step_id: str = ""
    frozen_reason: str = ""
    exit_reason: str = ""


@dataclass(frozen=True)
class ProposalRecord:
    """Immutable proposal record carrying optional lock-at-approval pins."""

    proposal_id: str
    enrollment_id: str
    organization_id: str = ""
    status: ProposalStatus = ProposalStatus.PENDING
    pinned_sender_email: str = ""
    pinned_sender_name: str = ""
    pinned_sender_source: PinSource | str = ""
    rejection_reason: str = ""


@dataclass(frozen=True)
class PinResult:
    """Outcome of attempting to pin a proposal's unset sender fields."""

    proposal: ProposalRecord
    changed: bool
    updated_fields: tuple[str, ...]


@dataclass(frozen=True)
class SqlPredicate:
    """Parameterized SQL WHERE predicate matching Python routing semantics."""

    sql: str
    params: tuple[Any, ...]


def _parse_pin_source(value: PinSource | str) -> PinSource | None:
    raw = str(value or "").strip().lower()
    if raw == PinSource.REVIEWER_PICK.value:
        return PinSource.REVIEWER_PICK
    if raw == PinSource.RESOLVED.value:
        return PinSource.RESOLVED
    return None


def effective_proposal_sender(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    alias_map: DomainAliasMap | None = None,
) -> SenderIdentity | None:
    """Return the proposal's pinned ``SenderIdentity``, or None to fall back.

    Returns a non-None identity for any non-legacy enrollment
    (``sender_mode is not None``) whose proposal carries both a valid
    ``pinned_sender_email`` and a recognized ``pinned_sender_source``
    (``reviewer_pick`` or ``resolved``). Legacy rows return ``None`` so
    callers fall through to the enrollment cascade unchanged.
    """

    if enrollment.sender_mode is None:
        return None
    source = _parse_pin_source(proposal.pinned_sender_source)
    email = canonicalize_sender_email(proposal.pinned_sender_email, alias_map=alias_map)
    if source is None or not email:
        return None
    name = str(proposal.pinned_sender_name or "").strip()
    return SenderIdentity(name=name, email=email, source=source.value)


def reviewer_pick_pinned_sender(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    alias_map: DomainAliasMap | None = None,
) -> SenderIdentity | None:
    """Return the pinned identity only when pinned by an explicit reviewer pick."""

    pinned = effective_proposal_sender(proposal, enrollment, alias_map=alias_map)
    if pinned is None or pinned.source != PinSource.REVIEWER_PICK.value:
        return None
    return pinned


def is_pin_authoritative(proposal: ProposalRecord, enrollment: EnrollmentRecord) -> bool:
    """Return True when the proposal pin overrides the live enrollment cascade.

    A ``reviewer_pick`` pin is authoritative in every status. A system
    ``resolved`` pin becomes authoritative once the proposal is frozen
    (``approved``, ``auto_approved``, or ``sent``); while still ``pending``,
    a system-resolved cache yields to live enrollment updates until approval.
    """

    if enrollment.sender_mode is None:
        return False
    source = _parse_pin_source(proposal.pinned_sender_source)
    email = normalize_email(proposal.pinned_sender_email)
    if source is None or not email:
        return False
    if source is PinSource.REVIEWER_PICK:
        return True
    return proposal.status in FROZEN_PROPOSAL_STATUSES


def enrollment_sender_email(
    enrollment: EnrollmentRecord,
    *,
    alias_map: DomainAliasMap | None = None,
) -> str:
    """Return the canonical effective sender email across the 4-tier cascade."""

    for raw in (
        enrollment.sender_email_override,
        enrollment.assigned_rep_email,
        enrollment.assigned_variant_sender_email,
        enrollment.refill_lane_owner_email,
    ):
        email = canonicalize_sender_email(raw, alias_map=alias_map)
        if email:
            return email
    return ""


def resolve_effective_sender(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
) -> SenderIdentity | None:
    """Single source of truth for display, dispatch, and filtering identity."""

    if is_pin_authoritative(proposal, enrollment):
        return effective_proposal_sender(proposal, enrollment, alias_map=alias_map)

    override_email = canonicalize_sender_email(
        enrollment.sender_email_override, alias_map=alias_map
    )
    if override_email:
        return SenderIdentity(
            name=str(enrollment.sender_name_override or "").strip(),
            email=override_email,
            source="enrollment_override",
        )

    rep_email = canonicalize_sender_email(
        enrollment.assigned_rep_email, alias_map=alias_map
    )
    if rep_email:
        return SenderIdentity(
            name=str(enrollment.assigned_rep_name or "").strip(),
            email=rep_email,
            source="assigned_rep",
        )

    variant_email = canonicalize_sender_email(
        enrollment.assigned_variant_sender_email, alias_map=alias_map
    )
    if variant_email:
        return SenderIdentity(name="", email=variant_email, source="assigned_variant")

    lane_email = canonicalize_sender_email(
        enrollment.refill_lane_owner_email, alias_map=alias_map
    )
    if lane_email:
        return SenderIdentity(name="", email=lane_email, source="refill_lane")

    if owner_fallback_enabled:
        owner_email = canonicalize_sender_email(
            enrollment.sequence_owner_email, alias_map=alias_map
        )
        if owner_email:
            return SenderIdentity(name="", email=owner_email, source="sequence_owner")

    return None


def resolve_display_sender(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
) -> SenderIdentity | None:
    """Resolve the sender rendered in approvals UI and merge-tag previews."""

    return resolve_effective_sender(
        proposal,
        enrollment,
        owner_fallback_enabled=owner_fallback_enabled,
        alias_map=alias_map,
    )


def resolve_dispatch_sender(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
) -> SenderIdentity | None:
    """Resolve the sender used at dispatch time (guaranteed parity with UI)."""

    return resolve_effective_sender(
        proposal,
        enrollment,
        owner_fallback_enabled=owner_fallback_enabled,
        alias_map=alias_map,
    )


def pin_sender_if_unset(
    proposal: ProposalRecord,
    *,
    email: str,
    name: str = "",
    source: PinSource | str = PinSource.RESOLVED,
    alias_map: DomainAliasMap | None = None,
) -> PinResult:
    """Pin unset sender fields on ``proposal`` without overwriting existing pins.

    An existing ``reviewer_pick`` or ``resolved`` pin is never overwritten.
    Backfilling a blank ``pinned_sender_name`` happens only when the proposal
    had no pinned email or already pinned the same sender identity.
    """

    effective_email = canonicalize_sender_email(email, alias_map=alias_map)
    if not effective_email:
        return PinResult(proposal=proposal, changed=False, updated_fields=())

    parsed_source = _parse_pin_source(source)
    if parsed_source is None:
        raise ValueError(f"unsupported pin source: {source!r}")

    effective_name = str(name or "").strip()
    existing_email = normalize_email(proposal.pinned_sender_email)
    existing_name = str(proposal.pinned_sender_name or "").strip()
    existing_source = str(proposal.pinned_sender_source or "").strip()

    updates: dict[str, Any] = {}
    updated_fields: list[str] = []

    if not existing_email:
        updates["pinned_sender_email"] = effective_email
        updated_fields.append("pinned_sender_email")
        if not existing_name and effective_name:
            updates["pinned_sender_name"] = effective_name
            updated_fields.append("pinned_sender_name")
        if not existing_source:
            updates["pinned_sender_source"] = parsed_source
            updated_fields.append("pinned_sender_source")
    else:
        same_sender = emails_share_identity(
            existing_email, effective_email, alias_map=alias_map
        )
        if same_sender and not existing_name and effective_name:
            updates["pinned_sender_name"] = effective_name
            updated_fields.append("pinned_sender_name")
        if same_sender and not existing_source:
            updates["pinned_sender_source"] = parsed_source
            updated_fields.append("pinned_sender_source")

    if not updated_fields:
        return PinResult(proposal=proposal, changed=False, updated_fields=())

    return PinResult(
        proposal=replace(proposal, **updates),
        changed=True,
        updated_fields=tuple(updated_fields),
    )


def approve_and_pin_proposal(
    proposal: ProposalRecord,
    enrollment: EnrollmentRecord,
    *,
    status: ProposalStatus = ProposalStatus.APPROVED,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
) -> ProposalRecord:
    """Lock the resolved sender onto a proposal at approval time."""

    if status not in {ProposalStatus.APPROVED, ProposalStatus.AUTO_APPROVED}:
        raise ValueError("approval status must be APPROVED or AUTO_APPROVED")

    resolved = resolve_effective_sender(
        proposal,
        enrollment,
        owner_fallback_enabled=owner_fallback_enabled,
        alias_map=alias_map,
    )
    updated = proposal
    if resolved is not None and enrollment.sender_mode is not None:
        source = (
            PinSource.REVIEWER_PICK
            if resolved.source == PinSource.REVIEWER_PICK.value
            else PinSource.RESOLVED
        )
        updated = pin_sender_if_unset(
            proposal,
            email=resolved.email,
            name=resolved.name,
            source=source,
            alias_map=alias_map,
        ).proposal
    return replace(updated, status=status)


def filter_by_effective_sender(
    records: Sequence[tuple[ProposalRecord, EnrollmentRecord]],
    sender_email: str,
    *,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
) -> list[tuple[ProposalRecord, EnrollmentRecord]]:
    """Filter ``(proposal, enrollment)`` pairs matching ``sender_email``."""

    if not normalize_email(sender_email):
        return []
    matched: list[tuple[ProposalRecord, EnrollmentRecord]] = []
    for proposal, enrollment in records:
        resolved = resolve_effective_sender(
            proposal,
            enrollment,
            owner_fallback_enabled=owner_fallback_enabled,
            alias_map=alias_map,
        )
        if resolved is not None and emails_share_identity(
            resolved.email, sender_email, alias_map=alias_map
        ):
            matched.append((proposal, enrollment))
    return matched


def build_effective_sender_sql_predicate(
    sender_email: str,
    *,
    owner_fallback_enabled: bool = False,
    alias_map: DomainAliasMap | None = None,
    placeholder: str = "%s",
    columns: Mapping[str, str] | None = None,
) -> SqlPredicate | None:
    """Build a parameterized SQL predicate isomorphic to ``filter_by_effective_sender``.

    Uses stored columns only, supports both PostgreSQL (``%s``) and SQLite
    (``?``) placeholders, and matches case-insensitively across every domain
    alias for ``sender_email``. Returns ``None`` for invalid emails.
    """

    aliases = email_alias_candidates(sender_email, alias_map=alias_map)
    if not aliases:
        return None

    col = dict(DEFAULT_SQL_COLUMNS)
    if columns:
        col.update(columns)

    params: list[Any] = []

    def _in_aliases(column_name: str) -> str:
        marks = ", ".join(placeholder for _ in aliases)
        params.extend(aliases)
        return f"LOWER(COALESCE({column_name}, '')) IN ({marks})"

    def _is_blank(column_name: str) -> str:
        return f"TRIM(COALESCE({column_name}, '')) = ''"

    def _not_blank(column_name: str) -> str:
        return f"TRIM(COALESCE({column_name}, '')) <> ''"

    frozen_statuses = tuple(sorted(s.value for s in FROZEN_PROPOSAL_STATUSES))

    def _pin_authoritative_sql() -> str:
        status_marks = ", ".join(placeholder for _ in frozen_statuses)
        params.append(PinSource.REVIEWER_PICK.value)
        params.extend(frozen_statuses)
        return (
            f"({col['sender_mode']} IS NOT NULL"
            f" AND {_not_blank(col['pinned_sender_email'])}"
            f" AND {_not_blank(col['pinned_sender_source'])}"
            f" AND (LOWER(TRIM({col['pinned_sender_source']})) = {placeholder}"
            f" OR LOWER(TRIM({col['status']})) IN ({status_marks})))"
        )

    pin_auth_true = _pin_authoritative_sql()
    pin_match = _in_aliases(col["pinned_sender_email"])

    pin_auth_false = _pin_authoritative_sql()
    no_override = _is_blank(col["sender_email_override"])
    no_rep = _is_blank(col["assigned_rep_email"])
    no_variant = _is_blank(col["assigned_variant_sender_email"])
    no_lane = _is_blank(col["refill_lane_owner_email"])

    override_match = _in_aliases(col["sender_email_override"])
    rep_match = _in_aliases(col["assigned_rep_email"])
    variant_match = _in_aliases(col["assigned_variant_sender_email"])
    lane_match = _in_aliases(col["refill_lane_owner_email"])

    cascade_parts = [
        override_match,
        f"({no_override} AND {rep_match})",
        f"({no_override} AND {no_rep} AND {variant_match})",
        f"({no_override} AND {no_rep} AND {no_variant} AND {lane_match})",
    ]
    if owner_fallback_enabled:
        owner_match = _in_aliases(col["sequence_owner_email"])
        cascade_parts.append(
            f"({no_override} AND {no_rep} AND {no_variant} AND {no_lane} AND {owner_match})"
        )

    cascade_sql = " OR ".join(cascade_parts)
    sql = f"(({pin_auth_true} AND {pin_match}) OR ((NOT {pin_auth_false}) AND ({cascade_sql})))"
    return SqlPredicate(sql=sql, params=tuple(params))
