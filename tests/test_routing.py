"""Behavioral tests for pin-first routing, domain aliasing, and SQL parity."""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest

from sender_lifecycle_guard.routing import (
    DomainAliasMap,
    EnrollmentRecord,
    PinSource,
    ProposalRecord,
    ProposalStatus,
    SenderMode,
    approve_and_pin_proposal,
    build_effective_sender_sql_predicate,
    canonicalize_sender_email,
    effective_proposal_sender,
    email_alias_candidates,
    emails_share_identity,
    enrollment_sender_email,
    filter_by_effective_sender,
    normalize_email,
    pin_sender_if_unset,
    resolve_dispatch_sender,
    resolve_display_sender,
    resolve_effective_sender,
    reviewer_pick_pinned_sender,
)


def _enrollment(**overrides: object) -> EnrollmentRecord:
    base: dict[str, object] = {
        "enrollment_id": "enr-1",
        "organization_id": "org-1",
        "sender_mode": SenderMode.PIN_FIRST,
        "sender_email_override": "rep-a@acme.example",
        "sender_name_override": "Rep A",
        "assigned_rep_email": "rep-b@acme.example",
        "assigned_rep_name": "Rep B",
        "assigned_variant_sender_email": "variant@acme.example",
        "refill_lane_owner_email": "lane@acme.example",
        "sequence_owner_email": "owner@acme.example",
    }
    base.update(overrides)
    return EnrollmentRecord(**base)  # type: ignore[arg-type]


def _proposal(**overrides: object) -> ProposalRecord:
    base: dict[str, object] = {
        "proposal_id": "prop-1",
        "enrollment_id": "enr-1",
        "organization_id": "org-1",
        "status": ProposalStatus.PENDING,
    }
    base.update(overrides)
    return ProposalRecord(**base)  # type: ignore[arg-type]


def test_normalize_email_validates_and_lowercases() -> None:
    assert normalize_email("  Alice@Acme.Example ") == "alice@acme.example"
    assert normalize_email("not-an-email") == ""
    assert normalize_email("missing@tld") == ""
    assert normalize_email("") == ""
    assert normalize_email(None) == ""


def test_domain_alias_map_canonicalizes_and_matches_bidirectionally() -> None:
    aliases = DomainAliasMap({"acme.example": "mail.acme.example"})

    assert canonicalize_sender_email("Alice@Acme.Example", alias_map=aliases) == (
        "alice@mail.acme.example"
    )
    assert email_alias_candidates("alice@acme.example", alias_map=aliases) == (
        "alice@mail.acme.example",
        "alice@acme.example",
    )
    assert email_alias_candidates("alice@mail.acme.example", alias_map=aliases) == (
        "alice@mail.acme.example",
        "alice@acme.example",
    )
    assert emails_share_identity(
        "ALICE@acme.example", "alice@mail.acme.example", alias_map=aliases
    )
    assert not emails_share_identity(
        "alice@acme.example", "bob@mail.acme.example", alias_map=aliases
    )


def test_domain_alias_map_rejects_malformed_domain() -> None:
    with pytest.raises(ValueError, match="invalid domain alias"):
        DomainAliasMap({"bad domain": "mail.acme.example"})


def test_precedence_reviewer_pick_beats_resolved_and_enrollment_in_every_status() -> None:
    enrollment = _enrollment(sender_email_override="rep-override@acme.example")
    for status in (
        ProposalStatus.PENDING,
        ProposalStatus.APPROVED,
        ProposalStatus.AUTO_APPROVED,
        ProposalStatus.SENT,
    ):
        proposal = _proposal(
            status=status,
            pinned_sender_email="reviewer-pick@acme.example",
            pinned_sender_name="Picked Rep",
            pinned_sender_source=PinSource.REVIEWER_PICK,
        )
        display = resolve_display_sender(proposal, enrollment)
        dispatch = resolve_dispatch_sender(proposal, enrollment)
        assert display == dispatch
        assert display is not None
        assert display.email == "reviewer-pick@acme.example"
        assert display.name == "Picked Rep"
        assert display.source == "reviewer_pick"


def test_resolved_pin_authoritative_when_frozen_and_prevents_shows_a_sends_b_drift() -> None:
    aliases = DomainAliasMap({"acme.example": "mail.acme.example"})
    initial_enrollment = _enrollment(
        sender_email_override="rep-a@acme.example",
        sender_name_override="Rep A",
    )
    pending = _proposal(status=ProposalStatus.PENDING)

    approved = approve_and_pin_proposal(pending, initial_enrollment, alias_map=aliases)
    assert approved.status is ProposalStatus.APPROVED
    assert approved.pinned_sender_email == "rep-a@mail.acme.example"
    assert approved.pinned_sender_source is PinSource.RESOLVED

    # Later, enrollment override mutates to Rep B. Both UI and dispatch must still use Rep A.
    drifted_enrollment = replace(
        initial_enrollment,
        sender_email_override="rep-b@acme.example",
        sender_name_override="Rep B",
    )
    display = resolve_display_sender(approved, drifted_enrollment, alias_map=aliases)
    dispatch = resolve_dispatch_sender(approved, drifted_enrollment, alias_map=aliases)
    assert display == dispatch
    assert display is not None
    assert display.email == "rep-a@mail.acme.example"
    assert display.name == "Rep A"
    assert display.source == "resolved"


def test_pending_resolved_pin_yields_to_live_enrollment_cascade_until_approved() -> None:
    enrollment = _enrollment(sender_email_override="live-rep@acme.example")
    pending = _proposal(
        status=ProposalStatus.PENDING,
        pinned_sender_email="stale-cache@acme.example",
        pinned_sender_source=PinSource.RESOLVED,
    )
    # Direct pin inspection sees the resolved pin...
    pin = effective_proposal_sender(pending, enrollment)
    assert pin is not None and pin.email == "stale-cache@acme.example"
    assert reviewer_pick_pinned_sender(pending, enrollment) is None

    # ...while display and dispatch honor the live enrollment cascade before approval locks it.
    display = resolve_display_sender(pending, enrollment)
    dispatch = resolve_dispatch_sender(pending, enrollment)
    assert display == dispatch
    assert display is not None
    assert display.email == "live-rep@acme.example"
    assert display.source == "enrollment_override"


def test_legacy_sender_mode_none_bypasses_pins_unchanged() -> None:
    legacy_enrollment = _enrollment(
        sender_mode=None,
        sender_email_override="override@acme.example",
    )
    proposal = _proposal(
        status=ProposalStatus.APPROVED,
        pinned_sender_email="pinned@acme.example",
        pinned_sender_source=PinSource.REVIEWER_PICK,
    )
    assert effective_proposal_sender(proposal, legacy_enrollment) is None
    assert reviewer_pick_pinned_sender(proposal, legacy_enrollment) is None
    resolved = resolve_effective_sender(proposal, legacy_enrollment)
    assert resolved is not None
    assert resolved.email == "override@acme.example"
    assert resolved.source == "enrollment_override"


def test_pin_sender_if_unset_preserves_existing_reviewer_pick_and_is_idempotent() -> None:
    picked = _proposal(
        pinned_sender_email="picked@acme.example",
        pinned_sender_name="",
        pinned_sender_source=PinSource.REVIEWER_PICK,
    )
    # Different sender must NOT overwrite email, source, or backfill a mismatched name.
    attempt_other = pin_sender_if_unset(
        picked,
        email="other@acme.example",
        name="Other Rep",
        source=PinSource.RESOLVED,
    )
    assert attempt_other.changed is False
    assert attempt_other.updated_fields == ()
    assert attempt_other.proposal == picked

    # Same sender may backfill an empty name without changing source.
    attempt_same = pin_sender_if_unset(
        picked,
        email="picked@acme.example",
        name="Picked Rep",
        source=PinSource.RESOLVED,
    )
    assert attempt_same.changed is True
    assert attempt_same.updated_fields == ("pinned_sender_name",)
    assert attempt_same.proposal.pinned_sender_name == "Picked Rep"
    assert attempt_same.proposal.pinned_sender_source is PinSource.REVIEWER_PICK

    # Repeat call is a no-op.
    repeat = pin_sender_if_unset(
        attempt_same.proposal,
        email="picked@acme.example",
        name="Picked Rep",
        source=PinSource.RESOLVED,
    )
    assert repeat.changed is False
    assert repeat.updated_fields == ()


def test_pin_sender_if_unset_ignores_blank_or_invalid_email() -> None:
    draft = _proposal()
    result = pin_sender_if_unset(draft, email="invalid-email", name="Nobody")
    assert result.changed is False
    assert result.proposal == draft


def test_enrollment_cascade_four_tiers_and_optional_sequence_owner_fallback() -> None:
    tier1 = _enrollment(sender_email_override="override@acme.example")
    tier2 = _enrollment(sender_email_override="", assigned_rep_email="rep@acme.example")
    tier3 = _enrollment(
        sender_email_override="",
        assigned_rep_email="",
        assigned_variant_sender_email="variant@acme.example",
    )
    tier4 = _enrollment(
        sender_email_override="",
        assigned_rep_email="",
        assigned_variant_sender_email="",
        refill_lane_owner_email="lane@acme.example",
    )
    tier5 = _enrollment(
        sender_email_override="",
        assigned_rep_email="",
        assigned_variant_sender_email="",
        refill_lane_owner_email="",
        sequence_owner_email="owner@acme.example",
    )

    assert enrollment_sender_email(tier1) == "override@acme.example"
    assert enrollment_sender_email(tier2) == "rep@acme.example"
    assert enrollment_sender_email(tier3) == "variant@acme.example"
    assert enrollment_sender_email(tier4) == "lane@acme.example"
    assert enrollment_sender_email(tier5) == ""

    empty_prop = _proposal()
    assert resolve_effective_sender(empty_prop, tier5, owner_fallback_enabled=False) is None
    owner_resolved = resolve_effective_sender(empty_prop, tier5, owner_fallback_enabled=True)
    assert owner_resolved is not None
    assert owner_resolved.email == "owner@acme.example"
    assert owner_resolved.source == "sequence_owner"


def test_filter_and_sql_predicate_fail_closed_on_invalid_email() -> None:
    pair = (_proposal(), _enrollment())
    assert filter_by_effective_sender([pair], "not-valid") == []
    assert build_effective_sender_sql_predicate("not-valid") is None


def test_approve_and_pin_preserves_reviewer_pick_and_rejects_non_approval_status() -> None:
    enrollment = _enrollment(sender_email_override="rep-a@acme.example")
    picked = _proposal(
        status=ProposalStatus.PENDING,
        pinned_sender_email="rep-b@acme.example",
        pinned_sender_name="Rep B",
        pinned_sender_source=PinSource.REVIEWER_PICK,
    )
    approved = approve_and_pin_proposal(
        picked, enrollment, status=ProposalStatus.AUTO_APPROVED
    )
    assert approved.status is ProposalStatus.AUTO_APPROVED
    assert approved.pinned_sender_email == "rep-b@acme.example"
    assert approved.pinned_sender_source is PinSource.REVIEWER_PICK

    with pytest.raises(ValueError, match="APPROVED or AUTO_APPROVED"):
        approve_and_pin_proposal(picked, enrollment, status=ProposalStatus.SENT)


def test_pin_sender_if_unset_rejects_unknown_source_and_multi_alias_group_matches() -> None:
    with pytest.raises(ValueError, match="unsupported pin source"):
        pin_sender_if_unset(_proposal(), email="rep@acme.example", source="guessed")

    aliases = DomainAliasMap(
        {
            "north.example": "send.example",
            "south.example": "send.example",
        }
    )
    assert emails_share_identity(
        "rep@north.example", "rep@south.example", alias_map=aliases
    )
    assert canonicalize_sender_email("rep@south.example", alias_map=aliases) == (
        "rep@send.example"
    )


def test_sql_predicate_matches_python_filter_100_percent_in_real_sqlite() -> None:
    aliases = DomainAliasMap({"acme.example": "mail.acme.example"})
    records: list[tuple[ProposalRecord, EnrollmentRecord]] = [
        # 1. Pending reviewer_pick beats enrollment override (via alias domain)
        (
            _proposal(
                proposal_id="p1",
                enrollment_id="e1",
                status=ProposalStatus.PENDING,
                pinned_sender_email="rep-a@acme.example",
                pinned_sender_source=PinSource.REVIEWER_PICK,
            ),
            _enrollment(
                enrollment_id="e1",
                sender_mode=SenderMode.PIN_FIRST,
                sender_email_override="rep-b@mail.acme.example",
            ),
        ),
        # 2. Approved resolved pin beats drifted enrollment override
        (
            _proposal(
                proposal_id="p2",
                enrollment_id="e2",
                status=ProposalStatus.APPROVED,
                pinned_sender_email="rep-a@mail.acme.example",
                pinned_sender_source=PinSource.RESOLVED,
            ),
            _enrollment(
                enrollment_id="e2",
                sender_mode=SenderMode.PIN_FIRST,
                sender_email_override="rep-b@acme.example",
            ),
        ),
        # 3. Pending resolved pin falls through to live enrollment override
        (
            _proposal(
                proposal_id="p3",
                enrollment_id="e3",
                status=ProposalStatus.PENDING,
                pinned_sender_email="rep-a@mail.acme.example",
                pinned_sender_source=PinSource.RESOLVED,
            ),
            _enrollment(
                enrollment_id="e3",
                sender_mode=SenderMode.PIN_FIRST,
                sender_email_override="rep-b@acme.example",
            ),
        ),
        # 4. Legacy sender_mode=None ignores pin and falls back to assigned_rep
        (
            _proposal(
                proposal_id="p4",
                enrollment_id="e4",
                status=ProposalStatus.APPROVED,
                pinned_sender_email="rep-a@mail.acme.example",
                pinned_sender_source=PinSource.REVIEWER_PICK,
            ),
            _enrollment(
                enrollment_id="e4",
                sender_mode=None,
                sender_email_override="",
                assigned_rep_email="rep-c@acme.example",
            ),
        ),
        # 5. Assigned variant tier
        (
            _proposal(proposal_id="p5", enrollment_id="e5", status=ProposalStatus.PENDING),
            _enrollment(
                enrollment_id="e5",
                sender_email_override="",
                assigned_rep_email="",
                assigned_variant_sender_email="rep-a@acme.example",
                refill_lane_owner_email="rep-b@acme.example",
            ),
        ),
        # 6. Refill lane tier
        (
            _proposal(proposal_id="p6", enrollment_id="e6", status=ProposalStatus.AUTO_APPROVED),
            _enrollment(
                enrollment_id="e6",
                sender_email_override="",
                assigned_rep_email="",
                assigned_variant_sender_email="",
                refill_lane_owner_email="rep-b@mail.acme.example",
            ),
        ),
        # 7. Sequence owner fallback only
        (
            _proposal(proposal_id="p7", enrollment_id="e7", status=ProposalStatus.PENDING),
            _enrollment(
                enrollment_id="e7",
                sender_email_override="",
                assigned_rep_email="",
                assigned_variant_sender_email="",
                refill_lane_owner_email="",
                sequence_owner_email="owner@acme.example",
            ),
        ),
        # 8. Sent resolved pin beats override
        (
            _proposal(
                proposal_id="p8",
                enrollment_id="e8",
                status=ProposalStatus.SENT,
                pinned_sender_email="rep-c@mail.acme.example",
                pinned_sender_source=PinSource.RESOLVED,
            ),
            _enrollment(
                enrollment_id="e8",
                sender_mode=SenderMode.EXPLICIT,
                sender_email_override="rep-a@acme.example",
            ),
        ),
    ]

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE enrollments (
            enrollment_id TEXT PRIMARY KEY,
            sender_mode TEXT,
            sender_email_override TEXT,
            assigned_rep_email TEXT,
            assigned_variant_sender_email TEXT,
            refill_lane_owner_email TEXT,
            sequence_owner_email TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE proposals (
            proposal_id TEXT PRIMARY KEY,
            enrollment_id TEXT NOT NULL,
            status TEXT NOT NULL,
            pinned_sender_email TEXT,
            pinned_sender_source TEXT
        )
        """
    )
    for prop, enr in records:
        conn.execute(
            "INSERT INTO enrollments VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                enr.enrollment_id,
                enr.sender_mode.value if enr.sender_mode is not None else None,
                enr.sender_email_override,
                enr.assigned_rep_email,
                enr.assigned_variant_sender_email,
                enr.refill_lane_owner_email,
                enr.sequence_owner_email,
            ),
        )
        conn.execute(
            "INSERT INTO proposals VALUES (?, ?, ?, ?, ?)",
            (
                prop.proposal_id,
                prop.enrollment_id,
                prop.status.value,
                prop.pinned_sender_email,
                str(prop.pinned_sender_source),
            ),
        )

    for owner_fallback in (False, True):
        for query_sender in (
            "rep-a@acme.example",
            "rep-a@mail.acme.example",
            "rep-b@acme.example",
            "rep-c@mail.acme.example",
            "owner@acme.example",
            "nobody@acme.example",
        ):
            py_ids = sorted(
                prop.proposal_id
                for prop, _ in filter_by_effective_sender(
                    records,
                    query_sender,
                    owner_fallback_enabled=owner_fallback,
                    alias_map=aliases,
                )
            )
            pred = build_effective_sender_sql_predicate(
                query_sender,
                owner_fallback_enabled=owner_fallback,
                alias_map=aliases,
                placeholder="?",
            )
            assert pred is not None
            rows = conn.execute(
                f"""
                SELECT p.proposal_id
                FROM proposals p
                JOIN enrollments e ON e.enrollment_id = p.enrollment_id
                WHERE {pred.sql}
                ORDER BY p.proposal_id
                """,
                pred.params,
            ).fetchall()
            sql_ids = [row[0] for row in rows]
            assert sql_ids == py_ids, (
                f"SQL/Python divergence for sender={query_sender} "
                f"owner_fallback={owner_fallback}: sql={sql_ids} py={py_ids}"
            )
    conn.close()
