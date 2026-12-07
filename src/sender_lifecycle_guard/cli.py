"""Command-line interface for sender-lifecycle-guard."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from sender_lifecycle_guard.advisory_lock import (
    InMemoryAdvisoryLock,
    derive_advisory_lock_keys,
)
from sender_lifecycle_guard.freeze import (
    ApprovalRecord,
    InMemoryLifecycleStore,
    PreGenerationJobRecord,
    ProviderTaskEvidence,
    RefillLaneRecord,
    ScheduledDispatchRecord,
    freeze_departed_sender,
)
from sender_lifecycle_guard.routing import (
    DomainAliasMap,
    EnrollmentRecord,
    EnrollmentStatus,
    PinSource,
    ProposalRecord,
    ProposalStatus,
    SenderMode,
    approve_and_pin_proposal,
    build_effective_sender_sql_predicate,
    effective_proposal_sender,
    filter_by_effective_sender,
    resolve_dispatch_sender,
    resolve_display_sender,
)
from sender_lifecycle_guard.transition import (
    DepartedSenderTransitionError,
    TransitionStrategy,
    execute_transition,
    preview_transition,
)


def _parse_aliases(items: Sequence[str]) -> DomainAliasMap | None:
    if not items:
        return None
    mapping: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"alias must use SOURCE=CANONICAL format: {raw!r}")
        src, dst = raw.split("=", 1)
        mapping[src.strip()] = dst.strip()
    return DomainAliasMap(mapping)


def _run_route(args: argparse.Namespace) -> int:
    alias_map = _parse_aliases(args.alias or [])
    sender_mode = None if args.sender_mode == "legacy" else SenderMode(args.sender_mode)
    enrollment = EnrollmentRecord(
        enrollment_id="enr-cli",
        organization_id="org-cli",
        sender_mode=sender_mode,
        sender_email_override=args.enrollment_sender or "",
        assigned_rep_email=args.assigned_rep or "",
        assigned_variant_sender_email=args.variant_sender or "",
        refill_lane_owner_email=args.lane_owner or "",
        sequence_owner_email=args.sequence_owner or "",
    )
    proposal = ProposalRecord(
        proposal_id="prop-cli",
        enrollment_id="enr-cli",
        organization_id="org-cli",
        status=ProposalStatus(args.status),
        pinned_sender_email=args.pinned_email or "",
        pinned_sender_name=args.pinned_name or "",
        pinned_sender_source=args.pinned_source or "",
    )

    display = resolve_display_sender(
        proposal,
        enrollment,
        owner_fallback_enabled=args.owner_fallback,
        alias_map=alias_map,
    )
    dispatch = resolve_dispatch_sender(
        proposal,
        enrollment,
        owner_fallback_enabled=args.owner_fallback,
        alias_map=alias_map,
    )
    pin = effective_proposal_sender(proposal, enrollment, alias_map=alias_map)

    payload: dict[str, Any] = {
        "display_sender": asdict(display) if display else None,
        "dispatch_sender": asdict(dispatch) if dispatch else None,
        "parity": display == dispatch,
        "proposal_pin": asdict(pin) if pin else None,
    }
    if args.filter_sender:
        matched = filter_by_effective_sender(
            [(proposal, enrollment)],
            args.filter_sender,
            owner_fallback_enabled=args.owner_fallback,
            alias_map=alias_map,
        )
        sql_pred = build_effective_sender_sql_predicate(
            args.filter_sender,
            owner_fallback_enabled=args.owner_fallback,
            alias_map=alias_map,
        )
        payload["filter_sender"] = args.filter_sender
        payload["filter_matched"] = bool(matched)
        payload["sql_predicate"] = (
            {"sql": sql_pred.sql, "params": list(sql_pred.params)}
            if sql_pred is not None
            else None
        )

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        email = display.email if display else "<none>"
        source = display.source if display else "none"
        print(f"effective_sender={email} source={source} parity={payload['parity']}")
        if args.filter_sender:
            print(f"filter_matched={payload['filter_matched']}")
    return 0


def _build_sample_store(
    *,
    organization_id: str,
    departed_sender: str,
    target_sender: str,
    target_capacity: Decimal,
) -> InMemoryLifecycleStore:
    store = InMemoryLifecycleStore()
    store.add_lane(
        RefillLaneRecord(
            lane_id="lane-rep-a",
            organization_id=organization_id,
            owner_email=departed_sender,
        )
    )
    for idx in (1, 2):
        enr_id = f"enr-00{idx}"
        prop_id = f"prop-00{idx}"
        store.add_enrollment(
            EnrollmentRecord(
                enrollment_id=enr_id,
                organization_id=organization_id,
                sequence_id="seq-outbound-1",
                status=EnrollmentStatus.ACTIVE,
                sender_mode=SenderMode.PIN_FIRST,
                sender_email_override=departed_sender,
                assigned_rep_email=departed_sender,
                assigned_rep_role="ae",
                refill_lane_id="lane-rep-a",
                refill_lane_owner_email=departed_sender,
                current_step_id=f"step-{idx}",
            )
        )
        store.add_proposal(
            ProposalRecord(
                proposal_id=prop_id,
                enrollment_id=enr_id,
                organization_id=organization_id,
                status=ProposalStatus.APPROVED,
                pinned_sender_email=departed_sender,
                pinned_sender_source=PinSource.RESOLVED,
            )
        )
        store.add_approval(
            ApprovalRecord(
                approval_id=f"appr-00{idx}",
                organization_id=organization_id,
                proposal_id=prop_id,
                enrollment_id=enr_id,
                sender_email=departed_sender,
            )
        )
        store.add_pre_generation_job(
            PreGenerationJobRecord(
                job_id=f"pregen-00{idx}",
                organization_id=organization_id,
                enrollment_id=enr_id,
                sender_email=departed_sender,
            )
        )
        store.add_scheduled_dispatch(
            ScheduledDispatchRecord(
                dispatch_id=f"disp-00{idx}",
                organization_id=organization_id,
                enrollment_id=enr_id,
                proposal_id=prop_id,
                sender_email=departed_sender,
            )
        )
    store.add_provider_task(
        ProviderTaskEvidence(
            link_id="crm-task-1",
            organization_id=organization_id,
            provider="crm",
            external_task_id="ext-9001",
            enrollment_id="enr-001",
        )
    )
    if target_sender:
        store.set_sender_capacity(
            organization_id=organization_id,
            sender_email=target_sender,
            capacity_units=target_capacity,
        )
    return store


def _load_workload_store(raw: dict[str, Any]) -> InMemoryLifecycleStore:
    store = InMemoryLifecycleStore()
    org = str(raw["organization_id"])
    for lane in raw.get("lanes", []):
        store.add_lane(
            RefillLaneRecord(
                lane_id=str(lane["lane_id"]),
                organization_id=org,
                owner_email=str(lane["owner_email"]),
                retired=bool(lane.get("retired", False)),
            )
        )
    for enr in raw.get("enrollments", []):
        mode_raw = enr.get("sender_mode", "pin_first")
        mode = None if mode_raw is None else SenderMode(str(mode_raw))
        store.add_enrollment(
            EnrollmentRecord(
                enrollment_id=str(enr["enrollment_id"]),
                organization_id=org,
                sequence_id=str(enr.get("sequence_id", "")),
                status=EnrollmentStatus(str(enr.get("status", "active"))),
                sender_mode=mode,
                sender_email_override=str(enr.get("sender_email_override", "")),
                assigned_rep_email=str(enr.get("assigned_rep_email", "")),
                assigned_rep_role=str(enr.get("assigned_rep_role", "")),
                refill_lane_id=str(enr.get("refill_lane_id", "")),
                refill_lane_owner_email=str(enr.get("refill_lane_owner_email", "")),
                current_step_id=str(enr.get("current_step_id", "")),
            )
        )
    for prop in raw.get("proposals", []):
        store.add_proposal(
            ProposalRecord(
                proposal_id=str(prop["proposal_id"]),
                enrollment_id=str(prop["enrollment_id"]),
                organization_id=org,
                status=ProposalStatus(str(prop.get("status", "pending"))),
                pinned_sender_email=str(prop.get("pinned_sender_email", "")),
                pinned_sender_name=str(prop.get("pinned_sender_name", "")),
                pinned_sender_source=str(prop.get("pinned_sender_source", "")),
            )
        )
    for appr in raw.get("approvals", []):
        store.add_approval(
            ApprovalRecord(
                approval_id=str(appr["approval_id"]),
                organization_id=org,
                proposal_id=str(appr.get("proposal_id", "")),
                enrollment_id=str(appr["enrollment_id"]),
                sender_email=str(appr["sender_email"]),
            )
        )
    for job in raw.get("pre_generation_jobs", []):
        store.add_pre_generation_job(
            PreGenerationJobRecord(
                job_id=str(job["job_id"]),
                organization_id=org,
                enrollment_id=str(job["enrollment_id"]),
                sender_email=str(job["sender_email"]),
            )
        )
    for disp in raw.get("scheduled_dispatches", []):
        store.add_scheduled_dispatch(
            ScheduledDispatchRecord(
                dispatch_id=str(disp["dispatch_id"]),
                organization_id=org,
                enrollment_id=str(disp["enrollment_id"]),
                proposal_id=str(disp.get("proposal_id", "")),
                sender_email=str(disp["sender_email"]),
            )
        )
    for sender_email, units in raw.get("sender_capacities", {}).items():
        store.set_sender_capacity(
            organization_id=org,
            sender_email=str(sender_email),
            capacity_units=Decimal(str(units)),
        )
    return store


def _run_preview_freeze(args: argparse.Namespace) -> int:
    lock = InMemoryAdvisoryLock()
    if args.input:
        raw_text = (
            sys.stdin.read()
            if args.input == "-"
            else Path(args.input).read_text(encoding="utf-8")
        )
        data = json.loads(raw_text)
        org = str(args.organization or data["organization_id"])
        sender = str(args.sender or data["departed_sender_email"])
        store = _load_workload_store(data)
    else:
        org = args.organization or "org-acme"
        sender = args.sender or "rep-a@acme.example"
        target_cap = Decimal(str(args.capacity))
        store = _build_sample_store(
            organization_id=org,
            departed_sender=sender,
            target_sender=args.target_sender or "rep-b@acme.example",
            target_capacity=target_cap,
        )

    freeze_res = freeze_departed_sender(
        store,
        lock,
        organization_id=org,
        sender_email=sender,
        source_provider="hris",
        source_reference="departure-evt-1",
        policy_snapshot={"require_capacity_check": True},
        cleanup_receipt={"mode": "dry_run", "provider_tasks_preserved": True},
    )

    strategy = TransitionStrategy(args.strategy)
    target = args.target_sender or (
        "rep-b@acme.example" if strategy is TransitionStrategy.REASSIGN else ""
    )
    allocations: list[dict[str, Any]] = []
    if strategy is not TransitionStrategy.STOP:
        for enr_id in freeze_res.inventory["enrollments"]:
            allocations.append(
                {
                    "enrollment_id": enr_id,
                    "target_sender_email": target,
                    "target_sender_role": "ae",
                    "target_lane_id": args.target_lane or "lane-rep-b",
                    "capacity_units": "1.00",
                }
            )

    preview = preview_transition(
        store,
        lock,
        organization_id=org,
        departed_sender_email=sender,
        strategy=strategy,
        idempotency_key=f"cli-preview-{org}-{sender}",
        actor_id="operator-cli",
        policy_snapshot={"require_capacity_check": True},
        target_sender_email=target,
        lane_allocations=allocations,
        provider_cleanup_receipt={"mode": "dry_run", "provider_tasks_preserved": True},
    )

    output = {
        "freeze_id": freeze_res.freeze_id,
        "created": freeze_res.created,
        "sender_email": freeze_res.sender_email,
        "advisory_lock_keys": list(
            derive_advisory_lock_keys(organization_id=org, sender_email=sender)
        ),
        "frozen_counts": {
            "enrollments": len(freeze_res.frozen_enrollment_ids),
            "approvals": len(freeze_res.frozen_approval_ids),
            "pre_generation_jobs": len(freeze_res.frozen_pre_generation_job_ids),
            "scheduled_dispatches": len(freeze_res.frozen_scheduled_dispatch_ids),
        },
        "hashes": {
            "inventory_hash": preview.inventory_hash,
            "policy_hash": preview.policy_hash,
            "lane_hash": preview.lane_hash,
            "cleanup_hash": preview.cleanup_hash,
            "request_hash": preview.request_hash,
        },
        "plan_id": preview.plan_id,
        "strategy": preview.strategy.value,
        "items": len(preview.items),
    }

    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        print(
            f"freeze_id={output['freeze_id']} sender={output['sender_email']} "
            f"strategy={output['strategy']} items={output['items']}"
        )
        print(f"inventory_hash={preview.inventory_hash[:16]}...")
        print(f"request_hash={preview.request_hash[:16]}...")
    return 0


def run_offline_demo() -> dict[str, Any]:
    """Execute the complete offline demonstration scenario and return results."""

    started = time.perf_counter()
    alias_map = DomainAliasMap({"acme.example": "mail.acme.example"})

    # 1. Pin-first routing eliminates Shows-A/Sends-B drift across domain aliases.
    enr_initial = EnrollmentRecord(
        enrollment_id="enr-001",
        organization_id="org-acme",
        sender_mode=SenderMode.PIN_FIRST,
        sender_email_override="rep-a@acme.example",
        sender_name_override="Rep A",
        assigned_rep_email="rep-a@acme.example",
        refill_lane_id="lane-rep-a",
        refill_lane_owner_email="rep-a@acme.example",
        current_step_id="step-1",
    )
    draft = ProposalRecord(
        proposal_id="prop-001",
        enrollment_id="enr-001",
        organization_id="org-acme",
        status=ProposalStatus.PENDING,
    )
    approved = approve_and_pin_proposal(draft, enr_initial, alias_map=alias_map)
    # Later, enrollment override drifts to Rep B, yet UI and dispatch stay locked on Rep A.
    enr_drifted = replace(
        enr_initial,
        sender_email_override="rep-b@acme.example",
        sender_name_override="Rep B",
    )
    ui_sender = resolve_display_sender(approved, enr_drifted, alias_map=alias_map)
    dispatch_sender = resolve_dispatch_sender(approved, enr_drifted, alias_map=alias_map)
    assert ui_sender is not None and dispatch_sender is not None
    assert ui_sender == dispatch_sender
    assert ui_sender.email == "rep-a@mail.acme.example"

    # 2. Atomic departed-sender freeze under bounded advisory lock.
    lock = InMemoryAdvisoryLock(default_timeout_ms=5_000)
    store = _build_sample_store(
        organization_id="org-acme",
        departed_sender="rep-a@mail.acme.example",
        target_sender="rep-b@mail.acme.example",
        target_capacity=Decimal("5.00"),
    )
    lock_keys = derive_advisory_lock_keys(
        organization_id="org-acme",
        sender_email="rep-a@mail.acme.example",
    )
    freeze_res = freeze_departed_sender(
        store,
        lock,
        organization_id="org-acme",
        sender_email="rep-a@acme.example",
        source_provider="hris",
        source_reference="offboard-42",
        policy_snapshot={"require_capacity_check": True},
        cleanup_receipt={"mode": "dry_run", "roster_observed_at": "2026-01-01T00:00:00Z"},
        bounded=True,
        alias_map=alias_map,
    )

    # 3. Preview a capacity-checked reassignment.
    allocations = [
        {
            "enrollment_id": enr_id,
            "target_sender_email": "rep-b@acme.example",
            "target_sender_role": "ae",
            "target_lane_id": "lane-rep-b",
            "capacity_units": "1.50",
        }
        for enr_id in freeze_res.inventory["enrollments"]
    ]
    preview = preview_transition(
        store,
        lock,
        organization_id="org-acme",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="demo-reassign-v1",
        actor_id="ops-admin-1",
        policy_snapshot={"require_capacity_check": True},
        target_sender_email="rep-b@acme.example",
        lane_allocations=allocations,
        provider_cleanup_receipt={"mode": "dry_run"},
        alias_map=alias_map,
    )

    # 4. Prove stale-preview hash rejection when inventory mutates mid-flight.
    store.add_enrollment(
        EnrollmentRecord(
            enrollment_id="enr-003",
            organization_id="org-acme",
            sequence_id="seq-outbound-1",
            status=EnrollmentStatus.PAUSED,
            sender_mode=SenderMode.PIN_FIRST,
            sender_email_override="rep-a@mail.acme.example",
            assigned_rep_email="rep-a@mail.acme.example",
            refill_lane_id="lane-rep-a",
            current_step_id="step-1",
        )
    )
    stale_reason = ""
    try:
        execute_transition(
            store,
            lock,
            organization_id="org-acme",
            plan_id=preview.plan_id,
            expected_request_hash=preview.request_hash,
            actor_id="ops-admin-1",
            alias_map=alias_map,
        )
    except DepartedSenderTransitionError as exc:
        stale_reason = exc.reason_code
    assert stale_reason == "stale_transition_inventory"

    # 5. Re-freeze updated inventory, re-preview, and execute cleanly.
    freeze_refreshed = freeze_departed_sender(
        store,
        lock,
        organization_id="org-acme",
        sender_email="rep-a@acme.example",
        policy_snapshot={"require_capacity_check": True},
        cleanup_receipt={"mode": "dry_run"},
        alias_map=alias_map,
    )
    refreshed_allocations = [
        {
            "enrollment_id": enr_id,
            "target_sender_email": "rep-b@acme.example",
            "target_sender_role": "ae",
            "target_lane_id": "lane-rep-b",
            "capacity_units": "1.50",
        }
        for enr_id in freeze_refreshed.inventory["enrollments"]
    ]
    preview_v2 = preview_transition(
        store,
        lock,
        organization_id="org-acme",
        departed_sender_email="rep-a@acme.example",
        strategy=TransitionStrategy.REASSIGN,
        idempotency_key="demo-reassign-v2",
        actor_id="ops-admin-1",
        policy_snapshot={"require_capacity_check": True},
        target_sender_email="rep-b@acme.example",
        lane_allocations=refreshed_allocations,
        provider_cleanup_receipt={"mode": "dry_run"},
        alias_map=alias_map,
    )
    result = execute_transition(
        store,
        lock,
        organization_id="org-acme",
        plan_id=preview_v2.plan_id,
        expected_request_hash=preview_v2.request_hash,
        actor_id="ops-admin-1",
        alias_map=alias_map,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    remaining_cap = store.sender_capacities[("org-acme", "rep-b@mail.acme.example")]

    return {
        "routing_parity": {
            "ui_sender": ui_sender.email,
            "dispatch_sender": dispatch_sender.email,
            "source": ui_sender.source,
            "parity": ui_sender == dispatch_sender,
        },
        "freeze": {
            "advisory_lock_keys": list(lock_keys),
            "inventory_hash": freeze_res.inventory_hash,
            "policy_hash": freeze_res.policy_hash,
            "lane_hash": freeze_res.lane_hash,
            "cleanup_hash": freeze_res.cleanup_hash,
            "frozen_enrollments": len(freeze_res.frozen_enrollment_ids),
            "frozen_approvals": len(freeze_res.frozen_approval_ids),
            "frozen_pre_generation_jobs": len(freeze_res.frozen_pre_generation_job_ids),
            "frozen_scheduled_dispatches": len(freeze_res.frozen_scheduled_dispatch_ids),
        },
        "stale_preview_rejected": stale_reason,
        "execution": {
            "plan_id": result.plan_id,
            "status": result.status.value,
            "reassigned_enrollments": list(result.enrollment_ids),
            "withdrawn_approvals": list(result.withdrawn_approval_ids),
            "cancelled_pre_generation_jobs": list(result.cancelled_pre_generation_job_ids),
            "cancelled_scheduled_dispatches": list(result.cancelled_scheduled_dispatch_ids),
            "rearmed_pre_generation_jobs": list(result.rearmed_pre_generation_job_ids),
            "remaining_target_capacity": str(remaining_cap),
        },
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _run_demo(args: argparse.Namespace) -> int:
    report = run_offline_demo()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print("== 1. Pin-first routing prevents UI-vs-dispatch drift ==")
    rp = report["routing_parity"]
    print(
        f"   ui={rp['ui_sender']} dispatch={rp['dispatch_sender']} "
        f"source={rp['source']} parity={rp['parity']}"
    )
    print("\n== 2. Atomic departed-sender freeze under bounded advisory lock ==")
    fr = report["freeze"]
    print(
        f"   lock_keys={tuple(fr['advisory_lock_keys'])} "
        f"frozen(enrollments={fr['frozen_enrollments']}, approvals={fr['frozen_approvals']}, "
        f"pregen={fr['frozen_pre_generation_jobs']}, "
        f"dispatches={fr['frozen_scheduled_dispatches']})"
    )
    print(
        f"   inventory_hash={fr['inventory_hash'][:16]}... "
        f"policy_hash={fr['policy_hash'][:16]}... "
        f"lane_hash={fr['lane_hash'][:16]}... "
        f"cleanup_hash={fr['cleanup_hash'][:16]}..."
    )
    print("\n== 3. Stale-preview rejection on mid-flight inventory mutation ==")
    print(f"   rejected reason_code={report['stale_preview_rejected']}")
    print("\n== 4. Hash-revalidated capacity-checked reassignment execution ==")
    ex = report["execution"]
    print(
        f"   status={ex['status']} reassigned={len(ex['reassigned_enrollments'])} "
        f"rearmed_jobs={len(ex['rearmed_pre_generation_jobs'])} "
        f"remaining_target_capacity={ex['remaining_target_capacity']}"
    )
    print(f"\nALL CHECKS PASSED in {report['elapsed_ms']:.2f} ms (zero network, stdlib only).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sender-lifecycle-guard",
        description="Pin-first sender routing and advisory-locked departed-sender lifecycle guard.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    route_p = subparsers.add_parser("route", help="Resolve effective sender for a proposal.")
    route_p.add_argument("--enrollment-sender", default="")
    route_p.add_argument("--assigned-rep", default="")
    route_p.add_argument("--variant-sender", default="")
    route_p.add_argument("--lane-owner", default="")
    route_p.add_argument("--sequence-owner", default="")
    route_p.add_argument("--pinned-email", default="")
    route_p.add_argument("--pinned-name", default="")
    route_p.add_argument("--pinned-source", choices=["", "reviewer_pick", "resolved"], default="")
    route_p.add_argument(
        "--status",
        choices=["pending", "approved", "auto_approved", "sent", "rejected"],
        default="approved",
    )
    route_p.add_argument(
        "--sender-mode",
        choices=["pin_first", "owner_routed", "explicit", "legacy"],
        default="pin_first",
    )
    route_p.add_argument("--owner-fallback", action="store_true")
    route_p.add_argument("--alias", action="append", default=[])
    route_p.add_argument("--filter-sender", default="")
    route_p.add_argument("--json", action="store_true")
    route_p.set_defaults(handler=_run_route)

    pf_p = subparsers.add_parser(
        "preview-freeze",
        help="Run atomic departed-sender freeze and transition preview.",
    )
    pf_p.add_argument("--input", default="", help="Path to JSON workload file (or '-' for stdin).")
    pf_p.add_argument("--organization", default="")
    pf_p.add_argument("--sender", default="")
    pf_p.add_argument("--strategy", choices=["stop", "reassign"], default="reassign")
    pf_p.add_argument("--target-sender", default="")
    pf_p.add_argument("--target-lane", default="lane-rep-b")
    pf_p.add_argument("--capacity", default="5.00")
    pf_p.add_argument("--json", action="store_true")
    pf_p.set_defaults(handler=_run_preview_freeze)

    demo_p = subparsers.add_parser("demo", help="Run the fast offline end-to-end demonstration.")
    demo_p.add_argument("--json", action="store_true")
    demo_p.set_defaults(handler=_run_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        handler = args.handler
        return int(handler(args))
    except (ValueError, DepartedSenderTransitionError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
