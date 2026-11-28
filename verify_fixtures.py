#!/usr/bin/env python3
"""Validate all 72 anonymized GPU failure fixtures and verify triage CLI tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

from tools.nccl_first_rank import analyze_nccl_logs
from tools.nvidia_smi_health_audit import audit_nvidia_smi
from tools.xid_triage import analyze_dmesg

ROOT = Path(__file__).parent
FIXTURES_DIR = ROOT / "fixtures"


def _check_https(url: str, fid: str, errors: list[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        errors.append(f"Fixture '{fid}' has invalid HTTPS URL '{url}'")


def main() -> int:
    errors: list[str] = []
    seen_ids: set[str] = set()
    total_count = 0

    # 1. Existing 25 upstream crash fixtures
    base_path = FIXTURES_DIR / "corpus-sample-25.json"
    if not base_path.exists():
        print(f"ERROR: Missing {base_path}", file=sys.stderr)
        return 1
    base_records = json.loads(base_path.read_text(encoding="utf-8"))
    if not isinstance(base_records, list) or len(base_records) != 25:
        errors.append(f"Expected 25 records in {base_path.name}, got {len(base_records)}")
    for idx, rec in enumerate(base_records):
        for field in ("failure_id", "source_url", "source_type", "failure_type", "title", "error_message"):
            val = rec.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{base_path.name}[{idx}] missing non-empty '{field}'")
        fid = rec.get("failure_id", f"base-{idx}")
        if fid in seen_ids:
            errors.append(f"Duplicate fixture ID '{fid}'")
        seen_ids.add(fid)
        _check_https(rec.get("source_url", ""), fid, errors)
    total_count += len(base_records)

    # 2. Xid dmesg corpus (20 cases) + verify xid_triage
    xid_path = FIXTURES_DIR / "xid-dmesg-corpus-20.json"
    xid_records = json.loads(xid_path.read_text(encoding="utf-8"))
    if not isinstance(xid_records, list) or len(xid_records) != 20:
        errors.append(f"Expected 20 records in {xid_path.name}")
    for rec in xid_records:
        fid = rec["fixture_id"]
        if fid in seen_ids:
            errors.append(f"Duplicate fixture ID '{fid}'")
        seen_ids.add(fid)
        _check_https(rec["source_doc_url"], fid, errors)
        res = analyze_dmesg(rec["raw_log"])
        if res["primary_xid"] != rec["expected_primary_xid"]:
            errors.append(f"{fid}: expected primary_xid={rec['expected_primary_xid']}, got {res['primary_xid']}")
        if res["primary_class"] != rec["expected_class"]:
            errors.append(f"{fid}: expected class={rec['expected_class']}, got {res['primary_class']}")
        if res["rma_candidate"] != rec["expected_rma_candidate"]:
            errors.append(f"{fid}: expected rma_candidate={rec['expected_rma_candidate']}, got {res['rma_candidate']}")
    total_count += len(xid_records)

    # 3. NCCL multi-node corpus (15 cases) + verify nccl_first_rank
    nccl_path = FIXTURES_DIR / "nccl-multinode-corpus-15.json"
    nccl_records = json.loads(nccl_path.read_text(encoding="utf-8"))
    if not isinstance(nccl_records, list) or len(nccl_records) != 15:
        errors.append(f"Expected 15 records in {nccl_path.name}")
    for rec in nccl_records:
        fid = rec["fixture_id"]
        if fid in seen_ids:
            errors.append(f"Duplicate fixture ID '{fid}'")
        seen_ids.add(fid)
        _check_https(rec["source_doc_url"], fid, errors)
        res = analyze_nccl_logs(rec["raw_log"])
        if res["primary_kind"] != rec["expected_primary_kind"]:
            errors.append(f"{fid}: expected primary_kind={rec['expected_primary_kind']}, got {res['primary_kind']}")
        if res["initiating_rank"] != rec["expected_initiating_rank"]:
            errors.append(f"{fid}: expected initiating_rank={rec['expected_initiating_rank']}, got {res['initiating_rank']}")
        if res["timeout_ranks"] != rec["expected_timeout_ranks"]:
            errors.append(f"{fid}: expected timeout_ranks={rec['expected_timeout_ranks']}, got {res['timeout_ranks']}")
    total_count += len(nccl_records)

    # 4. nvidia-smi health corpus (12 cases) + verify nvidia_smi_health_audit
    nsmi_path = FIXTURES_DIR / "nvidia-smi-health-corpus-12.json"
    nsmi_records = json.loads(nsmi_path.read_text(encoding="utf-8"))
    if not isinstance(nsmi_records, list) or len(nsmi_records) != 12:
        errors.append(f"Expected 12 records in {nsmi_path.name}")
    for rec in nsmi_records:
        fid = rec["fixture_id"]
        if fid in seen_ids:
            errors.append(f"Duplicate fixture ID '{fid}'")
        seen_ids.add(fid)
        _check_https(rec["source_doc_url"], fid, errors)
        res = audit_nvidia_smi(rec["raw_output"])
        if res["status"] != rec["expected_status"]:
            errors.append(f"{fid}: expected status={rec['expected_status']}, got {res['status']}")
        if sorted(res["flags"]) != sorted(rec["expected_flags"]):
            errors.append(f"{fid}: expected flags={rec['expected_flags']}, got {res['flags']}")
    total_count += len(nsmi_records)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"Verified {total_count} anonymized GPU failure fixtures across 4 corpora "
        f"(25 upstream signatures, 20 Xid dmesg, 15 NCCL multi-node, 12 nvidia-smi health)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
