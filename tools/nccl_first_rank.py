#!/usr/bin/env python3
"""Offline NCCL / torchrun / Slurm first-failed-rank ("patient zero") triage tool.

Separates earliest initiating failures (CUDA exceptions, host cgroup OOM kills,
duplicate GPU mapping, socket bootstrap errors, IB/RoCE completions, Blackwell
P2P errors) from downstream collective watchdog timeouts and ChildFailedError
cascade wrappers across multi-rank training logs.

Reference: https://denpex.com/tools/nccl-log-decoder
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

RULES: list[dict[str, object]] = [
    {
        "kind": "cuda",
        "title": "CUDA failure signal",
        "secondary": False,
        "pattern": re.compile(
            r"cuda error|illegal memory access|device-side assert|cuda(?:\.|\s+out\s+of\s+|\s+)memory|torch\.OutOfMemoryError|CUDA out of memory",
            re.IGNORECASE,
        ),
        "meaning": "A local CUDA kernel error or allocation failure prevented this rank from reaching collectives.",
        "action": "Inspect this rank first with CUDA_LAUNCH_BLOCKING=1 and preserve host dmesg Xid/OOM evidence.",
    },
    {
        "kind": "host-oom",
        "title": "Rank killed by host or cgroup memory pressure",
        "secondary": False,
        "pattern": re.compile(
            r"killed process|oom-kill|out of memory:\s*killed|cgroup.*memory.*oom|slurmstepd.*oom-kill|signal 9\s*\(sigkill\)",
            re.IGNORECASE,
        ),
        "meaning": "The Linux kernel or Slurm cgroup killed the rank; surviving peers time out waiting in NCCL.",
        "action": "Check dmesg -T | grep -i oom and sacct/cgroup memory limits for the killed rank host.",
    },
    {
        "kind": "duplicate-gpu",
        "title": "Duplicate GPU assignment across ranks",
        "secondary": False,
        "pattern": re.compile(r"duplicate gpu detected|same physical gpu", re.IGNORECASE),
        "meaning": "Two ranks resolved onto the same physical GPU from a CUDA_VISIBLE_DEVICES / LOCAL_RANK mismatch.",
        "action": "Print RANK, LOCAL_RANK, CUDA_VISIBLE_DEVICES, and GPU UUID on every rank and fix launcher mapping.",
    },
    {
        "kind": "socket-interface",
        "title": "NCCL bootstrap socket interface not found",
        "secondary": False,
        "pattern": re.compile(
            r"bootstrap.*no socket interface found|nccl_socket_ifname.*not found",
            re.IGNORECASE,
        ),
        "meaning": "NCCL could not bind the advertised network interface inside the host/container namespace.",
        "action": "Run ip -br addr inside the container and set NCCL_SOCKET_IFNAME to a valid shared interface.",
    },
    {
        "kind": "connect-refused",
        "title": "NCCL bootstrap connection refused",
        "secondary": False,
        "pattern": re.compile(
            r"bootstrap.*connect.*connection refused|call to connect returned connection refused|connect\(\)\s+failed:\s*connection refused",
            re.IGNORECASE,
        ),
        "meaning": "A peer TCP rendezvous address rejected the connection because of a dead peer or mismatched port/firewall.",
        "action": "Verify MASTER_ADDR, MASTER_PORT, firewall rules, and liveness of rank 0 on the host network.",
    },
    {
        "kind": "ib-completion",
        "title": "InfiniBand or RoCE completion error",
        "secondary": False,
        "pattern": re.compile(
            r"net/ib.*(?:completion with error|got completion from peer.*(?:error|status))|ibv_poll_cq.*(?:error|failed)|got completion from peer.*(?:error|status)",
            re.IGNORECASE,
        ),
        "meaning": "The RDMA verbs queue reported a failed work completion on link/GID/HCA.",
        "action": "Capture NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET, ibstat, and port error counters on both peers.",
    },
    {
        "kind": "blackwell-p2p",
        "title": "NVLink / MNNVL / P2P import failure",
        "secondary": False,
        "pattern": re.compile(
            r"cuMemImportFromShareableHandle|P2P.*(?:unsupported|failed)|nvlink.*peer.*access.*failed",
            re.IGNORECASE,
        ),
        "meaning": "GPU peer-to-peer memory handle import or NVLink P2P mapping failed during collective setup.",
        "action": "Verify nvidia-fabricmanager status, driver/CUDA parity, and topology with nvidia-smi topo -m.",
    },
    {
        "kind": "unhandled-system",
        "title": "Unhandled NCCL system error",
        "secondary": True,
        "pattern": re.compile(
            r"nccl(?:SystemError| error:\s*unhandled system error)|unhandled system error",
            re.IGNORECASE,
        ),
        "meaning": "Generic wrapper reported when an underlying socket, /dev/shm, or RDMA call failed.",
        "action": "Re-run with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET and capture preceding errno lines.",
    },
    {
        "kind": "watchdog-timeout",
        "title": "Collective watchdog timeout",
        "secondary": True,
        "pattern": re.compile(
            r"watchdog caught collective operation timeout|worknccl.*timeout|collective.*timed out",
            re.IGNORECASE,
        ),
        "meaning": "Surviving rank waited in a collective for a stalled or crashed peer; victim symptom.",
        "action": "Ignore victim timeout ranks and investigate the earliest non-timeout rank error.",
    },
    {
        "kind": "launcher-wrapper",
        "title": "Distributed launcher reported a failed child",
        "secondary": True,
        "pattern": re.compile(
            r"childfailederror|processgroupnccl.*exception|elastic.*failed",
            re.IGNORECASE,
        ),
        "meaning": "torchrun/launcher exit summary emitted after the underlying rank failure.",
        "action": "Read the child rank log preceding this wrapper summary.",
    },
]

RANK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[rank\s*(\d+)\]", re.IGNORECASE),
    re.compile(r"(?:^|\W)(?:global_)?rank\s*[=: ]\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\[\d+,(\d+)\]\s*<[^>]+>"),
    re.compile(r":\d+:\d+\s+\[(\d+)\]"),
)
HOST_RE = re.compile(r"\[([a-zA-Z0-9._-]+):\d+\]|\bon\s+([a-zA-Z0-9._-]+)\s+failed")
TS_RE = re.compile(r"^\[?(\d{4}-\d{2}-\d{2}[T ][0-9:.+\-Z]+)\]?")


@dataclass
class NcclEvent:
    line_number: int
    kind: str
    title: str
    rank: int | None
    host: str | None
    timestamp: str | None
    secondary: bool
    raw_line: str


def _extract_rank(line: str) -> int | None:
    for pattern in RANK_PATTERNS:
        match = pattern.search(line)
        if match:
            return int(match.group(1))
    return None


def _extract_host(line: str) -> str | None:
    match = HOST_RE.search(line)
    if not match:
        return None
    return match.group(1) or match.group(2)


def analyze_nccl_logs(text: str) -> dict[str, object]:
    """Identify initiating rank and separate downstream watchdog cascades."""
    events: list[NcclEvent] = []
    ranks_seen: set[int] = set()
    timeout_ranks: set[int] = set()

    for idx, line in enumerate(text.splitlines(), start=1):
        rank = _extract_rank(line)
        if rank is not None:
            ranks_seen.add(rank)
        host = _extract_host(line)
        ts_match = TS_RE.match(line.strip())
        ts = ts_match.group(1) if ts_match else None

        for rule in RULES:
            pattern: re.Pattern[str] = rule["pattern"]  # type: ignore[assignment]
            if pattern.search(line):
                kind = str(rule["kind"])
                ev = NcclEvent(
                    line_number=idx,
                    kind=kind,
                    title=str(rule["title"]),
                    rank=rank,
                    host=host,
                    timestamp=ts,
                    secondary=bool(rule["secondary"]),
                    raw_line=line.strip(),
                )
                events.append(ev)
                if kind == "watchdog-timeout" and rank is not None:
                    timeout_ranks.add(rank)
                break

    primary_events = [ev for ev in events if not ev.secondary]
    if primary_events:
        first_cause = primary_events[0]
        primary_confirmed = True
    else:
        non_launcher = [ev for ev in events if ev.kind != "launcher-wrapper"]
        first_cause = non_launcher[0] if non_launcher else (events[0] if events else None)
        primary_confirmed = False

    first_rule = (
        next(r for r in RULES if r["kind"] == first_cause.kind) if first_cause else None
    )

    commands = [
        "NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET <failing_command>",
        "ip -br addr",
        "nvidia-smi topo -m",
    ]
    if first_cause and first_cause.kind == "ib-completion":
        commands.append("ibstat && perfquery")
    elif first_cause and first_cause.kind == "host-oom":
        commands.append("dmesg -T | grep -iE 'oom|killed process'")
    elif first_cause and first_cause.kind == "cuda":
        commands.append("CUDA_LAUNCH_BLOCKING=1 <failing_command>")

    return {
        "primary_kind": first_cause.kind if first_cause else "none",
        "primary_title": first_cause.title if first_cause else "No NCCL or distributed failure signal matched",
        "primary_confirmed": primary_confirmed,
        "initiating_rank": first_cause.rank if first_cause else None,
        "initiating_host": first_cause.host if first_cause else None,
        "ranks_seen": sorted(ranks_seen),
        "timeout_ranks": sorted(timeout_ranks),
        "cascade_events_suppressed": max(0, len(events) - (1 if first_cause else 0)),
        "first_action": str(first_rule["action"]) if first_rule else "Capture per-rank stdout/stderr with NCCL_DEBUG=INFO.",
        "events": [asdict(ev) for ev in events],
        "recommended_commands": commands,
        "references": {
            "nccl_log_decoder": "https://denpex.com/tools/nccl-log-decoder",
            "first_failed_rank_guide": "https://denpex.com/guides/identify-first-failed-rank",
            "pytorch_distributed_docs": "https://pytorch.org/docs/stable/distributed.html",
        },
    }


def format_markdown(report: dict[str, object]) -> str:
    """Format multi-rank triage results as Markdown with zero banned dashes."""
    if report["primary_kind"] == "none":
        return (
            "## NCCL First-Failed-Rank Triage\n\n"
            "- Result: No NCCL or distributed launcher error lines detected.\n"
            "- Reference: https://denpex.com/tools/nccl-log-decoder\n"
        )

    lines = [
        "## NCCL First-Failed-Rank Triage",
        "",
        f"- Initiating signal: `{report['primary_kind']}` ({report['primary_title']})",
        f"- Root cause confirmed before cascade: `{report['primary_confirmed']}`",
        f"- Initiating rank (patient zero): `{report['initiating_rank']}` (host: `{report['initiating_host']}`)",
        f"- Downstream watchdog timeout victim ranks: `{report['timeout_ranks']}`",
        f"- All ranks seen: `{report['ranks_seen']}`",
        f"- First action: {report['first_action']}",
        "",
        "### Next Verification Commands",
    ]
    for cmd in report["recommended_commands"]:
        lines.append(f"- `{cmd}`")
    lines.extend([
        "",
        "### References",
        "- Denpex NCCL Log Decoder: https://denpex.com/tools/nccl-log-decoder",
        "- First Failed Rank Guide: https://denpex.com/guides/identify-first-failed-rank",
        "- PyTorch Distributed Docs: https://pytorch.org/docs/stable/distributed.html",
    ])
    return "\n".join(lines)


def _read_inputs(paths: Iterable[str]) -> str:
    path_list = list(paths)
    if not path_list or path_list == ["-"]:
        return sys.stdin.read()
    return "\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in path_list)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Identify the earliest failing rank across NCCL, torchrun, and Slurm logs."
    )
    parser.add_argument("paths", nargs="*", help="Log file path(s), or '-' / omitted for stdin.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    report = analyze_nccl_logs(_read_inputs(args.paths))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
