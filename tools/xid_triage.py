#!/usr/bin/env python3
"""Offline NVIDIA Xid and PCIe AER dmesg log triage tool.

Reads dmesg / journalctl kernel logs from a file or stdin, separates teardown
events (such as Xid 45 and advisory Xid 154) from initiating faults, and maps
each event to documented fault classes and evidence-gathering commands.

Reference: https://denpex.com/xid and https://docs.nvidia.com/deploy/xid-errors/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

XID_CATALOG: dict[int, dict[str, object]] = {
    13: {
        "name": "Graphics Engine Exception",
        "klass": "software",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Illegal kernel operation, out-of-bounds memory access, or bad device pointer.",
        "action": "Run the failing workload under compute-sanitizer --tool memcheck and CUDA_LAUNCH_BLOCKING=1.",
    },
    31: {
        "name": "GPU memory page fault (MMU fault)",
        "klass": "software",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "GPU MMU rejected an unmapped address or invalid access permission.",
        "action": "Run compute-sanitizer --tool memcheck to locate the offending kernel allocation.",
    },
    32: {
        "name": "Invalid or corrupted push buffer stream",
        "klass": "either",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Driver rejected a malformed command stream; may indicate user/driver bug or upstream memory corruption.",
        "action": "Check dmesg for concurrent ECC Xid 48/94/95 on the same BDF and verify driver version.",
    },
    38: {
        "name": "Driver firmware error",
        "klass": "driver",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "NVIDIA driver firmware encountered an internal condition unrelated to user code.",
        "action": "Compare driver and VBIOS versions against the fleet baseline and inspect release notes.",
    },
    43: {
        "name": "GPU stopped processing",
        "klass": "software",
        "rma_candidate": False,
        "teardown": True,
        "meaning": "A GPU channel stopped processing after an error; by itself it does not prove hardware failure.",
        "action": "Check the immediately preceding kernel error or Xid and capture full application traceback.",
    },
    45: {
        "name": "Preemptive cleanup, due to previous errors",
        "klass": "software",
        "rma_candidate": False,
        "teardown": True,
        "meaning": "Driver channel teardown triggered by a prior error or Ctrl-C / SIGKILL.",
        "action": "Ignore Xid 45 in isolation and inspect the Xid logged immediately before it.",
    },
    48: {
        "name": "Double Bit ECC Error (DBE)",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Uncorrectable ECC memory error; corrupted contexts cannot be trusted.",
        "action": "Drain the GPU, collect nvidia-smi -q -d ECC,ROW_REMAPPER, and resume from a prior checkpoint.",
    },
    61: {
        "name": "Internal micro-controller breakpoint/warning",
        "klass": "driver",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "GPU PMU/falcon management microcontroller hit an internal condition; repeats point to hardware/firmware.",
        "action": "Capture nvidia-bug-report.sh, verify driver/VBIOS pair, and test GPU reset if supported.",
    },
    62: {
        "name": "Internal micro-controller halt",
        "klass": "driver",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Internal microcontroller halted; ambiguous between firmware/driver defect and hardware failure.",
        "action": "Preserve dmesg and bug report, drain clients, attempt reset or power cycle per OEM procedure.",
    },
    63: {
        "name": "ECC page retirement or row remapping recording event",
        "klass": "hardware",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "GPU retired a bad page or remapped a memory row as designed; monitor rate.",
        "action": "Check spare remap capacity via nvidia-smi -q -d ROW_REMAPPER; watch for acceleration toward Xid 64.",
    },
    64: {
        "name": "ECC page retirement or row remapper recording failure",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Row remapper or page retirement mechanism failed or exhausted spare bank capacity.",
        "action": "Drain the node immediately and schedule GPU RMA with nvidia-smi -q -d ROW_REMAPPER output.",
    },
    65: {
        "name": "Video processor exception",
        "klass": "either",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Hardware encode/decode video engine raised an exception.",
        "action": "Confirm codec engine utilization and test with software codec fallback.",
    },
    69: {
        "name": "Graphics Engine class error",
        "klass": "software",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Invalid graphics engine class or method call; software or driver build mismatch.",
        "action": "Compare CUDA toolkit and NVIDIA driver compatibility; do not drain for hardware RMA.",
    },
    74: {
        "name": "NVLink error",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "NVLink error between peer GPUs or NVSwitch fabric.",
        "action": "Inspect nvidia-smi nvlink -e CRC/replay counters on both endpoints and capture nvidia-smi topo -m.",
    },
    79: {
        "name": "GPU has fallen off the bus",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Driver lost PCIe communication due to PCIe link fault, power excursion, thermal trip, or board defect.",
        "action": "Capture dmesg AER/PCIe lines, lspci -vv, and nvidia-bug-report.sh before power-cycling.",
    },
    92: {
        "name": "High single-bit ECC error rate",
        "klass": "hardware",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Elevated correctable ECC errors predicting potential future uncorrectable DBE (Xid 48/94/95).",
        "action": "Schedule graceful node drain and monitor SBE growth with nvidia-smi -q -d ECC.",
    },
    94: {
        "name": "Contained ECC error",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Uncorrectable ECC error contained to the faulting CUDA context.",
        "action": "Terminate the affected job, inspect row-remapper headroom, and check for recurrence.",
    },
    95: {
        "name": "Uncontained ECC error",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Uncorrectable ECC error that escaped context containment; all GPU work is suspect.",
        "action": "Drain node, discard uncheckpointed state since Xid timestamp, and collect ECC evidence for RMA.",
    },
    109: {
        "name": "Context switch timeout error",
        "klass": "either",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Context switch timed out due to runaway kernel, driver deadlock, or hardware stall.",
        "action": "Inspect active kernels for infinite loops and check driver release notes.",
    },
    119: {
        "name": "GSP RPC timeout",
        "klass": "driver",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Driver timed out waiting for GPU System Processor (GSP) RPC response.",
        "action": "Reset GPU or reboot and cross-check NVIDIA driver release notes for GSP fixes.",
    },
    120: {
        "name": "GSP error",
        "klass": "driver",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "GSP firmware reported an internal failure.",
        "action": "Capture nvidia-bug-report.sh and compare NVIDIA driver version before hardware escalation.",
    },
    137: {
        "name": "NVLink or fabric clock / link error",
        "klass": "hardware",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "High-speed NVLink or fabric link error requiring endpoint counter correlation.",
        "action": "Capture dmesg and nvidia-smi nvlink -e counters across both peer endpoints.",
    },
    140: {
        "name": "ECC unrecovered error",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Unrecovered ECC error indicating compromised device memory state.",
        "action": "Drain GPU and collect nvidia-smi -q -d ECC,ROW_REMAPPER before RMA.",
    },
    143: {
        "name": "GPU initialization failure",
        "klass": "hardware",
        "rma_candidate": True,
        "teardown": False,
        "meaning": "Driver failed to initialize the GPU; often persists across warm reboots.",
        "action": "Perform cold power cycle and verify nvidia-smi -L before RMA.",
    },
    145: {
        "name": "RLINK / NVLink 5 transport event",
        "klass": "hardware",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "NVLink 5 / RLINK transport error; inspect both link endpoints.",
        "action": "Capture nvidia-smi nvlink -s and nvidia-smi nvlink -e across peers.",
    },
    149: {
        "name": "NETIR link down event (Blackwell)",
        "klass": "hardware",
        "rma_candidate": False,
        "teardown": False,
        "meaning": "Blackwell NVLink NETIR link-down or BER event; subcode determines peer vs local fault.",
        "action": "Save full NETIR payload line and subcode, plus nvidia-smi nvlink -s/-e on peer GPUs.",
    },
    154: {
        "name": "GPU recovery action assessment",
        "klass": "either",
        "rma_candidate": False,
        "teardown": True,
        "meaning": "Advisory recovery line logged alongside another fault such as Xid 149.",
        "action": "Read the preceding initiating Xid in dmesg before deciding recovery.",
    },
}

XID_LINE_RE = re.compile(
    r"NVRM:\s*Xid\s*\((?:PCI:)?([0-9a-fA-F:\.]+)\)\s*:\s*(\d+)(.*)$"
)
TS_RE = re.compile(
    r"^\s*(?:\[\s*([0-9]+\.[0-9]+)\]|(\d{4}-\d{2}-\d{2}[T ][0-9:.+\-Z]+)|([A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}))"
)
PCIE_AER_RE = re.compile(
    r"(?:pcieport|PCIe Bus Error|AER:|device error status|Completion Timeout)",
    re.IGNORECASE,
)
BDF_RE = re.compile(r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\b")


@dataclass
class XidEvent:
    line_number: int
    timestamp: str | None
    bdf: str
    code: int
    name: str
    klass: str
    rma_candidate: bool
    is_teardown_or_advisory: bool
    raw_line: str


@dataclass
class PcieAerEvent:
    line_number: int
    timestamp: str | None
    bdf: str | None
    raw_line: str


def _extract_timestamp(line: str) -> str | None:
    match = TS_RE.match(line)
    if not match:
        return None
    return match.group(1) or match.group(2) or match.group(3)


def _commands_for(primary: XidEvent | None, aer_events: list[PcieAerEvent], bdfs: list[str]) -> list[str]:
    if not primary and not aer_events:
        return ["dmesg -T | grep -iE 'xid|nvrm|pcie|aer'"]

    cmds: list[str] = ["dmesg -T | grep -iE 'xid|aer|pcie'"]
    bdf = primary.bdf if primary else (aer_events[0].bdf or "<gpu_bdf>")

    if primary and primary.klass == "software":
        cmds.extend([
            "CUDA_LAUNCH_BLOCKING=1 <failing_command>",
            "compute-sanitizer --tool memcheck <failing_command>",
        ])
    elif primary and primary.klass == "driver":
        cmds.extend([
            "nvidia-smi -q | grep -iE 'Driver Version|VBIOS Version|GSP'",
            "sudo nvidia-bug-report.sh",
        ])
    else:
        cmds.append("nvidia-smi -q -d ECC,ROW_REMAPPER,PAGE_RETIREMENT")

    if primary and primary.code in (74, 137, 145, 149):
        cmds.extend(["nvidia-smi topo -m", "nvidia-smi nvlink -s", "nvidia-smi nvlink -e"])

    if (primary and primary.code == 79) or aer_events:
        target_bdf = bdfs[0] if bdfs else bdf
        cmds.append(f"sudo lspci -D -s {target_bdf} -vv")

    if "sudo nvidia-bug-report.sh" not in cmds:
        cmds.append("sudo nvidia-bug-report.sh")
    return cmds


def analyze_dmesg(text: str) -> dict[str, object]:
    """Analyze a dmesg / journalctl log snippet for NVIDIA Xid and PCIe AER events."""
    events: list[XidEvent] = []
    aer_events: list[PcieAerEvent] = []

    for idx, line in enumerate(text.splitlines(), start=1):
        ts = _extract_timestamp(line)
        xid_match = XID_CATALOG and XID_LINE_RE.search(line)
        if xid_match:
            bdf = xid_match.group(1)
            code = int(xid_match.group(2))
            info = XID_CATALOG.get(code)
            events.append(
                XidEvent(
                    line_number=idx,
                    timestamp=ts,
                    bdf=bdf,
                    code=code,
                    name=str(info["name"]) if info else f"Unlisted NVIDIA Xid {code}",
                    klass=str(info["klass"]) if info else "either",
                    rma_candidate=bool(info["rma_candidate"]) if info else False,
                    is_teardown_or_advisory=bool(info["teardown"]) if info else False,
                    raw_line=line.strip(),
                )
            )
            continue

        if PCIE_AER_RE.search(line):
            bdf_match = BDF_RE.search(line)
            aer_events.append(
                PcieAerEvent(
                    line_number=idx,
                    timestamp=ts,
                    bdf=bdf_match.group(1) if bdf_match else None,
                    raw_line=line.strip(),
                )
            )

    initiating = [ev for ev in events if not ev.is_teardown_or_advisory]
    primary: XidEvent | None = initiating[0] if initiating else (events[0] if events else None)
    secondary = [ev.code for ev in events if ev is not primary and ev.is_teardown_or_advisory]
    bdfs = sorted({ev.bdf for ev in events} | {ev.bdf for ev in aer_events if ev.bdf})

    action = (
        str(XID_CATALOG[primary.code]["action"])
        if primary and primary.code in XID_CATALOG
        else "Capture full dmesg -T and upstream driver notes before escalating."
    )

    return {
        "primary_xid": primary.code if primary else None,
        "primary_name": primary.name if primary else None,
        "primary_class": primary.klass if primary else "none",
        "rma_candidate": primary.rma_candidate if primary else False,
        "first_action": action if primary else "No NVRM Xid event found in input.",
        "bdfs_affected": bdfs,
        "secondary_teardown_xids": secondary,
        "pcie_aer_count": len(aer_events),
        "events": [asdict(ev) for ev in events],
        "pcie_aer_events": [asdict(ev) for ev in aer_events],
        "recommended_commands": _commands_for(primary, aer_events, bdfs),
        "references": {
            "xid_decoder": "https://denpex.com/xid",
            "rma_guide": "https://denpex.com/guides/determine-gpu-needs-rma",
            "nvidia_docs": "https://docs.nvidia.com/deploy/xid-errors/",
        },
    }


def format_markdown(report: dict[str, object]) -> str:
    """Format analysis output as concise Markdown with zero banned dashes."""
    if report["primary_xid"] is None:
        return (
            "## NVIDIA Xid Triage Summary\n\n"
            "- Result: No `NVRM: Xid` events detected.\n"
            f"- PCIe AER lines seen: {report['pcie_aer_count']}\n"
            "- Reference: https://denpex.com/xid\n"
        )

    lines = [
        "## NVIDIA Xid Triage Summary",
        "",
        f"- Primary Xid: `{report['primary_xid']}` ({report['primary_name']})",
        f"- Fault class: `{report['primary_class']}`",
        f"- RMA candidate: `{report['rma_candidate']}`",
        f"- Affected PCI BDFs: {', '.join(f'`{b}`' for b in report['bdfs_affected'])}",
        f"- Teardown/advisory Xids suppressed as primary: {report['secondary_teardown_xids'] or 'None'}",
        f"- Concurrent PCIe AER lines: {report['pcie_aer_count']}",
        f"- First action: {report['first_action']}",
        "",
        "### Evidence Commands",
    ]
    for cmd in report["recommended_commands"]:
        lines.append(f"- `{cmd}`")
    lines.extend([
        "",
        "### References",
        "- Denpex Xid Decoder: https://denpex.com/xid",
        "- GPU RMA Decision Guide: https://denpex.com/guides/determine-gpu-needs-rma",
        "- NVIDIA Xid Errors Docs: https://docs.nvidia.com/deploy/xid-errors/",
    ])
    return "\n".join(lines)


def _read_inputs(paths: Iterable[str]) -> str:
    path_list = list(paths)
    if not path_list or path_list == ["-"]:
        return sys.stdin.read()
    chunks: list[str] = []
    for item in path_list:
        chunks.append(Path(item).read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze NVIDIA Xid and PCIe AER events from dmesg/journalctl logs."
    )
    parser.add_argument("paths", nargs="*", help="Log file path(s), or '-' / omitted for stdin.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = parser.parse_args(argv)

    report = analyze_dmesg(_read_inputs(args.paths))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
