#!/usr/bin/env python3
"""Offline nvidia-smi (-q verbose and CSV) GPU health and telemetry auditor.

Checks uncorrectable ECC counts, row remapping pending/failures, retired pages,
PCIe link generation/width downgrades, thermal/power slowdown flags, and the
common >=85% VRAM / 0% GPU-Util pattern (idle KV-cache pre-allocation vs
collective stall).

Reference: https://denpex.com/tools/nvidia-smi-parser
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Iterable

CORRECTABLE_WARNING_THRESHOLD = 1000

GPU_HEADER_RE = re.compile(r"^GPU\s+([0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\s*$")
KV_INT_RE = re.compile(r"(\d+)")
PCIE_GEN_RE = re.compile(r"Max\s*:\s*(\d+).*?Current\s*:\s*(\d+)|Current\s*:\s*(\d+)")
MEM_LINE_RE = re.compile(r"(Total|Used)\s*:\s*(\d+(?:\.\d+)?)\s*(MiB|GiB)", re.IGNORECASE)
UTIL_GPU_RE = re.compile(r"Gpu\s*:\s*(\d+)\s*%", re.IGNORECASE)


def _to_mib(val: float, unit: str) -> float:
    return val * 1024.0 if unit.lower() == "gib" else val


def _parse_int_after_colon(line: str) -> int | None:
    if ":" not in line:
        return None
    rhs = line.split(":", 1)[1].strip()
    if rhs.upper() in ("N/A", "NONE", ""):
        return None
    m = KV_INT_RE.search(rhs)
    return int(m.group(1)) if m else None


def _parse_bool_after_colon(line: str) -> bool | None:
    if ":" not in line:
        return None
    rhs = line.split(":", 1)[1].strip().lower()
    if rhs in ("yes", "true", "active"):
        return True
    if rhs in ("no", "false", "not active"):
        return False
    return None


def _looks_like_csv(text: str) -> bool:
    first_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:3]
    if not first_lines:
        return False
    return "," in first_lines[0] and (
        "memory" in first_lines[0].lower()
        or "utilization" in first_lines[0].lower()
        or "ecc" in first_lines[0].lower()
        or "index" in first_lines[0].lower()
    )


def _audit_csv(text: str) -> dict[str, object]:
    reader = csv.DictReader(io.StringIO(text.strip()))
    flags: set[str] = set()
    gpus: list[dict[str, object]] = []
    advisories: list[str] = []

    for row_idx, row in enumerate(reader):
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        gpu_id = norm.get("index") or norm.get("pci.bus_id") or str(row_idx)
        gpu_flags: list[str] = []

        def num(candidates: tuple[str, ...]) -> float | None:
            for key in candidates:
                for col, val in norm.items():
                    if key in col and val and val.upper() not in ("N/A", "[N/A]", "NONE"):
                        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", val)
                        if m:
                            return float(m.group(1))
            return None

        uncorr = num(("ecc.errors.uncorrected", "uncorrected.aggregate.total", "uncorrected.volatile.total"))
        if uncorr is not None and uncorr > 0:
            gpu_flags.append("uncorrectable_ecc")

        corr = num(("ecc.errors.corrected", "corrected.aggregate.total", "corrected.volatile.total"))
        if corr is not None and corr >= CORRECTABLE_WARNING_THRESHOLD:
            gpu_flags.append("correctable_ecc_elevated")

        mem_used = num(("memory.used",))
        mem_total = num(("memory.total",))
        util_gpu = num(("utilization.gpu",))
        if (
            mem_used is not None
            and mem_total
            and mem_total > 0
            and util_gpu is not None
            and (mem_used / mem_total) >= 0.85
            and util_gpu == 0
        ):
            gpu_flags.append("high_vram_zero_util")
            advisories.append(
                f"GPU {gpu_id} shows high allocated VRAM ({mem_used:.0f}/{mem_total:.0f}) at 0% compute: "
                "normal for idle vLLM/TGI KV-cache pre-allocation, or a stalled collective/dataloader in training."
            )

        flags.update(gpu_flags)
        gpus.append({"gpu_id": gpu_id, "flags": gpu_flags})

    return _finalize_report(gpus, sorted(flags), advisories)


def _audit_verbose(text: str) -> dict[str, object]:
    flags: set[str] = set()
    advisories: list[str] = []
    gpus: list[dict[str, object]] = []

    if re.search(
        r"Unable to determine the device handle|GPU is lost|ERR!|Unknown Error",
        text,
        re.IGNORECASE,
    ):
        flags.add("gpu_lost_on_bus")
        advisories.append("Driver lost communication with at least one GPU; check dmesg for Xid 79 and PCIe AER.")

    sections: list[tuple[str, list[str]]] = []
    current_id = "0"
    current_lines: list[str] = []
    for line in text.splitlines():
        m = GPU_HEADER_RE.match(line.strip())
        if m:
            if current_lines:
                sections.append((current_id, current_lines))
            current_id = m.group(1)
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_id, current_lines))

    for gpu_id, lines in sections:
        gpu_flags: set[str] = set()
        major_section: str | None = None
        ecc_scope: str | None = None
        mem_total_mib: float | None = None
        mem_used_mib: float | None = None
        util_gpu: int | None = None
        pcie_subsection: str | None = None
        pcie_max_gen: int | None = None
        pcie_cur_gen: int | None = None
        pcie_max_width: int | None = None
        pcie_cur_width: int | None = None

        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            low = stripped.lower()

            if ":" not in stripped:
                if low.startswith("fb memory usage"):
                    major_section = "fb_memory"
                    ecc_scope = None
                    pcie_subsection = None
                elif low.startswith("utilization"):
                    major_section = "utilization"
                    ecc_scope = None
                    pcie_subsection = None
                elif low.startswith("ecc errors"):
                    major_section = "ecc"
                    ecc_scope = None
                    pcie_subsection = None
                elif low in ("volatile", "aggregate") and major_section == "ecc":
                    ecc_scope = low
                elif low.startswith("retired pages"):
                    major_section = "retired"
                    ecc_scope = None
                    pcie_subsection = None
                elif low.startswith("row remapper"):
                    major_section = "row_remapper"
                    ecc_scope = None
                    pcie_subsection = None
                elif low.startswith("clocks event reasons") or low.startswith("clocks throttle reasons"):
                    major_section = "clocks"
                    ecc_scope = None
                    pcie_subsection = None
                elif low.startswith("pcie generation") or low.startswith("link generation"):
                    major_section = "pci"
                    pcie_subsection = "gen"
                elif low.startswith("link width"):
                    major_section = "pci"
                    pcie_subsection = "width"
                elif low == "pci":
                    major_section = "pci"
                    ecc_scope = None
                    pcie_subsection = None
                elif stripped.endswith("Usage") or stripped.endswith("Clocks") or stripped.endswith("Power Readings"):
                    major_section = None
                    ecc_scope = None
                    pcie_subsection = None
                continue

            if major_section == "ecc":
                is_uncorr_line = (
                    "uncorrectable" in low
                    or "uncorrected" in low
                    or "double bit" in low
                )
                if is_uncorr_line:
                    val = _parse_int_after_colon(stripped)
                    if val and val > 0:
                        gpu_flags.add("uncorrectable_ecc")
                elif "correctable" in low or "corrected" in low or "single bit" in low:
                    val = _parse_int_after_colon(stripped)
                    if val is not None and val >= CORRECTABLE_WARNING_THRESHOLD:
                        gpu_flags.add("correctable_ecc_elevated")

            if major_section == "retired":
                if "double bit" in low:
                    val = _parse_int_after_colon(stripped)
                    if val and val > 0:
                        gpu_flags.add("double_bit_retired_pages")
                elif low.startswith("pending"):
                    if _parse_bool_after_colon(stripped) is True:
                        gpu_flags.add("retired_pages_pending")

            if major_section == "row_remapper":
                if "remapping failure occurred" in low:
                    if _parse_bool_after_colon(stripped) is True:
                        gpu_flags.add("row_remapping_failed")
                elif low.startswith("pending"):
                    if _parse_bool_after_colon(stripped) is True:
                        gpu_flags.add("row_remapping_pending")

            if pcie_subsection in ("gen", "width"):
                val = _parse_int_after_colon(stripped)
                if val is not None:
                    if pcie_subsection == "gen":
                        if low.startswith("max"):
                            pcie_max_gen = val
                        elif low.startswith("current"):
                            pcie_cur_gen = val
                    elif pcie_subsection == "width":
                        if low.startswith("max"):
                            pcie_max_width = val
                        elif low.startswith("current"):
                            pcie_cur_width = val

            if ("hw slowdown" in low or "thermal slowdown" in low or "sw power cap" in low):
                if _parse_bool_after_colon(stripped) is True:
                    gpu_flags.add("thermal_or_power_throttle")

            if major_section == "fb_memory":
                mem_m = MEM_LINE_RE.match(stripped)
                if mem_m:
                    kind = mem_m.group(1).lower()
                    mib = _to_mib(float(mem_m.group(2)), mem_m.group(3))
                    if kind == "total":
                        mem_total_mib = mib
                    elif kind == "used":
                        mem_used_mib = mib

            util_m = UTIL_GPU_RE.match(stripped)
            if util_m:
                util_gpu = int(util_m.group(1))

        if pcie_max_gen and pcie_cur_gen and pcie_cur_gen < pcie_max_gen:
            gpu_flags.add("pcie_link_downgrade")
        if pcie_max_width and pcie_cur_width and pcie_cur_width < pcie_max_width:
            gpu_flags.add("pcie_link_downgrade")

        if (
            mem_used_mib is not None
            and mem_total_mib
            and mem_total_mib > 0
            and util_gpu is not None
            and (mem_used_mib / mem_total_mib) >= 0.85
            and util_gpu == 0
        ):
            gpu_flags.add("high_vram_zero_util")
            advisories.append(
                f"GPU {gpu_id} shows high allocated VRAM ({mem_used_mib:.0f}/{mem_total_mib:.0f} MiB) at 0% compute: "
                "normal for idle vLLM/TGI KV-cache pre-allocation, or a stalled collective/dataloader in training."
            )

        flags.update(gpu_flags)
        gpus.append({"gpu_id": gpu_id, "flags": sorted(gpu_flags)})

    return _finalize_report(gpus, sorted(flags), advisories)


CRITICAL_FLAGS = {
    "uncorrectable_ecc",
    "row_remapping_failed",
    "double_bit_retired_pages",
    "gpu_lost_on_bus",
}


def _finalize_report(
    gpus: list[dict[str, object]],
    flags: list[str],
    advisories: list[str],
) -> dict[str, object]:
    if any(f in CRITICAL_FLAGS for f in flags):
        status = "critical_rma"
    elif flags:
        status = "warning"
    else:
        status = "healthy"

    commands = [
        "nvidia-smi -q -d ECC,ROW_REMAPPER,PAGE_RETIREMENT",
        "nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv",
    ]
    if "gpu_lost_on_bus" in flags:
        commands.append("dmesg -T | grep -iE 'xid|pcie|aer'")

    return {
        "status": status,
        "flags": flags,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "advisories": advisories,
        "recommended_commands": commands,
        "references": {
            "nvidia_smi_parser": "https://denpex.com/tools/nvidia-smi-parser",
            "rma_guide": "https://denpex.com/guides/determine-gpu-needs-rma",
        },
    }


def audit_nvidia_smi(text: str) -> dict[str, object]:
    """Audit nvidia-smi -q or CSV output and return status, flags, and advisories."""
    if _looks_like_csv(text):
        return _audit_csv(text)
    return _audit_verbose(text)


def format_markdown(report: dict[str, object]) -> str:
    """Format audit result as Markdown with zero banned dashes."""
    lines = [
        "## nvidia-smi Health Audit",
        "",
        f"- Overall status: `{report['status']}`",
        f"- Flags triggered: {', '.join(f'`{f}`' for f in report['flags']) if report['flags'] else 'None'}",
        f"- GPUs inspected: `{report['gpu_count']}`",
    ]
    if report["advisories"]:
        lines.append("")
        lines.append("### Interpretation Notes")
        for note in report["advisories"]:
            lines.append(f"- {note}")
    lines.extend([
        "",
        "### Verification Commands",
    ])
    for cmd in report["recommended_commands"]:
        lines.append(f"- `{cmd}`")
    lines.extend([
        "",
        "### References",
        "- Denpex nvidia-smi Parser: https://denpex.com/tools/nvidia-smi-parser",
        "- GPU RMA Decision Guide: https://denpex.com/guides/determine-gpu-needs-rma",
    ])
    return "\n".join(lines)


def _read_inputs(paths: Iterable[str]) -> str:
    path_list = list(paths)
    if not path_list or path_list == ["-"]:
        return sys.stdin.read()
    return "\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in path_list)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit nvidia-smi -q or CSV telemetry for ECC, row-remapper, PCIe, and throttle faults."
    )
    parser.add_argument("paths", nargs="*", help="nvidia-smi text/CSV file path(s), or '-' for stdin.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    report = audit_nvidia_smi(_read_inputs(args.paths))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
