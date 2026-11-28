#!/usr/bin/env python3
"""Unit and CLI tests for the Denpex GPU triage CLI toolkit and fixture corpora."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from tools.nccl_first_rank import analyze_nccl_logs, format_markdown as nccl_md
from tools.nvidia_smi_health_audit import audit_nvidia_smi, format_markdown as smi_md
from tools.xid_triage import analyze_dmesg, format_markdown as xid_md

ROOT = Path(__file__).resolve().parent.parent
BANNED_DASHES = ("\u2013", "\u2014", "\u2015")


class TestXidTriage(unittest.TestCase):
    def test_separates_teardown_xid45_from_xid79(self) -> None:
        log = (
            "[100.1] pcieport 0000:80:01.0: AER: Uncorrected (Fatal) error received: 0000:84:00.0\n"
            "[100.2] NVRM: Xid (PCI:0000:84:00): 79, GPU has fallen off the bus.\n"
            "[100.3] NVRM: Xid (PCI:0000:84:00): 45, Ch 00000010\n"
        )
        res = analyze_dmesg(log)
        self.assertEqual(res["primary_xid"], 79)
        self.assertEqual(res["primary_class"], "hardware")
        self.assertTrue(res["rma_candidate"])
        self.assertEqual(res["secondary_teardown_xids"], [45])
        self.assertGreaterEqual(res["pcie_aer_count"], 1)

    def test_clean_dmesg_handles_empty(self) -> None:
        res = analyze_dmesg("[1.0] usb 1-1: new high-speed USB device\n")
        self.assertIsNone(res["primary_xid"])
        self.assertEqual(res["primary_class"], "none")
        self.assertFalse(res["rma_candidate"])

    def test_cli_json_invocation(self) -> None:
        sample = "[12.3] NVRM: Xid (PCI:0000:17:00): 48, DBE error"
        proc = subprocess.run(
            [sys.executable, "-m", "tools.xid_triage", "--json"],
            input=sample,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["primary_xid"], 48)
        self.assertTrue(payload["rma_candidate"])


class TestNcclFirstRank(unittest.TestCase):
    def test_identifies_patient_zero_over_timeouts(self) -> None:
        log = (
            "[rank 0] [n0:10] Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)\n"
            "[rank 3] [n1:20] RuntimeError: CUDA error: an illegal memory access was encountered\n"
            "[rank 1] [n0:11] Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)\n"
        )
        res = analyze_nccl_logs(log)
        self.assertEqual(res["primary_kind"], "cuda")
        self.assertTrue(res["primary_confirmed"])
        self.assertEqual(res["initiating_rank"], 3)
        self.assertEqual(res["timeout_ranks"], [0, 1])

    def test_cli_json_invocation(self) -> None:
        log = "[rank 2] [n0:10] NCCL WARN NET/IB : ibv_poll_cq failed"
        proc = subprocess.run(
            [sys.executable, "-m", "tools.nccl_first_rank", "--json"],
            input=log,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["primary_kind"], "ib-completion")
        self.assertEqual(payload["initiating_rank"], 2)


class TestNvidiaSmiAudit(unittest.TestCase):
    def test_pcie_generation_downgrade_does_not_bleed_into_width(self) -> None:
        text = (
            "GPU 00000000:17:00.0\n"
            "    PCI\n"
            "        PCIe Generation\n"
            "            Max : 5\n"
            "            Current : 5\n"
            "        Link Width\n"
            "            Max : 16x\n"
            "            Current : 16x\n"
        )
        res = audit_nvidia_smi(text)
        self.assertEqual(res["status"], "healthy")
        self.assertEqual(res["flags"], [])

    def test_csv_and_cli_invocation(self) -> None:
        csv_data = (
            "index, pci.bus_id, utilization.gpu [%], memory.used [MiB], memory.total [MiB], ecc.errors.uncorrected.volatile.total\n"
            "0, 00000000:17:00.0, 0 %, 78000 MiB, 81559 MiB, 2\n"
        )
        proc = subprocess.run(
            [sys.executable, "-m", "tools.nvidia_smi_health_audit", "--json"],
            input=csv_data,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "critical_rma")
        self.assertIn("uncorrectable_ecc", payload["flags"])
        self.assertIn("high_vram_zero_util", payload["flags"])


class TestRepoQuality(unittest.TestCase):
    def test_no_banned_dashes_in_markdown_outputs(self) -> None:
        md1 = xid_md(analyze_dmesg("[1.0] NVRM: Xid (PCI:0000:17:00): 79, GPU fallen off bus"))
        md2 = nccl_md(analyze_nccl_logs("[rank 0] Watchdog caught collective operation timeout"))
        md3 = smi_md(audit_nvidia_smi("GPU 00000000:17:00.0\n"))
        for doc in (md1, md2, md3):
            for ch in BANNED_DASHES:
                self.assertNotIn(ch, doc)

    def test_verify_fixtures_script_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, "verify_fixtures.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("Verified 72", proc.stdout)


if __name__ == "__main__":
    unittest.main()
