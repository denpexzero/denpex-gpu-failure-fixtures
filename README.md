# Denpex Open-Source GPU Failure Triage Kit & 72-Case Fixture Corpus

Standalone, zero-dependency Python 3 CLI diagnostic scripts and **72 anonymized GPU cluster failure fixtures** grounded in public NVIDIA, NCCL, PyTorch, and Slurm documentation.

Interactive browser versions (no upload, no signup) and full cluster reference hubs:
- NVIDIA Xid Decoder & Class Reference: [denpex.com/xid](https://denpex.com/xid)
- NCCL Multi-Rank Log Decoder: [denpex.com/tools/nccl-log-decoder](https://denpex.com/tools/nccl-log-decoder)
- `nvidia-smi -q` / CSV Health Parser: [denpex.com/tools/nvidia-smi-parser](https://denpex.com/tools/nvidia-smi-parser)
- GPU RMA Evidence Guide: [denpex.com/guides/determine-gpu-needs-rma](https://denpex.com/guides/determine-gpu-needs-rma)
- First Failed Rank Collective Guide: [denpex.com/guides/identify-first-failed-rank](https://denpex.com/guides/identify-first-failed-rank)
- Full Browser Log Analyzer & Benchmark: [denpex.com/tools/gpu-log-analyzer](https://denpex.com/tools/gpu-log-analyzer) and [denpex.com/benchmark](https://denpex.com/benchmark)

## 1. CLI Quickstart (Python 3.10+, Standard Library Only)

### A. Triage NVIDIA Xid & PCIe AER `dmesg` logs (`tools/xid_triage.py`)
Separates initiating faults (such as `Xid 13`, `31`, `48`, `64`, `74`, `79`, `94`, `95`, `119`, `149`) from teardown and advisory events (`Xid 45`, `Xid 43`, `Xid 154`) and correlates concurrent PCIe AER kernel lines:

```bash
dmesg -T | python3 -m tools.xid_triage
python3 -m tools.xid_triage /var/log/kern.log --json
```

### B. Find the Initiating NCCL Rank ("Patient Zero") (`tools/nccl_first_rank.py`)
Separates the earliest failing rank (CUDA exception, host cgroup OOM kill, duplicate GPU, missing `NCCL_SOCKET_IFNAME`, IB/RoCE completion error, Blackwell `cuMemImportFromShareableHandle`) from downstream `Watchdog caught collective operation timeout` victim ranks and `ChildFailedError` wrappers:

```bash
python3 -m tools.nccl_first_rank logs/rank_*.log
cat train.log | python3 -m tools.nccl_first_rank --json
```

### C. Audit `nvidia-smi -q` & CSV Telemetry (`tools/nvidia_smi_health_audit.py`)
Detects uncorrectable SRAM/DRAM ECC counts, row-remapping pending or failure flags, PCIe generation/width downgrades, thermal/power slowdown throttling, and `>= 85%` VRAM allocation at `0%` GPU compute (idle KV-cache pre-allocation vs stalled collectives):

```bash
nvidia-smi -q | python3 -m tools.nvidia_smi_health_audit
nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,memory.used,memory.total,ecc.errors.uncorrected.volatile.total --format=csv | python3 -m tools.nvidia_smi_health_audit --json
```

## 2. Verify All 72 Fixtures & Run Unit Tests

```bash
python3 verify_fixtures.py
python3 -m unittest discover -s tests -v
```

## 3. Fixture Corpora (72 Anonymized Cases)

| Corpus File | Count | Scope | Reference |
|---|---|---|---|
| `fixtures/corpus-sample-25.json` | 25 | Upstream PyTorch, DeepSpeed, vLLM, FSDP, Peft crash traces | Upstream GitHub issues |
| `fixtures/xid-dmesg-corpus-20.json` | 20 | Kernel `NVRM: Xid` + PCIe AER sequences | [NVIDIA Xid Errors](https://docs.nvidia.com/deploy/xid-errors/) & [denpex.com/xid](https://denpex.com/xid) |
| `fixtures/nccl-multinode-corpus-15.json` | 15 | Multi-rank NCCL / `torchrun` / Slurm cascade traces | [PyTorch Distributed](https://pytorch.org/docs/stable/distributed.html) & [NCCL Decoder](https://denpex.com/tools/nccl-log-decoder) |
| `fixtures/nvidia-smi-health-corpus-12.json` | 12 | `nvidia-smi -q` & CSV ECC, remapper, PCIe, and VRAM cases | [nvidia-smi Docs](https://docs.nvidia.com/deploy/nvidia-smi/index.html) & [denpex.com/tools/nvidia-smi-parser](https://denpex.com/tools/nvidia-smi-parser) |

### Base Upstream Signature Index (25 Cases)

| Fixture ID | Failure Label | Framework | Summary | Upstream Source |
|---|---|---|---|---|
| `lf_github_issue_2873` | `STATE_DICT_SHAPE_MISMATCH` | FSDP | Error running distributed Qwen3-32B lora | [Source](https://github.com/meta-pytorch/torchtune/issues/2873) |
| `lf_github_issue_2830` | `OOM_FRAGMENTATION` | Axolotl | OOM handling and recovery | [Source](https://github.com/meta-pytorch/torchtune/issues/2830) |
| `lf_github_issue_45663` | `FSDP_ERROR` | DeepSpeed | Gemma-4 training with FSDP2 raises KeyError in Gemma4TextAttention.forward | [Source](https://github.com/huggingface/transformers/issues/45663) |
| `lf_github_issue_44928` | `GRADIENT_EXPLOSION` | DeepSpeed | Catastrophic gradient explosion (NaN) in RLHF with Qwen3.5 | [Source](https://github.com/huggingface/transformers/issues/44928) |
| `lf_github_issue_43541` | `TORCH_COMPILE_DYNAMO` | DeepSpeed | MixtralForCausalLM float32 grouped_mm error during dynamo tracing | [Source](https://github.com/huggingface/transformers/issues/43541) |
| `lf_github_issue_3169` | `TENSOR_DEVICE_MISMATCH` | Unknown | LoRA + BnB INT8 + CPU offload device mismatch | [Source](https://github.com/huggingface/peft/issues/3169) |
| `lf_github_issue_7844` | `SILENT_HANG` | DeepSpeed | DeepSpeed ZeRO-3 deadlock in engine.step() at step 0 | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7844) |
| `lf_github_issue_7811` | `DEEPSPEED_ERROR` | DeepSpeed | ZeRO-3 GatheredParameters assert in free_param() | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7811) |
| `lf_github_issue_7746` | `VERSION_MISMATCH` | DeepSpeed | Dtype mismatch when resuming Muon optimizer | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7746) |
| `lf_github_issue_7584` | `CHECKPOINT_CORRUPTION` | DeepSpeed | Universal checkpoint stage3 multiple subgroup failure | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7584) |
| `lf_github_issue_7549` | `DEEPSPEED_NVME_CHECKPOINT_RACE` | DeepSpeed | save_checkpoint race consolidating NVMe offloaded tensors | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7549) |
| `lf_github_issue_186357` | `TORCH_COMPILE_AOTI` | PyTorch | AOTInductor Windows >2GB constants 32-bit lseek overflow | [Source](https://github.com/pytorch/pytorch/issues/186357) |
| `lf_github_issue_185535` | `TORCH_COMPILE_INDUCTOR` | PyTorch | Inductor cat lowering AssertionError with 1-D empty tensor | [Source](https://github.com/pytorch/pytorch/issues/185535) |
| `lf_github_search_139884` | `PINNED_HOST_MEMORY_ALLOCATION_LIMIT` | PyTorch | Persistent memory leak from failed pinned memory allocation | [Source](https://github.com/pytorch/pytorch/issues/139884) |
| `lf_github_search_14766` | `NAN_LOSS` | PyTorch | NaN loss training LayoutLM_V2 Model | [Source](https://github.com/huggingface/transformers/issues/14766) |
| `gc6_gc6-pytorch-pytorch-143580` | `DDP_ERROR` | pytorch | expect_autograd_hooks_ INTERNAL ASSERT FAILED at c10d/reducer.cpp | [Source](https://github.com/pytorch/pytorch/issues/143580) |
| `gc6_gc6-deepspeedai-deepspeed-3574` | `DEEPSPEED_ZERO3_PARTITIONED_CHECKPOINT_SHAPE_MISMATCH` | deepspeed | Fail to load checkpoints after ZeRO-3 initialize | [Source](https://github.com/deepspeedai/DeepSpeed/issues/3574) |
| `depth_pytorch_190964` | `DEVICE_ASSERT` | pytorch | Illegal memory access for torch.prod with unusual sizes | [Source](https://github.com/pytorch/pytorch/issues/190964) |
| `lf_github_issue_43856` | `OOM_FRAGMENTATION` | DeepSpeed | High memory pressure during Qwen3 MoE training | [Source](https://github.com/huggingface/transformers/issues/43856) |
| `lf_github_issue_3265` | `OOM_FRAGMENTATION` | FSDP | prepare_model_for_kbit_training extra reserved memory | [Source](https://github.com/huggingface/peft/issues/3265) |
| `lf_github_issue_3073` | `GRADIENT_EXPLOSION` | Unknown | LoRA gradients causing training instability (NaN) | [Source](https://github.com/huggingface/peft/issues/3073) |
| `lf_github_issue_7741` | `SILENT_HANG` | DeepSpeed | DecoupledCheckpointEngine hang without timeouts | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7741) |
| `lf_github_issue_7635` | `VERSION_MISMATCH` | DeepSpeed | TypeError DeepSpeedEngine.load_checkpoint() weights_only | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7635) |
| `lf_github_issue_7607` | `VERSION_MISMATCH` | DeepSpeed | ZeRO-2 ipg_buckets KeyError | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7607) |
| `lf_github_issue_7581` | `DEEPSPEED_ERROR` | DeepSpeed | TestFp8ComposabilityAcrossZero.test[fp16] failure | [Source](https://github.com/deepspeedai/DeepSpeed/issues/7581) |

## Scope and Attribution

- Every rule in the CLI triage tools is grounded strictly in public NVIDIA, NCCL, PyTorch, and Slurm documentation.
- Proprietary multi-signal diagnostic weights and cloud reasoning engines remain separate on [denpex.com](https://denpex.com).
