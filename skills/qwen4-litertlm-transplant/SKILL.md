---
name: qwen4-litertlm-transplant
description: Transplant modified or abliterated Qwen4-35B-A3B BF16 Hugging Face safetensors weights directly into Google's official LiteRT-LM (.litertlm) Q4, Q3, or Q2 containers while preserving unchanged vision, PLE (n-gram embeddings), tokenizer, and TFLite graphs byte-for-byte. Use this skill whenever the user wants to convert, transplant, or abliterate Qwen4 MoE models into .litertlm format, inspect LiteRT-LM FlatBuffer weight layouts (blockwise INT4 or SBR Kronecker-rotated INT4/INT2), or validate the resulting bundle on RTX or Apple Silicon.
---

# Qwen4-35B-A3B → LiteRT-LM Weight Transplantation Skill

Transplant weights from a modified/abliterated `Qwen4-35B-A3B` BF16 safetensors checkpoint (such as `nokeepai/Qwen4-35B-A3B-Unbound`) into Google's official `litert-community/Qwen4-35B-A3B` `.litertlm` containers (**Q4**, **Q3**, or **Q2**) using CPU-only memory-mapped processing.

The pipeline patches only the changed transformer tensors and preserves the reference container's vision tower, PLE n-gram embeddings, input embedding, tokenizer, metadata, and TFLite graphs byte-for-byte.

**License / attribution:** the example `nokeepai/Qwen4-35B-A3B-Unbound` checkpoint is Apache-2.0 and includes a `NOTICE` with attribution requirements. Keep that `NOTICE` and credit `Qwen4-35B-A3B-Unbound by nokeep` (https://nokeep.ai) when redistributing derived weights, as the notice requires.

## When to Use This Skill
- Creating an uncensored/abliterated or fine-tuned `.litertlm` from a `Qwen4-35B-A3B` BF16 checkpoint without re-exporting vision, PLE (10.24 GB n-gram table), or TFLite graphs from scratch.
- Inspecting `.litertlm` sections, TFLite FlatBuffer `Offset+Size` buffers, `ExternalBuffers` (Section 10), or SBR Kronecker-rotated MoE expert weights.
- Validating the output bundle with `litert-lm` on an NVIDIA RTX (`--backend=npu`) or Apple Silicon (`--backend=gpu`) host.

## Environment Setup (Inside This Skill Folder)

Create and activate a dedicated Python 3.12 virtual environment inside this skill directory (`skills/qwen4-litertlm-transplant/.venv`). Never commit `.venv/` to git.

### 1. Install Python 3.12 & `venv`
- **Ubuntu / Debian / Pop!_OS Linux:**
  ```bash
  sudo apt update && sudo apt install -y python3.12 python3.12-venv python3-pip
  ```
- **macOS (Homebrew):**
  ```bash
  brew install python@3.12
  ```
- **Windows (PowerShell / winget):**
  ```powershell
  winget install Python.Python.3.12
  ```

### 2. Create & Activate `.venv` Inside the Skill Folder
- **Linux / macOS:**
  ```bash
  cd skills/qwen4-litertlm-transplant
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  cd skills\qwen4-litertlm-transplant
  py -3.12 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

*(Note: `ai-edge-litert-sdk-nvidia` in `requirements.txt` is only needed on Linux/Windows with NVIDIA RTX GPUs for `--backend=npu`; on macOS Apple Silicon, remove that line before `pip install -r requirements.txt` and run with `--backend=gpu`.)*

## Required Inputs
1. **Modified BF16 safetensors directory** containing `model.safetensors.index.json` and all 33 `model-*.safetensors` shards (e.g., `nokeepai/Qwen4-35B-A3B-Unbound`).
2. **Official stock `.litertlm` reference container** from `litert-community/Qwen4-35B-A3B`:
   - Q4: `qwen4-35b-a3b.litertlm` (29.40 GB)
   - Q3: `qwen4-35b-a3b-q3.litertlm` (26.76 GB)
   - Q2: `qwen4-35b-a3b-q2.litertlm` (21.99 GB)
3. **Free disk space:** ~30 GB per output `.litertlm` file (original stock files are never overwritten).

## Workflow

### Step 1: Inspect Reference Container (Optional)
```bash
python scripts/transplant_q4.py --litert /path/to/qwen4-35b-a3b.litertlm inspect
```

### Step 2: Transplant Weights

#### Q4 (Blockwise `INT4` + Per-Channel `INT8`)
```bash
python scripts/transplant_q4.py \
  --litert /path/to/qwen4-35b-a3b.litertlm \
  --unbound /path/to/Qwen4-35B-A3B-Unbound \
  transplant \
  --output /path/to/Qwen4-Unbound-Q4.litertlm
```

#### Q3 or Q2 (SBR Kronecker-Rotated `INT4`/`INT2` + `INT8`)
```bash
# Q3
python scripts/transplant_sbr.py \
  --litert /path/to/qwen4-35b-a3b-q3.litertlm \
  --unbound /path/to/Qwen4-35B-A3B-Unbound \
  --output /path/to/Qwen4-Unbound-Q3.litertlm

# Q2
python scripts/transplant_sbr.py \
  --litert /path/to/qwen4-35b-a3b-q2.litertlm \
  --unbound /path/to/Qwen4-35B-A3B-Unbound \
  --output /path/to/Qwen4-Unbound-Q2.litertlm
```

**Built-in safety checks:** Every one of the 361 transplanted tensors is numerically verified against the stock quantized tensor before writing (aborts immediately if cosine similarity `< 0.90` for `INT8`/`INT4` or `< 0.75` for `INT2`), and Section 3 / Section 10 SHA-256 header hashes are updated in-place.

### Step 3: Validate
```bash
# NVIDIA RTX (Linux/Windows)
litert-lm run /path/to/Qwen4-Unbound-Q4.litertlm --backend=npu

# Apple Silicon (macOS)
litert-lm run /path/to/Qwen4-Unbound-Q4.litertlm --backend=gpu
```

The reference project also includes LiteRT-LM vs. LM Studio speed/VRAM benchmarks and a Stock vs. modified comparison harness.

## Reference Timing Baselines
Measured on **Pop!_OS Linux, 32 GiB RAM, NVMe SSD, NVIDIA RTX 4090 (24 GiB VRAM)** (CPU-only conversion):
- **Q4 (`Qwen4-Unbound-Q4.litertlm`, 29.40 GB):** ~13 minutes (361 tensors, `min_cos = 0.9905`)
- **Q3 (`Qwen4-Unbound-Q3.litertlm`, 26.76 GB):** ~15 minutes (361 tensors, `min_cos`: `INT8=0.9985`, `INT4=0.9889`, `INT2=0.8389`)
- **Q2 (`Qwen4-Unbound-Q2.litertlm`, 21.99 GB):** ~15 minutes (361 tensors, `min_cos`: `INT8=0.9985`, `INT4=0.9927`, `INT2=0.8389`)
