
<div align="center">

# MemGS 🧠

### Memory-Regulated Gaussian Splatting for Online Open-Vocabulary 3D Scene Understanding

[**Code**](https://github.com/ddghgf/MemGS)

</div>

---

## Overview

**MemGS** is a memory-regulated Gaussian splatting framework for online open-vocabulary 3D scene understanding, built upon **EmbodiedSplat-fast**.

It introduces two complementary components:

- **Reliability-Aware Semantic Consolidation (RASC):** Reliability-aware semantic updates with conflict-aware multi-hypothesis fusion.
- **Structure-Aware Gaussian Admission (SAGA):** Selective Gaussian creation based on semantic reliability, local spatial support, and depth consistency.

Both components operate online without additional learnable parameters or scene-specific semantic optimization.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ddghgf/MemGS.git
cd MemGS
```

### 2. Create the Environment

```bash
conda create -n memgs python=3.10 -y
conda activate memgs
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Ensure that PyTorch and CUDA dependencies are compatible with your system.

## Data Preparation

MemGS follows the data preparation pipeline of [EmbodiedSplat](https://github.com/0nandon/EmbodiedSplat).

The preprocessed datasets and pretrained weights are available on [Hugging Face](https://huggingface.co/datasets/onandon/EmbodiedSplat).

Download the official script and prepare the data:

```bash
wget https://raw.githubusercontent.com/0nandon/EmbodiedSplat/main/download_data.py
pip install huggingface_hub
python download_data.py
```

The downloaded files are organized under:

```text
MemGS/
├── dataset/
└── pretrained/
```

The default ScanNet configuration is `config/dataset/scannet_cost.yaml`. Update the dataset paths if necessary.

## Pretrained Weights

MemGS reuses the pretrained components of **EmbodiedSplat-fast**.

Download the weights from [EmbodiedSplat Hugging Face](https://huggingface.co/datasets/onandon/EmbodiedSplat).

Ensure that the checkpoint paths in the configuration files match the downloaded weights.

## Evaluation

### Inspect Configuration

```bash
python -m src.main --cfg job
```

### Run Evaluation

```bash
python -m src.main \
  mode=test \
  dataset=scannet_cost \
  model/encoder=memgs \
  checkpointing.load=/path/to/model.ckpt \
  wandb.mode=disabled
```

Replace `/path/to/model.ckpt` with a compatible checkpoint path. The command has not been verified end-to-end.

## Configuration

| File | Description |
| --- | --- |
| `config/main.yaml` | Main configuration |
| `config/dataset/scannet_cost.yaml` | ScanNet dataset settings |
| `config/model/encoder/memgs.yaml` | MemGS encoder and parameters |
| `src/main.py` | Evaluation entry point |

## Results

Across five evaluation settings on ScanNetv2, ScanNet200, and ScanNet++, MemGS improves average mIoU by **3.78 percentage points** over EmbodiedSplat-fast with approximately **3.2% per-frame runtime overhead**.

## Acknowledgements

This project builds upon [EmbodiedSplat](https://github.com/0nandon/EmbodiedSplat). We thank the authors for releasing their code.
