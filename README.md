# BackgroundMattingV2 Model Export

> Export trained BackgroundMattingV2 matting models to TorchScript or ONNX format for production deployment.

## Overview

### What is this?

This workflow converts trained PyTorch background matting models into portable deployment formats. Given a trained checkpoint from BackgroundMattingV2, it produces either a TorchScript file (for PyTorch/LibTorch environments) or an ONNX file (for cross-platform inference engines), so the model can run without the original Python source code.

### Why use this?

Deploying PyTorch models in production typically requires the original model source code to be present at load time. This creates coupling between training code and serving infrastructure. By exporting to TorchScript or ONNX, you get a self-contained artifact that can be loaded anywhere -- Python servers, C++ applications, mobile devices, or cloud inference platforms like TensorRT and ONNX Runtime -- without shipping the training codebase.

### When to use this?

Use this workflow after training a BackgroundMattingV2 model, when you need to:
- Deploy the matting model to a production environment
- Run inference in a C++ application or mobile app
- Use an inference engine like TensorRT, ONNX Runtime, or OpenVINO
- Ship a model without bundling the training source code
- Reduce model size with float16 precision

**Example use cases:**
- Exporting a ResNet50-based matting model to ONNX for a video conferencing app
- Creating a TorchScript model for a C++ real-time background replacement pipeline
- Deploying a MobileNetV2 matting model to edge devices via ONNX Runtime

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch >= 1.7.0
- A trained BackgroundMattingV2 checkpoint (`.pth` file)
- For ONNX validation: `onnxruntime` >= 1.6.0

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-peterl1n-backgroundmattingv2-model-export.git
cd workflow-peterl1n-backgroundmattingv2-model-export
pip install -r requirements.txt
```

### Basic Usage

**Export to TorchScript:**

```bash
python scripts/export_torchscript.py \
    --model-backbone resnet50 \
    --model-checkpoint path/to/checkpoint.pth \
    --precision float32 \
    --output output/model_torchscript.pth
```

**Export to ONNX:**

```bash
python scripts/export_onnx.py \
    --model-type mattingrefine \
    --model-backbone resnet50 \
    --model-checkpoint path/to/checkpoint.pth \
    --precision float32 \
    --output output/model.onnx \
    --validate
```

---

## Project Structure

```
workflow-peterl1n-backgroundmattingv2-model-export/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default_export.yaml      # Default export parameters
├── src/
│   ├── __init__.py
│   ├── model/                   # Model architecture
│   │   ├── __init__.py
│   │   ├── model.py             # MattingBase and MattingRefine
│   │   ├── decoder.py           # Multi-scale decoder
│   │   ├── refiner.py           # Selective patch refinement
│   │   ├── resnet.py            # ResNet encoder backbone
│   │   ├── mobilenet.py         # MobileNetV2 encoder backbone
│   │   └── utils.py             # Weight loading utilities
│   └── export/                  # Export logic
│       ├── __init__.py
│       ├── torchscript.py       # TorchScript export + wrapper
│       └── onnx.py              # ONNX export + validation
└── scripts/
    ├── export_torchscript.py    # TorchScript export entry point
    └── export_onnx.py           # ONNX export entry point
```

**Why this structure?** This is a model deployment workflow, so the code is organized to separate the model architecture (`src/model/`) from the export logic (`src/export/`). Entry point scripts in `scripts/` provide CLI access. The model code faithfully reproduces the original BackgroundMattingV2 architecture so checkpoints load correctly, while the export module adds the wrapper and conversion logic needed for deployment.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model-backbone` | Backbone architecture | (required) |
| `--model-checkpoint` | Path to trained `.pth` checkpoint | (required) |
| `--precision` | `float32` or `float16` | `float32` |
| `--model-type` | `mattingbase` or `mattingrefine` (ONNX only) | (required) |
| `--model-backbone-scale` | Image downsample scale for backbone | `0.25` |
| `--model-refine-mode` | `full`, `sampling`, or `thresholding` | `sampling` |
| `--model-refine-sample-pixels` | Pixels to refine in sampling mode | `80000` |
| `--onnx-opset-version` | ONNX opset version | `12` |
| `--validate` | Compare ONNX vs PyTorch outputs | (flag) |

A YAML configuration file is also provided at `config/default_export.yaml` as a reference for all available parameters.

---

## Detailed Usage

### TorchScript Export

TorchScript export uses `torch.jit.script` to compile the model into TorchScript IR. A wrapper class (`TorchScriptWrapper`) hoists configurable attributes to the top level, allowing you to adjust inference parameters after loading:

```python
import torch

model = torch.jit.load('output/model_torchscript.pth')

# Adjust parameters at runtime
model.backbone_scale = 0.25
model.refine_mode = 'sampling'
model.refine_sample_pixels = 80_000
model.refine_threshold = 0.1

# Run inference
src = torch.randn(1, 3, 1080, 1920)
bgr = torch.randn(1, 3, 1080, 1920)
pha, fgr = model(src, bgr)[:2]
```

**Supported backbones:** `resnet50`, `resnet101`, `mobilenetv2`

### ONNX Export

ONNX export uses `torch.onnx.export` with dynamic axes for variable batch size and resolution. Due to the novel patch-based refinement architecture, several compatibility options are available:

```bash
# Recommended for most ONNX backends
python scripts/export_onnx.py \
    --model-type mattingrefine \
    --model-backbone resnet50 \
    --model-checkpoint path/to/checkpoint.pth \
    --model-refine-patch-crop-method roi_align \
    --model-refine-patch-replace-method scatter_element \
    --onnx-opset-version 12 \
    --output output/model.onnx \
    --validate
```

**ONNX Compatibility Options:**

| Option | Values | Recommendation |
|--------|--------|----------------|
| `--model-refine-patch-crop-method` | `unfold`, `roi_align`, `gather` | `roi_align` for ONNX |
| `--model-refine-patch-replace-method` | `scatter_nd`, `scatter_element` | `scatter_element` for wider support |
| `--model-refine-mode` | `full`, `sampling`, `thresholding` | Try `thresholding` if `sampling` fails |

### ONNX Validation

The `--validate` flag runs a comparison between PyTorch and ONNX Runtime outputs using test inputs at a different resolution (720x1280) than the export resolution (1080x1920) to verify dynamic axes. Validation passes if the maximum absolute error across all outputs is below 0.005.

### Half-Precision Export

Both formats support float16 precision, which reduces model size by approximately 50%:

```bash
python scripts/export_torchscript.py \
    --model-backbone resnet50 \
    --model-checkpoint path/to/checkpoint.pth \
    --precision float16 \
    --output output/model_fp16.pth
```

Note: float16 inference requires hardware with half-precision support (most modern GPUs).

---

## Development

### Running Syntax Checks

```bash
python -m py_compile scripts/export_torchscript.py
python -m py_compile scripts/export_onnx.py
```

---

## References

- [BackgroundMattingV2 - Original Repository](https://github.com/PeterL1n/BackgroundMattingV2)
- [Real-Time High-Resolution Background Matting (Paper)](https://arxiv.org/abs/2012.07810)
- [PyTorch TorchScript Documentation](https://pytorch.org/docs/stable/jit.html)
- [ONNX Runtime](https://onnxruntime.ai/)

---

## License

This project follows the same license as [BackgroundMattingV2](https://github.com/PeterL1n/BackgroundMattingV2).
