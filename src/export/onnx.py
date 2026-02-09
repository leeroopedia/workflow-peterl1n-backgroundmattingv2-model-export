"""
ONNX export for BackgroundMattingV2 models.

Exports MattingBase or MattingRefine models to ONNX format for cross-platform
deployment (TensorRT, ONNX Runtime, etc.). Supports dynamic axes for variable
batch size and resolution, and includes an optional validation step.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import Tensor

from src.model import MattingBase, MattingRefine

logger = logging.getLogger(__name__)


def export_onnx(
    model_type: str,
    backbone: str,
    checkpoint_path: str,
    output_path: str,
    precision: str = "float32",
    device: str = "cpu",
    backbone_scale: float = 0.25,
    refine_mode: str = "sampling",
    refine_sample_pixels: int = 80_000,
    refine_threshold: float = 0.1,
    refine_kernel_size: int = 3,
    refine_patch_crop_method: str = "roi_align",
    refine_patch_replace_method: str = "scatter_element",
    opset_version: int = 12,
    constant_folding: bool = True,
    verbose: bool = True,
) -> Path:
    """
    Export a matting model to ONNX format.

    Args:
        model_type: Model type ("mattingbase" or "mattingrefine").
        backbone: Backbone architecture ("resnet50", "resnet101", or "mobilenetv2").
        checkpoint_path: Path to the trained .pth checkpoint file.
        output_path: Path for the exported .onnx file.
        precision: Model precision ("float32" or "float16").
        device: Target device for export ("cpu" or "cuda").
        backbone_scale: Image downsample scale for backbone (MattingRefine only).
        refine_mode: Refinement mode (MattingRefine only).
        refine_sample_pixels: Pixels to refine in sampling mode.
        refine_threshold: Error threshold in thresholding mode.
        refine_kernel_size: Refiner convolution kernel size.
        refine_patch_crop_method: Patch crop method for ONNX compatibility.
        refine_patch_replace_method: Patch replace method for ONNX compatibility.
        opset_version: ONNX opset version (11 or 12 recommended).
        constant_folding: Whether to apply constant folding optimization.
        verbose: Whether to print verbose ONNX export output.

    Returns:
        Path to the exported ONNX file.
    """
    output_path = Path(output_path)

    # Instantiate model
    logger.info("Instantiating %s with backbone=%s", model_type, backbone)
    if model_type == "mattingbase":
        model = MattingBase(backbone)
        input_names = ["src", "bgr"]
        output_names = ["pha", "fgr", "err", "hid"]
    elif model_type == "mattingrefine":
        model = MattingRefine(
            backbone=backbone,
            backbone_scale=backbone_scale,
            refine_mode=refine_mode,
            refine_sample_pixels=refine_sample_pixels,
            refine_threshold=refine_threshold,
            refine_kernel_size=refine_kernel_size,
            refine_patch_crop_method=refine_patch_crop_method,
            refine_patch_replace_method=refine_patch_replace_method,
        )
        input_names = ["src", "bgr"]
        output_names = ["pha", "fgr", "pha_sm", "fgr_sm", "err_sm", "ref_sm"]
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Must be 'mattingbase' or 'mattingrefine'.")

    # Load checkpoint
    logger.info("Loading checkpoint from %s", checkpoint_path)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)

    # Set precision and eval mode
    precision_map = {"float32": torch.float32, "float16": torch.float16}
    torch_precision = precision_map[precision]
    model.eval().to(torch_precision).to(device)

    if precision == "float16":
        logger.info("Model converted to float16 precision")

    # Create dummy inputs
    src = torch.randn(2, 3, 1080, 1920).to(torch_precision).to(device)
    bgr = torch.randn(2, 3, 1080, 1920).to(torch_precision).to(device)

    # Dynamic axes for variable batch, height, width
    dynamic_axes: Dict[str, Dict[int, str]] = {
        name: {0: "batch", 2: "height", 3: "width"}
        for name in [*input_names, *output_names]
    }

    # Export
    logger.info("Exporting ONNX model (opset=%d)...", opset_version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model=model,
        args=(src, bgr),
        f=str(output_path),
        verbose=verbose,
        opset_version=opset_version,
        do_constant_folding=constant_folding,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    logger.info("ONNX model saved to %s", output_path)

    return output_path


def validate_onnx(
    onnx_path: str,
    model_type: str,
    backbone: str,
    checkpoint_path: str,
    precision: str = "float32",
    device: str = "cpu",
    backbone_scale: float = 0.25,
    refine_mode: str = "sampling",
    refine_sample_pixels: int = 80_000,
    refine_threshold: float = 0.1,
    refine_kernel_size: int = 3,
    refine_patch_crop_method: str = "roi_align",
    refine_patch_replace_method: str = "scatter_element",
    tolerance: float = 0.005,
) -> bool:
    """
    Validate an exported ONNX model by comparing outputs with the original PyTorch model.

    Uses different input dimensions than the export to verify dynamic axes work correctly.

    Args:
        onnx_path: Path to the exported .onnx file.
        model_type: Model type ("mattingbase" or "mattingrefine").
        backbone: Backbone architecture.
        checkpoint_path: Path to the original checkpoint.
        precision: Model precision.
        device: Device for PyTorch inference.
        backbone_scale: Backbone scale (MattingRefine only).
        refine_mode: Refinement mode (MattingRefine only).
        refine_sample_pixels: Sample pixels (MattingRefine only).
        refine_threshold: Threshold (MattingRefine only).
        refine_kernel_size: Kernel size (MattingRefine only).
        refine_patch_crop_method: Crop method (MattingRefine only).
        refine_patch_replace_method: Replace method (MattingRefine only).
        tolerance: Maximum absolute error tolerance.

    Returns:
        True if validation passes (all outputs within tolerance), False otherwise.
    """
    import numpy as np

    try:
        import onnxruntime
    except ImportError:
        logger.error("onnxruntime is required for validation. Install with: pip install onnxruntime")
        raise

    # Determine output names
    if model_type == "mattingbase":
        output_names = ["pha", "fgr", "err", "hid"]
    else:
        output_names = ["pha", "fgr", "pha_sm", "fgr_sm", "err_sm", "ref_sm"]

    # Recreate PyTorch model
    if model_type == "mattingbase":
        model = MattingBase(backbone)
    else:
        model = MattingRefine(
            backbone=backbone,
            backbone_scale=backbone_scale,
            refine_mode=refine_mode,
            refine_sample_pixels=refine_sample_pixels,
            refine_threshold=refine_threshold,
            refine_kernel_size=refine_kernel_size,
            refine_patch_crop_method=refine_patch_crop_method,
            refine_patch_replace_method=refine_patch_replace_method,
        )

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)

    precision_map = {"float32": torch.float32, "float16": torch.float16}
    torch_precision = precision_map[precision]
    model.eval().to(torch_precision).to(device)

    # Test with different resolution than export to verify dynamic axes
    src = torch.randn(1, 3, 720, 1280).to(torch_precision).to(device)
    bgr = torch.randn(1, 3, 720, 1280).to(torch_precision).to(device)

    # PyTorch inference
    with torch.no_grad():
        out_torch = model(src, bgr)

    # ONNX Runtime inference
    logger.info("Running ONNX Runtime validation...")
    sess = onnxruntime.InferenceSession(str(onnx_path))
    out_onnx = sess.run(None, {
        "src": src.cpu().numpy(),
        "bgr": bgr.cpu().numpy(),
    })

    # Compare outputs
    e_max = 0.0
    for a, b, name in zip(out_torch, out_onnx, output_names):
        b = torch.as_tensor(b)
        e = torch.abs(a.cpu() - b).max().item()
        e_max = max(e_max, e)
        logger.info('"%s" output differs by maximum of %.6f', name, e)

    if e_max < tolerance:
        logger.info("Validation PASSED (max error %.6f < tolerance %.4f)", e_max, tolerance)
        return True
    else:
        logger.warning("Validation FAILED (max error %.6f >= tolerance %.4f)", e_max, tolerance)
        return False
