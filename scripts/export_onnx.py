#!/usr/bin/env python3
"""
Export a trained BackgroundMattingV2 model to ONNX format.

The exported model supports dynamic batch size and resolution, enabling
cross-platform deployment with TensorRT, ONNX Runtime, or other backends.

Usage:
    python scripts/export_onnx.py \
        --model-type mattingrefine \
        --model-backbone resnet50 \
        --model-checkpoint path/to/checkpoint.pth \
        --precision float32 \
        --output output/model.onnx \
        --validate

    python scripts/export_onnx.py --help

Compatibility notes:
    The novel patch-based refinement architecture may have compatibility
    issues with different inference backends. Use these options to adjust:

    --model-refine-patch-crop-method:
        unfold     - Best for PyTorch/TorchScript (unlikely to work for ONNX)
        roi_align  - Recommended for ONNX
        gather     - Alternative for ONNX

    --model-refine-patch-replace-method:
        scatter_nd      - Faster when supported
        scatter_element - Wider backend compatibility

    Also try thresholding mode if sampling mode is unsupported:
        --model-refine-mode thresholding --model-refine-threshold 0.1
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export.onnx import export_onnx, validate_onnx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model arguments
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["mattingbase", "mattingrefine"],
        help="Model architecture type.",
    )
    parser.add_argument(
        "--model-backbone",
        type=str,
        required=True,
        choices=["resnet50", "resnet101", "mobilenetv2"],
        help="Backbone architecture used in the checkpoint.",
    )
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        required=True,
        help="Path to the trained .pth checkpoint file.",
    )
    parser.add_argument(
        "--model-backbone-scale",
        type=float,
        default=0.25,
        help="Image downsample scale for backbone. (default: 0.25)",
    )
    parser.add_argument(
        "--model-refine-mode",
        type=str,
        default="sampling",
        choices=["full", "sampling", "thresholding"],
        help="Refinement area selection mode. (default: sampling)",
    )
    parser.add_argument(
        "--model-refine-sample-pixels",
        type=int,
        default=80_000,
        help="Number of pixels to refine in sampling mode. (default: 80000)",
    )
    parser.add_argument(
        "--model-refine-threshold",
        type=float,
        default=0.1,
        help="Error threshold for thresholding mode. (default: 0.1)",
    )
    parser.add_argument(
        "--model-refine-kernel-size",
        type=int,
        default=3,
        choices=[1, 3],
        help="Refiner convolution kernel size. (default: 3)",
    )
    parser.add_argument(
        "--model-refine-patch-crop-method",
        type=str,
        default="roi_align",
        choices=["unfold", "roi_align", "gather"],
        help="Patch crop method for ONNX compatibility. (default: roi_align)",
    )
    parser.add_argument(
        "--model-refine-patch-replace-method",
        type=str,
        default="scatter_element",
        choices=["scatter_nd", "scatter_element"],
        help="Patch replace method for ONNX compatibility. (default: scatter_element)",
    )

    # ONNX arguments
    parser.add_argument(
        "--onnx-opset-version",
        type=int,
        default=12,
        help="ONNX opset version. 11-12 recommended. (default: 12)",
    )
    parser.add_argument(
        "--onnx-constant-folding",
        action="store_true",
        default=True,
        help="Apply constant folding optimization. (default: True)",
    )
    parser.add_argument(
        "--onnx-verbose",
        action="store_true",
        default=False,
        help="Print verbose ONNX export information.",
    )

    # General arguments
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for export computation. (default: cpu)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="Model precision. (default: float32)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the .onnx file.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate ONNX output against PyTorch model.",
    )

    args = parser.parse_args()

    logger.info("Starting ONNX export")
    logger.info("  Model type: %s", args.model_type)
    logger.info("  Backbone:   %s", args.model_backbone)
    logger.info("  Checkpoint: %s", args.model_checkpoint)
    logger.info("  Precision:  %s", args.precision)
    logger.info("  Output:     %s", args.output)

    # Build shared kwargs for MattingRefine parameters
    refine_kwargs = dict(
        backbone_scale=args.model_backbone_scale,
        refine_mode=args.model_refine_mode,
        refine_sample_pixels=args.model_refine_sample_pixels,
        refine_threshold=args.model_refine_threshold,
        refine_kernel_size=args.model_refine_kernel_size,
        refine_patch_crop_method=args.model_refine_patch_crop_method,
        refine_patch_replace_method=args.model_refine_patch_replace_method,
    )

    output_path = export_onnx(
        model_type=args.model_type,
        backbone=args.model_backbone,
        checkpoint_path=args.model_checkpoint,
        output_path=args.output,
        precision=args.precision,
        device=args.device,
        opset_version=args.onnx_opset_version,
        constant_folding=args.onnx_constant_folding,
        verbose=args.onnx_verbose,
        **refine_kwargs,
    )

    logger.info("ONNX export completed: %s", output_path)

    if args.validate:
        logger.info("Running validation...")
        passed = validate_onnx(
            onnx_path=args.output,
            model_type=args.model_type,
            backbone=args.model_backbone,
            checkpoint_path=args.model_checkpoint,
            precision=args.precision,
            device=args.device,
            **refine_kwargs,
        )
        if not passed:
            logger.error("Validation failed!")
            sys.exit(1)


if __name__ == "__main__":
    main()
