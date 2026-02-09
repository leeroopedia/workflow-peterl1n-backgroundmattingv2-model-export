#!/usr/bin/env python3
"""
Export a trained BackgroundMattingV2 model to TorchScript format.

The exported model is a self-contained file that can be loaded in Python or C++
without needing the original model source code.

Usage:
    python scripts/export_torchscript.py \
        --model-backbone resnet50 \
        --model-checkpoint path/to/checkpoint.pth \
        --precision float32 \
        --output output/model_torchscript.pth

    python scripts/export_torchscript.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.export.torchscript import export_torchscript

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
        "--precision",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="Model precision. float16 reduces size ~50%% but requires GPU support. (default: float32)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the TorchScript .pth file.",
    )

    args = parser.parse_args()

    logger.info("Starting TorchScript export")
    logger.info("  Backbone:   %s", args.model_backbone)
    logger.info("  Checkpoint: %s", args.model_checkpoint)
    logger.info("  Precision:  %s", args.precision)
    logger.info("  Output:     %s", args.output)

    output_path = export_torchscript(
        backbone=args.model_backbone,
        checkpoint_path=args.model_checkpoint,
        output_path=args.output,
        precision=args.precision,
    )

    logger.info("Export completed successfully: %s", output_path)


if __name__ == "__main__":
    main()
