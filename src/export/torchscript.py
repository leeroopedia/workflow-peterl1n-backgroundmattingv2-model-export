"""
TorchScript export for BackgroundMattingV2 models.

Exports MattingRefine models as self-contained TorchScript files that can
be loaded in Python or C++ without the original model source code.

A wrapper class hoists configurable attributes to the top level so they
can be easily adjusted after loading the exported model.
"""

import logging
from pathlib import Path
from typing import Tuple

import torch
from torch import nn, Tensor

from src.model import MattingRefine

logger = logging.getLogger(__name__)


class TorchScriptWrapper(nn.Module):
    """
    Wrapper around MattingRefine that hoists configurable attributes to the top level.

    This allows users to adjust inference parameters after loading the TorchScript model,
    without needing to access nested module attributes.

    Example:
        model = torch.jit.load('model_torchscript.pth')
        model.backbone_scale = 0.25
        model.refine_mode = 'sampling'
        model.refine_sample_pixels = 80_000
        pha, fgr = model(src, bgr)[:2]
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.model = MattingRefine(*args, **kwargs)

        # Hoist the attributes to the top level.
        self.backbone_scale = self.model.backbone_scale
        self.refine_mode = self.model.refiner.mode
        self.refine_sample_pixels = self.model.refiner.sample_pixels
        self.refine_threshold = self.model.refiner.threshold
        self.refine_prevent_oversampling = self.model.refiner.prevent_oversampling

    def forward(self, src: Tensor, bgr: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Reset the attributes from hoisted values.
        self.model.backbone_scale = self.backbone_scale
        self.model.refiner.mode = self.refine_mode
        self.model.refiner.sample_pixels = self.refine_sample_pixels
        self.model.refiner.threshold = self.refine_threshold
        self.model.refiner.prevent_oversampling = self.refine_prevent_oversampling

        return self.model(src, bgr)

    def load_state_dict(self, *args, **kwargs):
        return self.model.load_state_dict(*args, **kwargs)


def export_torchscript(
    backbone: str,
    checkpoint_path: str,
    output_path: str,
    precision: str = "float32",
) -> Path:
    """
    Export a MattingRefine model to TorchScript format.

    Args:
        backbone: Backbone architecture ("resnet50", "resnet101", or "mobilenetv2").
        checkpoint_path: Path to the trained .pth checkpoint file.
        output_path: Path for the exported TorchScript file.
        precision: Model precision ("float32" or "float16").

    Returns:
        Path to the exported TorchScript file.
    """
    output_path = Path(output_path)

    logger.info("Instantiating MattingRefine with backbone=%s", backbone)
    model = TorchScriptWrapper(backbone).eval()

    logger.info("Loading checkpoint from %s", checkpoint_path)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)

    # Freeze parameters
    for p in model.parameters():
        p.requires_grad = False

    if precision == "float16":
        logger.info("Converting model to float16 precision")
        model = model.half()

    logger.info("Scripting model with torch.jit.script...")
    scripted = torch.jit.script(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))
    logger.info("TorchScript model saved to %s", output_path)

    return output_path
