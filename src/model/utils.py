"""
Utility functions for model weight loading.
"""

from typing import Dict

import torch
from torch import nn, Tensor


def load_matched_state_dict(
    model: nn.Module, state_dict: Dict[str, Tensor], print_stats: bool = True
) -> None:
    """
    Load only weights that match in key and shape, ignoring others.

    This is useful for loading pretrained weights from a model with a different
    architecture (e.g., DeepLabV3 weights into the matting encoder).

    Args:
        model: Target model to load weights into.
        state_dict: Source state dict with pretrained weights.
        print_stats: Whether to print matching statistics.
    """
    num_matched, num_total = 0, 0
    curr_state_dict = model.state_dict()
    for key in curr_state_dict.keys():
        num_total += 1
        if key in state_dict and curr_state_dict[key].shape == state_dict[key].shape:
            curr_state_dict[key] = state_dict[key]
            num_matched += 1
    model.load_state_dict(curr_state_dict)
    if print_stats:
        print(f"Loaded state_dict: {num_matched}/{num_total} matched")
