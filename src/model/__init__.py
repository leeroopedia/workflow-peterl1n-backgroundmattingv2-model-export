"""
BackgroundMattingV2 model architectures.

Provides MattingBase and MattingRefine models for background matting.
"""

from .model import Base, MattingBase, MattingRefine

__all__ = ["Base", "MattingBase", "MattingRefine"]
