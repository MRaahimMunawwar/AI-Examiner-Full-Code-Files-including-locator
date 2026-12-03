"""Qwen3-VL semantic locator layer for the AI Examiner.

Cloud-side only: it turns an exam page image into the boxes JSON that the C++ engine
(imgproc --crop-boxes) crops. No dataset writes - output lands in the -o directory you name.
"""
from . import boxes, backends, render, rules  # noqa: F401
from .cli import main

__all__ = ["boxes", "backends", "render", "rules", "main"]
__version__ = "0.1.0"
