# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.dfly import Mistral5DFlyForCausalLM
    from .nvidia.model import (
        Mistral5ForCausalLM,
        Mistral5ForConditionalGeneration,
    )
    from .nvidia.mtp import Mistral5MTP

__all__ = [
    "Mistral5DFlyForCausalLM",
    "Mistral5ForCausalLM",
    "Mistral5ForConditionalGeneration",
    "Mistral5MTP",
]


def __getattr__(name: str):
    if name in __all__:
        if name == "Mistral5MTP":
            module = "mtp"
        elif name == "Mistral5DFlyForCausalLM":
            module = "dfly"
        else:
            module = "model"
        return getattr(import_module(f"{__name__}.nvidia.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
