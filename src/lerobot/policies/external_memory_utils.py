"""Host-side precision controls; generic storage kernels remain unchanged."""

from contextlib import nullcontext

import torch


def external_memory_autocast(device, *, training: bool, follow_amp: bool, inference_follow_amp: bool):
    """Inherit the host's autocast or establish a local FP32 compute region.

    This does not cast parameters or detach/cast recurrent states. Host adapters
    supply FP32 inputs/parameters; kernels keep their FP32 state accumulation.
    Inference keeps each host's pre-existing policy until separately configured.
    """
    inherit = follow_amp if training else inference_follow_amp
    return nullcontext() if inherit else torch.autocast(device_type=device.type, enabled=False)
