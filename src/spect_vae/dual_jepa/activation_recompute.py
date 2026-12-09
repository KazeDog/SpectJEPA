"""Opt-in whole-view recomputation preserving dropout RNG and module modes."""
from contextlib import contextmanager, nullcontext
import torch
from torch.utils.checkpoint import checkpoint


@contextmanager
def restore_modes(modes):
    previous = [(module, module.training) for module, _ in modes]
    try:
        for module, training in modes:
            module.training = training
        yield
    finally:
        for module, training in previous:
            module.training = training


def recompute(function, *args, modules, enabled=False):
    if not enabled or not torch.is_grad_enabled():
        return function(*args)
    modes = [(child, child.training) for module in modules for child in module.modules()]
    return checkpoint(function, *args, use_reentrant=False,
                      context_fn=lambda: (nullcontext(), restore_modes(modes)))
