from __future__ import annotations

import torch
import torch.fx
from torch import nn


def read_layers(model: nn.Module) -> list:
    """Read a chain of Linear and ReLU layers."""
    if any(m.training for m in model.modules()):
        raise ValueError("put the model in eval mode first")
    # fx misses hooks
    if any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError("models with forward hooks aren't supported")
    if isinstance(model, nn.Linear):
        model = nn.Sequential(model)

    layers: list = []
    prev = None
    for node in torch.fx.symbolic_trace(model).graph.nodes:
        if node.op == "placeholder" and prev is None:
            prev = node
            continue
        if node.op == "output" and node.args[0] is prev:
            break
        if node.args[:1] != (prev,) or len(node.args) > 1:
            raise ValueError("only a straight chain of layers is supported")

        module = model.get_submodule(node.target) if node.op == "call_module" else None
        if isinstance(module, nn.Linear):
            if module.weight.dtype != torch.float32 or module.weight.device.type != "cpu":
                raise ValueError("weights have to be float32 on the CPU")
            layers.append(module)
        elif isinstance(module, nn.ReLU) or node.target in (torch.relu, nn.functional.relu):
            layers.append("relu")
        else:
            raise ValueError(f"unsupported step: {node.format_node()}")
        prev = node
    return layers


@torch.no_grad()
def run_backwards(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run the model with each dot product summed backwards."""
    for layer in read_layers(model):
        if layer == "relu":
            x = torch.relu(x)
            continue
        total = torch.zeros(layer.out_features) if layer.bias is None else layer.bias
        for j in reversed(range(layer.in_features)):
            total = total + layer.weight[:, j] * x[..., j, None]
        x = total
    return x
