from __future__ import annotations

from collections.abc import Iterable
from collections import defaultdict
from typing import Any
import re

import torch
from torch import nn


DEFAULT_TARGET_TYPES = (nn.Linear, nn.Conv2d)
LEGACY_TARGET_TYPES = (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)


class NonIdealWrapper(nn.Module):
    """Wrap matrix operators and perturb only their activation input."""

    def __init__(self, module: nn.Module, backend, layer_name: str):
        super().__init__()
        self.module = module
        self.backend = backend
        self.layer_name = layer_name

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            module = self._modules.get("module")
            if module is not None and hasattr(module, name):
                return getattr(module, name)
            raise exc

    def forward(self, *args, **kwargs):
        if args and torch.is_tensor(args[0]):
            args = (
                self.backend.apply_input(args[0], layer_name=self.layer_name),
                *args[1:],
            )
        elif "input" in kwargs and torch.is_tensor(kwargs["input"]):
            kwargs = dict(kwargs)
            kwargs["input"] = self.backend.apply_input(
                kwargs["input"], layer_name=self.layer_name
            )
        return self.module(*args, **kwargs)


def wrap_model(
    model: nn.Module,
    backend,
    target_types: Iterable[type[nn.Module]] = DEFAULT_TARGET_TYPES,
    prefix: str = "",
    include_patterns: Iterable[str] | None = None,
    exclude_patterns: Iterable[str] | None = None,
) -> nn.Module:
    """Recursively replace target modules with input-distortion wrappers."""
    target_tuple = tuple(target_types)
    include_res = [re.compile(pattern) for pattern in include_patterns or ()]
    exclude_res = [re.compile(pattern) for pattern in exclude_patterns or ()]

    def should_wrap(layer_name: str) -> bool:
        if include_res and not any(
            pattern.search(layer_name) for pattern in include_res
        ):
            return False
        if exclude_res and any(pattern.search(layer_name) for pattern in exclude_res):
            return False
        return True

    for name, child in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, NonIdealWrapper):
            continue
        if isinstance(child, target_tuple) and should_wrap(full_name):
            setattr(model, name, NonIdealWrapper(child, backend, layer_name=full_name))
        else:
            wrap_model(
                child,
                backend,
                target_tuple,
                full_name,
                include_patterns=include_patterns,
                exclude_patterns=exclude_patterns,
            )
    return model


def set_backend(model: nn.Module, backend) -> None:
    """Update all existing non-ideality wrappers in-place."""
    for module in model.modules():
        if isinstance(module, NonIdealWrapper):
            module.backend = backend


def module_coverage(
    model: nn.Module,
    wrapper_types: Iterable[type[nn.Module]] = (NonIdealWrapper,),
    target_types: Iterable[type[nn.Module]] = DEFAULT_TARGET_TYPES,
) -> dict[str, Any]:
    """Count target matrix operators that are wrapped by an IMC/QAT wrapper.

    Wrapped target modules are registered as ``<name>.module`` children, so this
    helper treats the wrapper as the counted target and skips its inner module.
    """

    wrapper_tuple = tuple(wrapper_types)
    target_tuple = tuple(target_types)
    wrapped_child_names: set[str] = set()
    wrapped_names: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, wrapper_tuple):
            continue
        child = getattr(module, "module", None)
        if isinstance(child, target_tuple):
            wrapped_names.append(str(getattr(module, "layer_name", name)))
            wrapped_child_names.add(f"{name}.module" if name else "module")

    quantizable = 0
    unwrapped_names: list[str] = []
    for name, module in model.named_modules():
        if name in wrapped_child_names:
            continue
        if isinstance(module, wrapper_tuple):
            child = getattr(module, "module", None)
            if isinstance(child, target_tuple):
                quantizable += 1
            continue
        if isinstance(module, target_tuple):
            quantizable += 1
            unwrapped_names.append(name)

    wrapped = len(wrapped_names)
    unwrapped = max(quantizable - wrapped, 0)
    return {
        "quantizable_modules": quantizable,
        "wrapped_modules": wrapped,
        "unwrapped_modules": unwrapped,
        "wrapped_module_ratio": wrapped / quantizable if quantizable else 0.0,
        "wrapped_module_names": wrapped_names,
        "unwrapped_module_names": unwrapped_names,
    }


def coverage_metric_fields(
    model: nn.Module,
    wrapper_types: Iterable[type[nn.Module]] = (NonIdealWrapper,),
    target_types: Iterable[type[nn.Module]] = DEFAULT_TARGET_TYPES,
) -> dict[str, int | float]:
    coverage = module_coverage(
        model, wrapper_types=wrapper_types, target_types=target_types
    )
    return {
        "quantizable_modules": int(coverage["quantizable_modules"]),
        "wrapped_modules": int(coverage["wrapped_modules"]),
        "unwrapped_modules": int(coverage["unwrapped_modules"]),
        "wrapped_module_ratio": float(coverage["wrapped_module_ratio"]),
    }


def _first_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            try:
                return _first_tensor(item)
            except TypeError:
                continue
    if isinstance(value, dict):
        for item in value.values():
            try:
                return _first_tensor(item)
            except TypeError:
                continue
    raise TypeError("profiled matrix operator did not return a tensor")


def _operator_macs(module: nn.Module, output: Any) -> int:
    output_tensor = _first_tensor(output)
    if isinstance(module, nn.Linear):
        return int(output_tensor.numel() * module.in_features)
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        kernel_elements = module.kernel_size[0] * module.kernel_size[1]
        inputs_per_output = module.in_channels // module.groups * kernel_elements
        return int(output_tensor.numel() * inputs_per_output)
    raise TypeError(f"unsupported profiled operator: {type(module).__name__}")


def coverage_profile(
    model: nn.Module,
    example_args: tuple[Any, ...] = (),
    example_kwargs: dict[str, Any] | None = None,
    wrapper_types: Iterable[type[nn.Module]] = (NonIdealWrapper,),
    target_types: Iterable[type[nn.Module]] = DEFAULT_TARGET_TYPES,
) -> dict[str, Any]:
    """Profile module-, parameter- and invocation-weighted MAC coverage."""

    wrapper_tuple = tuple(wrapper_types)
    target_tuple = tuple(target_types)
    wrapped_child_names: set[str] = set()
    entries: list[dict[str, Any]] = []

    for name, module in model.named_modules():
        if not isinstance(module, wrapper_tuple):
            continue
        child = getattr(module, "module", None)
        if not isinstance(child, target_tuple):
            continue
        entries.append(
            {
                "layer_name": str(getattr(module, "layer_name", name)),
                "module_name": name,
                "module_type": type(child).__name__,
                "wrapped": True,
                "parameters": sum(
                    parameter.numel() for parameter in child.parameters(recurse=False)
                ),
                "hook_module": module,
                "operator": child,
            }
        )
        wrapped_child_names.add(f"{name}.module" if name else "module")

    for name, module in model.named_modules():
        if name in wrapped_child_names or isinstance(module, wrapper_tuple):
            continue
        if not isinstance(module, target_tuple):
            continue
        entries.append(
            {
                "layer_name": name,
                "module_name": name,
                "module_type": type(module).__name__,
                "wrapped": False,
                "parameters": sum(
                    parameter.numel() for parameter in module.parameters(recurse=False)
                ),
                "hook_module": module,
                "operator": module,
            }
        )

    macs: dict[str, int] = defaultdict(int)
    invocations: dict[str, int] = defaultdict(int)
    handles = []
    for entry in entries:
        module_name = str(entry["module_name"])
        operator = entry["operator"]

        def hook(_module, _inputs, output, *, name=module_name, op=operator):
            macs[name] += _operator_macs(op, output)
            invocations[name] += 1

        handles.append(entry["hook_module"].register_forward_hook(hook))

    training_states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            model(*(example_args or ()), **(example_kwargs or {}))
    finally:
        for handle in handles:
            handle.remove()
        for module, training in training_states:
            module.training = training

    ledger = []
    for entry in entries:
        module_name = str(entry["module_name"])
        ledger.append(
            {
                "layer_name": entry["layer_name"],
                "module_name": module_name,
                "module_type": entry["module_type"],
                "wrapped": entry["wrapped"],
                "parameters": int(entry["parameters"]),
                "macs": macs[module_name],
                "invocations": invocations[module_name],
            }
        )
    ledger.sort(key=lambda row: str(row["module_name"]))
    wrapped = [row for row in ledger if bool(row["wrapped"])]
    total_parameters = sum(int(row["parameters"]) for row in ledger)
    wrapped_parameters = sum(int(row["parameters"]) for row in wrapped)
    total_macs = sum(int(row["macs"]) for row in ledger)
    wrapped_macs = sum(int(row["macs"]) for row in wrapped)
    return {
        "quantizable_modules": len(ledger),
        "wrapped_modules": len(wrapped),
        "unwrapped_modules": len(ledger) - len(wrapped),
        "wrapped_module_ratio": len(wrapped) / len(ledger) if ledger else 0.0,
        "quantizable_parameters": total_parameters,
        "wrapped_parameters": wrapped_parameters,
        "unwrapped_parameters": total_parameters - wrapped_parameters,
        "wrapped_parameter_ratio": wrapped_parameters / total_parameters
        if total_parameters
        else 0.0,
        "profiled_macs": total_macs,
        "wrapped_macs": wrapped_macs,
        "unwrapped_macs": total_macs - wrapped_macs,
        "wrapped_mac_ratio": wrapped_macs / total_macs if total_macs else 0.0,
        "layers": ledger,
    }
