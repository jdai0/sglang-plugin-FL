"""Resolve a route before executing either the FlagGems or TorchMUSA kernel."""

from contextvars import ContextVar
from functools import partial
import logging
import os

import torch

from .policy import (
    CALLSITE_REQUIRED, DIAGNOSTIC_ENV, F1_REMOVED_IMPLEMENTATIONS,
    GROUP_ENV, ROUTES,
    selected_cases, selected_groups,
)


LOG = logging.getLogger(__name__)
KEY = "PrivateUse1"
_library = None
_inside_candidate = ContextVar("sglang_fl_ocr_inside_candidate", default=False)


def compile_argument(example):
    if isinstance(example, dict):
        if set(example) not in ({"dtype", "shape", "stride"}, {"dtype", "shape", "stride", "device"}):
            raise ValueError("Tensor case arguments require dtype, shape and stride")
        dtype = getattr(torch, example["dtype"], None)
        shape, stride = tuple(example["shape"]), tuple(example["stride"])
        on_cpu = example.get("device") == "cpu"
        if "device" in example and not on_cpu:
            raise ValueError("An explicit tensor device must be cpu")
        if not isinstance(dtype, torch.dtype) or len(shape) != len(stride) or any(
            type(n) is not int or n < 0 for n in (*shape, *stride)
        ):
            raise ValueError(f"Invalid tensor metadata in case: {example}")

        def match_tensor(value, device):
            return (isinstance(value, torch.Tensor)
                    and (value.device.type == "cpu" if on_cpu else value.device == device)
                    and value.dtype == dtype and value.shape == shape and value.stride() == stride)

        return match_tensor
    if isinstance(example, list):
        checks = tuple(map(compile_argument, example))

        def match_sequence(value, device):
            return (isinstance(value, (tuple, list)) and len(value) == len(checks)
                    and all(check(item, device) for check, item in zip(checks, value)))

        return match_sequence

    return lambda value, _: type(value) is type(example) and value == example


def arguments_of(schema):
    name, _, overload = schema.partition(".")
    packet = getattr(torch.ops.aten, name)
    return tuple(getattr(packet, overload or "default")._schema.arguments)


def bind(arguments, args, kwargs):
    return (*args, *(kwargs.get(arg.name, arg.default_value) for arg in arguments[len(args):]))


def signature(value):
    if isinstance(value, torch.Tensor):
        return str(value.dtype), list(value.shape), list(value.stride()), value.device.type
    if isinstance(value, (tuple, list)):
        return [signature(item) for item in value]
    return value


def generic_allowed(schema, values):
    target = values[0]
    if schema == "add_.Tensor":
        other = values[1]
        if not isinstance(other, torch.Tensor):
            return (schema == "add_.Tensor" and type(other) is int
                    and target.dtype == torch.int64 and target.is_contiguous())
        if target.ndim == 5 or (target.ndim == other.ndim == 4 and target.stride() != other.stride()):
            return False
    if schema == "mul.Tensor" and tuple(target.shape) == (16, 101, 4096):
        return False
    if schema == "index_select" and (target.ndim != 2 or values[1] not in (0, -2)):
        # The N10 prefix packer selects from rank-1 locations and rank-4 K/V pages.
        return False
    if schema == "index.Tensor" and any(
        index is not None and (index.dtype not in (torch.int32, torch.int64) or not index.is_contiguous())
        for index in values[1]
    ):
        return False
    if schema == "add_.Tensor":
        return target.is_contiguous() and not torch._C._is_alias_of(target, values[1])
    if schema in CALLSITE_REQUIRED:
        from .kv_sites import verified_write

        return verified_write(schema, values)
    return True


def make_dispatch(schema, cases, original, gems, is_capturing, diagnostic=False):
    arguments = arguments_of(schema)
    positional = sum(not arg.kwarg_only for arg in arguments)
    native_binary = {
        "add_.Tensor": torch.add,
        "mul.Tensor": torch.mul,
    }.get(schema)
    checks = []
    for case in cases:
        if len(case.args) != len(arguments):
            raise ValueError(f"{schema} expects {len(arguments)} case arguments for {case.name}")
        checks.append((case, tuple(map(compile_argument, case.args))))
    seen = set()
    misses = set()

    def run_candidate(label, implementation, values):
        token = _inside_candidate.set(True)
        try:
            result = implementation(*values[:positional], **{
                arg.name: value for arg, value in zip(arguments[positional:], values[positional:])
            })
            if diagnostic and label not in seen:
                seen.add(label)
                LOG.info("OCR F2 ATen %s hit %s", schema, label)
        finally:
            _inside_candidate.reset(token)

    def select(keys, *args, **kwargs):
        values = bind(arguments, args, kwargs)
        target = values[0]
        if not _inside_candidate.get():
            if isinstance(target, torch.Tensor) and target.device.type == "musa":
                if checks and generic_allowed(schema, values):
                    for case, predicates in checks:
                        if all(check(value, target.device) for check, value in zip(predicates, values)):
                            if is_capturing() == (case.mode == "capture"):
                                return run_candidate(case.name, gems, values)
                if diagnostic and checks and len(misses) < 6:
                    detail = repr([signature(value) for value in values])
                    if detail not in misses:
                        misses.add(detail)
                        LOG.info("OCR F2 ATen %s fallback %s", schema, detail)
        if native_binary and isinstance(target, torch.Tensor) and isinstance(values[1], (bool, int, float, complex)):
            # TorchMUSA may enter a Tensor overload with a Python number. The
            # independent out overload keeps native promotion and avoids recursion.
            scalar = values[1]
            out = target if schema == "add_.Tensor" else torch.empty(
                0, dtype=torch.result_type(target, scalar), device=target.device,
            )
            if native_binary is torch.mul:
                return native_binary(target, scalar, out=out)
            return native_binary(target, scalar, alpha=values[2], out=out)
        return original.call_boxed(keys, *args, **kwargs)

    return select


def install_dispatchers(library, routes, gems_module, is_capturing, diagnostic):
    # Save every original before overriding any PrivateUse1 entry.
    originals = {schema: torch.library.get_kernel(f"aten::{schema}", KEY) for schema in routes}
    adapters = {
        schema: make_dispatch(
            schema, cases, originals[schema],
            getattr(gems_module, ROUTES[schema].implementation) if cases else None,
            is_capturing, diagnostic,
        )
        for schema, cases in routes.items()
    }
    for schema, adapter in adapters.items():
        library.impl(schema, adapter, KEY, with_keyset=True)


def register():
    global _library
    if _library is not None:
        return
    groups = selected_groups(os.getenv(GROUP_ENV, ""))
    routes = selected_cases(groups)
    direct = set(filter(None, os.getenv("SGLANG_FL_FLAGOS_WHITELIST", "").split(",")))
    if not direct or direct & F1_REMOVED_IMPLEMENTATIONS:
        raise ValueError("OCR F2 requires its reduced F1 FlagGems whitelist")
    if direct & {ROUTES[schema].implementation for schema in routes}:
        raise ValueError("OCR F2 guarded overloads also appear in the direct FlagGems whitelist")
    if routes:
        import flag_gems
        from torch_musa.musa_graph import is_current_stream_capturing

        diagnostic = os.getenv(DIAGNOSTIC_ENV) == "1"
        library = torch.library.Library("aten", "IMPL")
        try:
            install_dispatchers(library, routes, flag_gems,
                                is_current_stream_capturing, diagnostic)
            if routes.keys() & CALLSITE_REQUIRED:
                from .kv_sites import register_hooks

                register_hooks(routes.keys() & CALLSITE_REQUIRED)
        except Exception:
            library._destroy()
            raise
        _library = library
    LOG.info("OCR F2 ATen groups=%s guarded_overloads=%s", groups, tuple(routes))
