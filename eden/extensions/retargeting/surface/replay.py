"""Bounded, thread-local CUDA step programs for the offline trajectory fit."""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from dataclasses import dataclass

import torch

_cache = threading.local()


@dataclass
class _Program:
    slots: list
    state: dict
    steps: list


def _visit(obj, tensors, *, clone=False):
    """Describe the static control flow, or make a private copy for capture.

    Inputs are the solver snapshot, its tensor-only rig/capsules, stage
    parameters and contact records. Even calibration tensors are dynamic.
    Never bind the original caller's storage to a reusable CUDA graph.
    """
    if isinstance(obj, torch.Tensor):
        buf = obj.contiguous().clone() if clone else obj
        tensors.append(buf)
        return buf if clone else (torch.Tensor, obj.shape, obj.dtype, obj.device)
    if isinstance(obj, dict):
        data = {k: _visit(v, tensors, clone=clone) for k, v in obj.items()}
        return data if clone else tuple(data.items())
    if isinstance(obj, (tuple, list)):
        data = [_visit(v, tensors, clone=clone) for v in obj]
        return type(obj)(data) if clone else tuple(data)
    if hasattr(obj, "__dict__"):
        # Static names, scene slices and SMPL-X style indices are only
        # consumed by the encoder, never in a solver step.
        fields = {k: v for k, v in vars(obj).items() if k not in ("names", "entity_slices", "joints", "style")}
        values = _visit(fields, tensors, clone=clone)
        if not clone:
            return type(obj), values
        snapshot = copy.copy(obj)
        vars(snapshot).update(values)
        return snapshot
    return obj


def _capture(factory, inputs, schedule):
    slots = []
    state = _visit(inputs, slots, clone=True)
    warm = factory(**state)
    for start, _ in schedule:
        warm(start)
    # Rebuild the closure to clear contact locks created during warmup.
    advance = factory(**state)
    steps = []
    pool = torch.cuda.graph_pool_handle()
    for start, count in schedule:
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            advance(start)
        finally:
            graph.capture_end()
        steps.append((graph, count))
    return _Program(slots, state, steps)


def _make_room(programs, device):
    # A private pool can remain reserved after its last graph is destroyed.
    # A long run with many batch shapes can exhaust the device during capture,
    # where the allocator cannot collect retired pools. Trim on misses only.
    capacity = torch.cuda.get_device_properties(device).total_memory
    # The two-hand schedule with full and short tiles exceeds 32 graphs.
    # Reserve extra entries only on large GPUs. Retain the same allocator
    # pressure limit even when the entry limit is higher.
    gib = capacity / (1 << 30)
    limit = 48 if gib >= 40 else 32 if gib >= 32 else 12
    if len(programs) >= limit:
        programs.popitem(last=False)
    threshold = capacity * 0.60
    if torch.cuda.memory_reserved(device) > threshold:
        torch.cuda.empty_cache()
        if torch.cuda.memory_reserved(device) > threshold and len(programs) > 3:
            # Keep the most recent trajectory's three stages.
            while len(programs) > 3:
                programs.popitem(last=False)
            torch.cuda.empty_cache()


def run(factory, state, schedule, *, outputs=("q", "failed", "overflow")):
    """Replay ordered stages. A private pool per program preserves contact locks.

    All mutable outputs are copied out before a subsequent call can overwrite
    them. Eviction and reuse are ordered on the same stream as graph execution.
    """
    q = state["q"]
    inputs = []
    # Inference-mode slots cannot be updated by an ordinary no-grad replay.
    signature = (factory, torch.is_inference_mode_enabled(), tuple(schedule), _visit(state, inputs))
    with torch.cuda.device(q.device):
        stores = _cache.__dict__
        if q.device not in stores:
            stores[q.device] = (torch.cuda.Stream(), OrderedDict())
        stream, programs = stores[q.device]
        caller = torch.cuda.current_stream()
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                if signature not in programs:
                    _make_room(programs, q.device)
                    programs[signature] = _capture(factory, state, schedule)
                program = programs[signature]
                programs.move_to_end(signature)
                for slot, src in zip(program.slots, inputs, strict=True):
                    slot.copy_(src)
                for graph, count in program.steps:
                    for _ in range(count):
                        graph.replay()
                for name in outputs:
                    state[name].copy_(program.state[name])
                for k, pose in state.get("poses", {}).items():
                    if k in state["starts"]:
                        pose.copy_(program.state["poses"][k])
        finally:
            caller.wait_stream(stream)
