# SPDX-License-Identifier: Apache-2.0
"""Pinned CPU projections and event-ordered two-slot device staging."""

from contextlib import contextmanager
from threading import Lock, get_ident

import torch

# Component policies, independent of checkpoint byte count or layer count.
PROJECTION_OFFLOAD_POLICIES = frozenset(("base", "shared", "splitmerge", "both"))


def projection_leaves(block, policy="base"):
    if policy not in PROJECTION_OFFLOAD_POLICIES:
        raise ValueError(f"Unknown MAGI-2 projection offload policy: {policy!r}")
    a, m = block.attention, block.mlp
    pair = (
        (m.modality_specific_shared_expert_fc1, m.modality_specific_shared_expert_fc2)
        if block.is_moe_layer
        else (m.up_gate_proj, m.down_proj)
    )
    for layer in (a.linear_qkv, a.linear_proj, *pair):
        yield from ((layer.linear,) if layer.linear is not None else layer.linears)
    if block.is_moe_layer:
        if policy in ("shared", "both"):
            yield m.shared_expert_fc1
            yield m.shared_expert_fc2
        if policy in ("splitmerge", "both"):
            yield m.split_linear
            yield m.merge_linear


def _same_view(tensor, view):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == view.device
        and tensor.dtype == view.dtype
        and tensor.shape == view.shape
        and tensor.stride() == view.stride()
        and tensor.storage_offset() == view.storage_offset()
        and tensor.data_ptr() == view.data_ptr()
    )


def _publish(attr, changes):
    """Publish a complete set of prepared views or restore the original bindings."""
    try:
        for mm, old, view in changes:
            if getattr(mm, attr) is not old:
                raise RuntimeError("Projection owner changed during staging")
            setattr(mm, attr, view)
            if attr == "weight" and not _same_view(mm._get_actual_weight(), view):
                raise ValueError("MM cached a stale weight")
    except BaseException:
        for mm, old, view in reversed(changes):
            if getattr(mm, attr) is view:
                setattr(mm, attr, old)
        raise


class ProjectionSlots:
    def __init__(self, policy="base"):
        if policy not in PROJECTION_OFFLOAD_POLICIES:
            raise ValueError(f"Unknown MAGI-2 projection offload policy: {policy!r}")
        self.policy = policy
        self.host, self.layout, self.slots = [], [], []
        self._pins, self._weights = [], []
        self.retired = [None, None]
        self.broken = False
        self.stream = self.runtime = self.device = None
        self._lock = Lock()
        self._owner = None
        self._bound = False
        self._closed = False
        self._last_compute = None

    @contextmanager
    def _exclusive(self, *, wait=False):
        # Close waits for an admitted forward, but never for itself.
        if self._owner == get_ident() or not self._lock.acquire(blocking=wait):
            raise RuntimeError(
                "Projection staging does not support concurrent operations"
            )
        self._owner = get_ident()
        try:
            yield
        finally:
            self._owner = None
            self._lock.release()

    @torch.no_grad()
    def capture(self, idx, block, *, expected_keys):
        with self._exclusive():
            if self._bound or self._closed or self.broken:
                raise RuntimeError(
                    "Cannot capture into a bound or closed staging manager"
                )
            if idx != len(self.host):
                raise ValueError("Expected sequential blocks")
            leaves = list(projection_leaves(block, self.policy))
            keys = [mm.weight_name for mm in leaves]
            known = {id(mm) for mm, _ in self._pins}
            if (
                not leaves
                or len(set(keys)) != len(keys)
                or len(set(map(id, leaves))) != len(leaves)
                or not known.isdisjoint(map(id, leaves))
                or set(keys) != set(expected_keys)
            ):
                raise ValueError(
                    "Projection selection differs from loaded checkpoint keys"
                )
            entries, offset = [], 0
            for mm in leaves:
                w = mm.pin_weight
                if (
                    mm.weight is not None
                    or w is None
                    or w.dtype != torch.bfloat16
                    or w.ndim != 2
                    or w.numel() == 0
                    or w.device.type != "cpu"
                    or not (w.is_contiguous() or w.t().is_contiguous())
                    or getattr(mm, "has_lora_branch", False)
                    or getattr(mm, "has_diff", False)
                ):
                    raise ValueError(
                        f"Unexpected BF16 CPU projection: {mm.weight_name}"
                    )
                entries.append((mm, offset, w.shape, w.stride()))
                offset += w.numel()

            host = torch.empty(
                offset, dtype=torch.bfloat16, device="cpu", pin_memory=True
            )
            changes = []
            for mm, start, shape, stride in entries:
                old = mm.pin_weight
                view = host.as_strided(shape, stride, start)
                view.copy_(old)
                changes.append((mm, old, view))
            # Finish copies and metadata allocations before publishing any leaf.
            pins = self._pins + [(mm, view) for mm, _, view in changes]
            hosts, layouts = self.host + [host], self.layout + [entries]
            _publish("pin_weight", changes)
            self._pins, self.host, self.layout = pins, hosts, layouts

    def _validate_inventory(self, count):
        if count <= 0 or len(self.host) != count or len(self.layout) != count:
            raise ValueError("Projection inventory differs from the model layer count")
        pins = {id(mm): view for mm, view in self._pins}
        for h, entries in zip(self.host, self.layout):
            if (
                not entries
                or h.device.type != "cpu"
                or h.dtype != torch.bfloat16
                or h.ndim != 1
                or h.storage_offset() != 0
                or not h.is_contiguous()
                or not h.is_pinned()
            ):
                raise ValueError("Expected contiguous pinned CPU projection storage")
            end = 0
            for mm, offset, shape, stride in entries:
                w = mm.pin_weight
                if (
                    w is None
                    or w is not pins.pop(id(mm), None)
                    or mm.weight is not None
                    or offset != end
                    or not w.is_pinned()
                    or not _same_view(w, h.as_strided(shape, stride, offset))
                ):
                    raise ValueError("Unexpected projection inventory layout")
                end += w.numel()
            if end != h.numel():
                raise ValueError(
                    "Projection inventory does not cover its backing storage"
                )
        if pins:
            raise ValueError("Missing captured projection")

    def bind(self, device, runtime, *, expected_count):
        with self._exclusive():
            if self._bound or self._closed or self.broken:
                raise RuntimeError("Projection staging can only be bound once")
            self._validate_inventory(expected_count)
            capacity = max(h.numel() for h in self.host)
            stream = runtime.Stream(device=device)
            # First use is an asynchronous write on this stream, which can
            # differ from both the allocation caller and the first consumer.
            with runtime.stream(stream):
                slots = [
                    torch.empty(capacity, device=device, dtype=torch.bfloat16)
                    for _ in range(2)
                ]
            changes = [
                (mm, None, slots[i % 2].as_strided(shape, stride, offset))
                for i, entries in enumerate(self.layout)
                for mm, offset, shape, stride in entries
            ]
            weights = [(mm, view) for mm, _, view in changes]
            _publish("weight", changes)
            self._weights, self.slots, self.stream = weights, slots, stream
            self.runtime, self.device, self._bound = runtime, device, True

    def schedule(self, count, compute, run):
        with self._exclusive():
            if not self._bound or self._closed or self.broken:
                raise RuntimeError("Projection staging is not usable")
            if count != len(self.host):
                raise ValueError("Projection schedule differs from loaded blocks")
            if any(mm.weight is not view for mm, view in self._weights):
                raise RuntimeError("Staged projection weight was replaced")
            if compute is None:
                compute = self.runtime.current_stream(self.device)
            if getattr(compute, "device", self.slots[0].device) != self.slots[0].device:
                raise ValueError("Projection stream and slot devices differ")
            self._last_compute = compute
            try:
                with self.runtime.stream(compute):
                    self._schedule(count, compute, run)
            except BaseException as error:
                self.broken = True
                try:
                    self._drain()
                except BaseException as cleanup:
                    raise error from cleanup
                raise

    def _schedule(self, count, compute, run):
        rt, ready = self.runtime, [None, None]
        self.stream.wait_stream(compute)
        for i in range(count + 1):
            if i < count:
                s = i % 2
                with rt.stream(self.stream):
                    if self.retired[s] is not None:
                        self.stream.wait_event(self.retired[s])
                    h = self.host[i]
                    self.slots[s][: h.numel()].copy_(h, non_blocking=True)
                    ready[s] = rt.Event()
                    ready[s].record(self.stream)
            if i:
                j = (i - 1) % 2
                compute.wait_event(ready[j])
                run(i - 1)
                done = rt.Event()
                done.record(compute)
                self.retired[j] = done

    def forward(self, infer, blocks, state, args):
        def run(i):
            nonlocal state
            state = infer.run_block(i, blocks[i], state, *args)

        self.schedule(len(blocks), None, run)
        return state

    def _drain(self):
        if self._last_compute is None:
            return
        # A failed launch may precede a ready or retired event. Drain both
        # streams even when one reports an error, retaining storage on failure.
        first = None
        for obj in (self.stream, *self.retired, self._last_compute):
            if obj is not None:
                try:
                    obj.synchronize()
                except BaseException as error:
                    if first is None:
                        first = error
        if first is not None:
            raise first
        self.retired = [None, None]
        self._last_compute = None

    def close(self):
        with self._exclusive(wait=True):
            if self._closed:
                return
            try:
                self._drain()
                for attr, owners in (
                    ("weight", self._weights),
                    ("pin_weight", self._pins),
                ):
                    for mm, view in owners:
                        if getattr(mm, attr) is view:
                            setattr(mm, attr, None)
            except BaseException:
                self.broken = True
                raise
            self.host.clear()
            self.layout.clear()
            self.slots.clear()
            self._weights.clear()
            self._pins.clear()
            self.stream = self.runtime = self.device = None
            self._bound = False
            self._closed = True
