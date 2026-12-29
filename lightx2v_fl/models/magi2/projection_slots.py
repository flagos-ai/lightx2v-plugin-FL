# SPDX-License-Identifier: Apache-2.0
"""Pinned CPU projections and event-ordered two-slot device staging."""
from threading import Lock

import torch


# Component policies, independent of checkpoint byte count or layer count.
PROJECTION_OFFLOAD_POLICIES = frozenset(("base", "shared", "splitmerge", "both"))

def projection_leaves(block, policy="base"):
    if policy not in PROJECTION_OFFLOAD_POLICIES:
        raise ValueError(f"Unknown MAGI-2 projection offload policy: {policy!r}")
    a, m = block.attention, block.mlp
    pair = ((m.modality_specific_shared_expert_fc1, m.modality_specific_shared_expert_fc2)
            if block.is_moe_layer else (m.up_gate_proj, m.down_proj))
    for layer in (a.linear_qkv, a.linear_proj, *pair):
        yield from ((layer.linear,) if layer.linear is not None else layer.linears)
    if block.is_moe_layer:
        if policy in ("shared", "both"):
            yield m.shared_expert_fc1
            yield m.shared_expert_fc2
        if policy in ("splitmerge", "both"):
            yield m.split_linear
            yield m.merge_linear


class ProjectionSlots:
    def __init__(self, policy="base"):
        if policy not in PROJECTION_OFFLOAD_POLICIES:
            raise ValueError(f"Unknown MAGI-2 projection offload policy: {policy!r}")
        self.policy = policy
        self.host, self.layout = [], []
        self.retired = [None, None]
        self.broken = False
        self.stream = None
        self._lock = Lock()
        self._bound = False
        self._closed = False
        self._last_compute = None

    @torch.no_grad()
    def capture(self, idx, block, *, expected_keys):
        if self._bound or self._closed or self.broken:
            raise RuntimeError("Cannot capture into a bound or closed staging manager")
        if idx != len(self.host):
            raise ValueError("Expected sequential blocks")
        entries, offset = [], 0
        leaves = list(projection_leaves(block, self.policy))
        keys = [mm.weight_name for mm in leaves]
        if (not leaves or len(set(keys)) != len(keys)
                or len(set(map(id, leaves))) != len(leaves)
                or set(keys) != set(expected_keys)):
            raise ValueError("Projection selection differs from loaded checkpoint keys")
        for mm in leaves:
            w = mm.pin_weight
            if (mm.weight is not None or w is None or w.dtype != torch.bfloat16 or
                w.ndim != 2 or w.numel() == 0 or w.device.type != "cpu" or
                not (w.is_contiguous() or w.t().is_contiguous()) or
                getattr(mm, "has_lora_branch", False)):
                raise ValueError(f"Unexpected BF16 CPU projection: {mm.weight_name}")
            entries.append((mm, offset, w.shape, w.stride()))
            offset += w.numel()
        host = torch.empty(offset, dtype=torch.bfloat16, device="cpu", pin_memory=True)
        for mm, start, shape, stride in entries:
            view = host.as_strided(shape, stride, start)
            view.copy_(mm.pin_weight)
            mm.pin_weight = view
        self.host.append(host)
        self.layout.append(entries)

    def bind(self, device, runtime, *, expected_count):
        if self._bound or self._closed or self.broken:
            raise RuntimeError("Projection staging can only be bound once")
        if expected_count <= 0 or len(self.host) != expected_count or len(self.layout) != expected_count:
            raise ValueError("Projection inventory differs from the model layer count")
        objects = set()
        for h, entries in zip(self.host, self.layout):
            if h.device.type != "cpu" or h.dtype != torch.bfloat16 or not h.is_contiguous() or not h.is_pinned():
                raise ValueError("Expected contiguous pinned CPU projection storage")
            end = 0
            for mm, offset, shape, stride in entries:
                if (id(mm) in objects or offset != end or mm.pin_weight.shape != shape
                        or mm.pin_weight.stride() != stride or mm.weight is not None):
                    raise ValueError("Unexpected projection inventory layout")
                objects.add(id(mm))
                end += mm.pin_weight.numel()
            if end != h.numel():
                raise ValueError("Projection inventory does not cover its backing storage")
        self.runtime, self.device = runtime, device
        self.stream = runtime.Stream(device=device)
        self.slots = [torch.empty(max(x.numel() for x in self.host), device=device, dtype=torch.bfloat16)
                      for _ in range(2)]
        for i, entries in enumerate(self.layout):
            for mm, offset, shape, stride in entries:
                view = self.slots[i % 2].as_strided(shape, stride, offset)
                mm.weight = view
                if mm._get_actual_weight().data_ptr() != view.data_ptr():
                    raise ValueError("MM cached a stale weight")
        self._bound = True

    def schedule(self, count, compute, run):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Projection staging does not support concurrent forwards")
        try:
            if not self._bound or self._closed or self.broken:
                raise RuntimeError("Projection staging is not usable")
            if count != len(self.host):
                raise ValueError("Projection schedule differs from loaded blocks")
            # A prior forward on another stream may still own the slots.
            # Retired events protect them; the caller owns all other model state.
            self._last_compute = compute
            self._schedule(count, compute, run)
        finally:
            self._lock.release()

    def _schedule(self, count, compute, run):
        rt, ready = self.runtime, [None, None]
        try:
            self.stream.wait_stream(compute)
            for i in range(count):
                s = i % 2
                with rt.stream(self.stream):
                    if self.retired[s] is not None:
                        self.stream.wait_event(self.retired[s])
                    h = self.host[i]
                    self.slots[s][:h.numel()].copy_(h, non_blocking=True)
                    ready[s] = rt.Event()
                    ready[s].record(self.stream)
                if i:
                    j = (i - 1) % 2
                    compute.wait_event(ready[j])
                    run(i - 1)
                    self.retired[j] = rt.Event()
                    self.retired[j].record(compute)
            if count:
                j = (count - 1) % 2
                compute.wait_event(ready[j])
                run(count - 1)
                self.retired[j] = rt.Event()
                self.retired[j].record(compute)
        except BaseException:
            self.broken = True
            raise

    def forward(self, infer, blocks, state, args):
        compute = self.runtime.current_stream(self.device)
        def run(i):
            nonlocal state
            state = infer.run_block(i, blocks[i], state, *args)
        self.schedule(len(blocks), compute, run)
        return state

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self.stream is not None:
                self.stream.synchronize()
                for event in self.retired:
                    if event is not None:
                        event.synchronize()
                # An exception may occur before a consumer records its retired event.
                if self._last_compute is not None:
                    self._last_compute.synchronize()
            self._closed = True
