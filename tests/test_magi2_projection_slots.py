# SPDX-License-Identifier: Apache-2.0
"""Projection ownership, failure cleanup, and cross-stream double buffering."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event as Signal
from types import SimpleNamespace

import pytest
import torch

from lightx2v_fl.models.magi2 import projection_slots as mod


class Stream:
    def __init__(self):
        self.waits, self.synchronized = [], 0

    def wait_stream(self, other):
        self.waits.append(other)

    def wait_event(self, event):
        assert event.recorded
        self.waits.append(event)

    def synchronize(self):
        self.synchronized += 1


class Event:
    def __init__(self):
        self.recorded, self.synchronized = False, 0

    def record(self, stream):
        self.recorded = True

    def synchronize(self):
        assert self.recorded
        self.synchronized += 1


class Runtime:
    def Stream(self, device=None):
        return Stream()

    def Event(self):
        return Event()

    def stream(self, stream):
        return nullcontext()


class MM:
    def __init__(self, name, value, transpose=False):
        self.weight_name, self.weight = name, None
        w = torch.full((2, 3), value, dtype=torch.bfloat16)
        self.pin_weight = w.t() if transpose else w

    def _get_actual_weight(self):
        return self.weight


@pytest.fixture
def slots(monkeypatch):
    # CPU-only storage/event mocks; real GPU stream ordering requires integration tests.
    empty = torch.empty

    def cpu_empty(*a, **kw):
        kw.pop("pin_memory", None)
        return empty(*a, **kw)

    monkeypatch.setattr(mod.torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(mod, "projection_leaves", lambda block, policy: iter(block))
    out = mod.ProjectionSlots()
    return out


def capture(slots, n=3):
    blocks = [[MM(f"{i}.a", i + 1), MM(f"{i}.b", i + 6, True)] for i in range(n)]
    for i, block in enumerate(blocks):
        slots.capture(i, block, expected_keys={mm.weight_name for mm in block})
    return blocks


def test_inventory_is_derived_and_slots_reused(slots):
    blocks = capture(slots)
    slots.bind(torch.device("cpu"), Runtime(), expected_count=3)
    assert sum(x.numel() * x.element_size() for x in slots.host) == 72
    assert len(slots.slots) == 2
    assert blocks[0][0].weight.data_ptr() == blocks[2][0].weight.data_ptr()
    assert blocks[0][0].weight.data_ptr() != blocks[1][0].weight.data_ptr()
    compute = Stream()
    for _ in range(2):
        seen = []

        def run(i):
            seen.append(i)
            assert torch.equal(blocks[i][0].weight, blocks[i][0].pin_weight)
            assert torch.equal(blocks[i][1].weight, blocks[i][1].pin_weight)
            with pytest.raises(RuntimeError, match="concurrent"):
                slots.schedule(3, compute, lambda j: None)

        # Eager CPU test, retire/wait bookkeeping only; fake event execution
        # means ready/retired counts, not actual asynchronous device timing.
        slots.schedule(3, compute, run)
        assert seen == [0, 1, 2]
    with pytest.raises(RuntimeError):
        slots.bind(torch.device("cpu"), Runtime(), expected_count=3)
    slots.close()
    slots.close()
    assert compute.synchronized == 1
    with pytest.raises(RuntimeError):
        slots.schedule(3, compute, lambda i: None)


def test_inventory_rejects_missing_or_duplicate_leaves(slots):
    a = MM("a", 1)
    with pytest.raises(ValueError):
        slots.capture(0, [a], expected_keys={"a", "b"})
    with pytest.raises(ValueError):
        slots.capture(0, [a, a], expected_keys={"a"})
    capture(slots, n=1)
    with pytest.raises(ValueError):
        slots.bind(torch.device("cpu"), Runtime(), expected_count=2)


def test_failure_discards_manager_and_drains_compute(slots):
    capture(slots, n=1)
    slots.bind(torch.device("cpu"), Runtime(), expected_count=1)
    compute = Stream()

    def fail(i):
        raise RuntimeError("consumer failure")

    with pytest.raises(RuntimeError, match="consumer failure"):
        slots.schedule(1, compute, fail)
    assert slots.broken
    with pytest.raises(RuntimeError):
        slots.schedule(1, compute, lambda i: None)
    stream = slots.stream
    assert stream.synchronized == compute.synchronized == 1
    slots.close()
    assert stream.synchronized == compute.synchronized == 1
    assert slots.stream is None


def test_capture_failure_does_not_rebind_prefix(slots, monkeypatch):
    block = [MM("a", 1), MM("b", 2)]
    original = [mm.pin_weight for mm in block]
    copy = torch.Tensor.copy_

    def fail_second(dst, src, *args, **kwargs):
        if src is original[1]:
            raise RuntimeError("copy failed")
        return copy(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_second)
    with pytest.raises(RuntimeError, match="copy failed"):
        slots.capture(0, block, expected_keys={"a", "b"})
    assert all(mm.pin_weight is prev for mm, prev in zip(block, original))
    assert not slots.host and not slots.layout


@pytest.mark.parametrize("fault", ["pooled", "offset", "replacement", "unpinned"])
def test_inventory_checks_storage_and_offset(slots, monkeypatch, fault):
    block = capture(slots, 1)[0]
    leaf = block[0]
    if fault == "pooled":
        slots.host[0] = slots.host[0].clone()
    elif fault == "offset":
        leaf.pin_weight.as_strided_((2, 3), (3, 1), 1)
    elif fault == "replacement":
        leaf.pin_weight = leaf.pin_weight.clone()
    else:
        monkeypatch.setattr(
            torch.Tensor, "is_pinned", lambda t: t is not leaf.pin_weight
        )
    with pytest.raises(ValueError, match="inventory"):
        slots.bind(torch.device("cpu"), Runtime(), expected_count=1)
    assert all(mm.weight is None for mm in block)
    assert not slots.slots and slots.stream is None


def test_failed_bind_rolls_back_all_device_views(slots, monkeypatch):
    blocks = capture(slots, 2)
    leaf = blocks[1][1]
    with monkeypatch.context() as patch:
        # The same first data pointer cannot validate a transposed view.
        patch.setattr(leaf, "_get_actual_weight", lambda: leaf.weight.T)
        with pytest.raises(ValueError, match="stale weight"):
            slots.bind(torch.device("cpu"), Runtime(), expected_count=2)
    assert slots.stream is None and not slots.slots
    assert all(mm.weight is None for block in blocks for mm in block)
    slots.bind(torch.device("cpu"), Runtime(), expected_count=2)
    slots.close()
    assert all(
        mm.weight is None and mm.pin_weight is None for block in blocks for mm in block
    )
    assert not slots.host and not slots.layout and not slots.slots


def test_close_preserves_replacements(slots):
    a, b = capture(slots, 1)[0]
    slots.bind(torch.device("cpu"), Runtime(), expected_count=1)
    a.weight = other_weight = torch.zeros_like(a.weight)
    b.pin_weight = other_pin = torch.zeros_like(b.pin_weight)
    with pytest.raises(RuntimeError, match="replaced"):
        slots.schedule(1, Stream(), lambda _: pytest.fail("unexpected launch"))
    slots.close()
    assert a.weight is other_weight and a.pin_weight is None
    assert b.pin_weight is other_pin and b.weight is None


def test_close_waits_for_forward_and_rejects_reentry(slots):
    block = capture(slots, 1)[0]
    slots.bind(torch.device("cpu"), Runtime(), expected_count=1)
    started, closing, release = Signal(), Signal(), Signal()

    def consume(_):
        with pytest.raises(RuntimeError, match="concurrent"):
            slots.close()
        started.set()
        assert release.wait(timeout=5)
        assert block[0].weight is not None

    def close():
        closing.set()
        slots.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        forward = pool.submit(slots.schedule, 1, Stream(), consume)
        try:
            assert started.wait(timeout=5)
            with pytest.raises(RuntimeError, match="concurrent"):
                slots.schedule(1, Stream(), consume)
            cleanup = pool.submit(close)
            assert closing.wait(timeout=5)
            assert not cleanup.done()
        finally:
            release.set()
        forward.result(timeout=5)
        cleanup.result(timeout=5)
    assert block[0].weight is None


def test_failed_drain_retains_views_and_can_retry_close(slots, monkeypatch):
    block = capture(slots, 1)[0]
    slots.bind(torch.device("cpu"), Runtime(), expected_count=1)
    compute = Stream()

    def failed_sync():
        raise RuntimeError("copy stream sync failed")

    def failed_compute(_):
        raise ValueError("layer failed")

    with monkeypatch.context() as patch:
        patch.setattr(slots.stream, "synchronize", failed_sync)
        with pytest.raises(ValueError, match="layer failed") as exc:
            slots.schedule(1, compute, failed_compute)
        assert "copy stream sync" in str(exc.value.__cause__)
        assert compute.synchronized == 1
        with pytest.raises(RuntimeError, match="copy stream sync"):
            slots.close()
        assert block[0].weight is not None and block[0].pin_weight is not None
        assert slots.broken and compute.synchronized == 2
    slots.close()
    assert compute.synchronized == 3
    assert block[0].weight is None and block[0].pin_weight is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real CUDA streams")
def test_cuda_slots_reuse_across_streams_and_drain_failed_consumer(monkeypatch):
    monkeypatch.setattr(mod, "projection_leaves", lambda block, policy: iter(block))
    manager = mod.ProjectionSlots()
    blocks = capture(manager, n=5)
    device = torch.device("cuda", torch.cuda.current_device())
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    manager.bind(device, torch.cuda, expected_count=len(blocks))
    seen = []
    expected = []

    def run_block(i, block, state, round_id):
        assert torch.cuda.current_stream() == streams[round_id % 2]
        # Read both the row-major and transposed projection after a real
        # outstanding compute dependency, including reuse of slot zero.
        a, b = block
        seen.append(a.weight @ b.weight)
        expected.append(3 * (i + 1) * (i + 6))
        if round_id == 2 and i == 2:
            raise RuntimeError("failed after device enqueue")
        return state

    infer = SimpleNamespace(run_block=run_block)
    try:
        for round_id, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                manager.forward(infer, blocks, None, (round_id,))
        with (
            torch.cuda.stream(streams[0]),
            pytest.raises(RuntimeError, match="device enqueue"),
        ):
            manager.forward(infer, blocks, None, (2,))
        assert manager.broken and manager.stream.query() and streams[0].query()
        assert len(seen) == 13
        for actual, value in zip(seen, expected):
            assert torch.equal(
                actual.cpu(), torch.full((2, 2), value, dtype=torch.bfloat16)
            )
    finally:
        manager.close()
    assert all(
        mm.weight is None and mm.pin_weight is None for block in blocks for mm in block
    )
