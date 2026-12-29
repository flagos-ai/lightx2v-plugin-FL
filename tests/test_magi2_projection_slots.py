"""CPU protocol tests for the two projection slots and inventory checks."""
from contextlib import nullcontext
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
    slots.close()
    assert slots.stream.synchronized == compute.synchronized == 1
