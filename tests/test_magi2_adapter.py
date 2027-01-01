# SPDX-License-Identifier: Apache-2.0
"""Exercise activation and ownership on CPU, without importing a LightX2V checkout."""

import importlib.util
import sys
import weakref
from functools import lru_cache
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def adapter(monkeypatch):
    def module(name, **attrs):
        stub = SimpleNamespace(**attrs)
        monkeypatch.setitem(sys.modules, name, stub)
        return stub

    class HostModel:
        def __init__(self, load):
            self.transformer_infer = None
            load(self)

        def _init_offload_manager(self):
            pass

        def close(self):
            self.closed = True
            if self.transformer_infer is not None:
                self.transformer_infer.close()

    class HostInfer:
        def close(self):
            self.closed = True

    class BaseRunner:
        def _init_parallel_groups(self):
            return "native groups"

    class Runner(BaseRunner):
        def create_input_info(self, request_data):
            return SimpleNamespace(**request_data)

    def native(*args, **kwargs):
        return "native"

    transport = SimpleNamespace(start_exchange=native)

    @lru_cache(maxsize=None)
    def resolve(group_key):
        return extension if group_key == 3 else transport.start_exchange

    def extension(*args):
        return "platform"

    def mhc(*args, dispatch_config=None, **kwargs):
        return dispatch_config

    def load(config):
        sp = (config.get("parallel") or {}).get("seq_p_size", 1)
        conf.configure_expert_parallelism(config, sp, 64)
        return dict(config, model_cls="magi2")

    conf = SimpleNamespace(
        configure_expert_parallelism=lambda config, size, heads: config.update(
            effective_ep=size
        ),
        load_config=load,
    )
    runner = SimpleNamespace(
        Magi2Runner=Runner,
        Magi2Model=HostModel,
        Magi2OfficialSequence=lambda **kwargs: kwargs,
    )
    ops = dict(
        get_ep_exchange=resolve,
        get_gate_bf16x3=native,
        magi2_v2_mhc_pre_norm_fused_op=native,
        mix_residual_streams=native,
        magi2_mh_moe_ranked_op=native,
    )
    networks = "lightx2v.models.networks.magi2"
    module("lightx2v_platform.base.global_var", AI_DEVICE="cpu")
    module("lightx2v.models.runners.magi2", config=conf, magi2_runner=runner)
    module(
        networks,
        base_model=SimpleNamespace(),
        kernels=SimpleNamespace(magi2_split_bf16x3=lambda x: x, **ops),
    )
    module(networks + ".model", Magi2Model=HostModel)
    module(
        networks + ".infer",
        transformer_infer=SimpleNamespace(Magi2TransformerInfer=HostInfer, **ops),
    )
    module(
        networks + ".infer.offload.transformer_infer",
        Magi2OffloadTransformerInfer=HostInfer,
    )
    module("lightx2v.common.ops.attn", ulysses_a2a_quant=transport)
    module("lightx2v.utils", parallel=SimpleNamespace(init_parallel=native))
    package = "lightx2v_fl.models.magi2"
    module(package + ".mhc", musa_mhc_pre_norm=mhc, musa_mhc_residual_mix=mhc)
    module(package + ".moe", selected_ranked_moe=lambda original, state: lambda: state)
    path = importlib.util.find_spec(package + ".adapter").origin
    spec = importlib.util.spec_from_file_location(package + "._test_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cached_exchange_keeps_platform_extensions_and_host_cache(adapter):
    kernels, transformer = adapter.native_kernels, adapter.native_transformer
    original = adapter.ulysses_a2a_quant.start_exchange
    resolve = kernels.get_ep_exchange
    assert resolve(1) is original
    extension = resolve(3)
    with adapter.activate():
        assert adapter.ulysses_a2a_quant.start_exchange is original
        assert kernels.get_ep_exchange(1).__wrapped__ is original
        assert transformer.get_ep_exchange(2) is kernels.get_ep_exchange(1)
        assert kernels.get_ep_exchange(3) is extension
    assert transformer.get_ep_exchange is kernels.get_ep_exchange is resolve
    assert resolve(1) is resolve(2) is original
    assert resolve.cache_info().misses == 3


def test_legacy_inline_exchange_and_inherited_groups_restore_on_error(adapter):
    del (
        adapter.native_kernels.get_ep_exchange,
        adapter.native_transformer.get_ep_exchange,
    )
    runner = adapter.runner.Magi2Runner
    del runner.create_input_info
    original = adapter.ulysses_a2a_quant.start_exchange
    with pytest.raises(ArithmeticError):
        with adapter.activate():
            assert adapter.ulysses_a2a_quant.start_exchange.__wrapped__ is original
            assert "_init_parallel_groups" in vars(runner)
            with pytest.raises(RuntimeError, match="already active"):
                with adapter.activate():
                    pytest.fail("nested activation")
            raise ArithmeticError
    assert "_init_parallel_groups" not in vars(runner)
    assert adapter.ulysses_a2a_quant.start_exchange is original
    with adapter.activate():
        assert adapter.runner.Magi2Model is adapter.FlagOSMagiModel


def test_install_failure_rolls_back_and_unlocks(adapter):
    class RejectModel(SimpleNamespace):
        def __setattr__(self, name, value):
            if name == "Magi2Model" and value is adapter.FlagOSMagiModel:
                raise RuntimeError("model is read only")
            super().__setattr__(name, value)

    runner, native_load = adapter.runner, adapter.conf.load_config
    adapter.runner = RejectModel(**vars(runner))
    with pytest.raises(RuntimeError, match="read only"):
        with adapter.activate():
            pytest.fail("installation should fail")
    assert adapter.conf.load_config is native_load
    assert adapter.runner.Magi2OfficialSequence is runner.Magi2OfficialSequence
    assert "_init_parallel_groups" not in vars(runner.Magi2Runner)
    adapter.runner = runner
    with adapter.activate():
        assert adapter.conf.load_config is not native_load


@pytest.mark.parametrize("fail", [False, True])
def test_flagcx_owns_actual_contiguous_send_until_wait(adapter, monkeypatch, fail):
    calls = []

    def submit(send, group, scheme, *, target, gate):
        calls.append(weakref.ref(send))

        def finish():
            assert calls[-1]() is not None
            if fail:
                raise RuntimeError("wait failed")
            return target

        return finish

    start = adapter.retain_flagcx_send(submit)
    x = torch.randn(2, 3).t()
    monkeypatch.setattr(adapter.dist, "get_backend", lambda group: "undefined")
    monkeypatch.setattr(
        adapter.dist, "get_backend_config", lambda group: "cpu:gloo,cuda:flagcx"
    )
    wait = start(x, object(), None, target=x)
    assert calls[0]() is not x and calls[0]().is_contiguous()
    if fail:
        with pytest.raises(RuntimeError, match="wait failed"):
            wait()
    else:
        assert wait() is x
    assert len(calls) == 1 and calls[0]() is None
    start(x, object(), "fp8")
    monkeypatch.setattr(adapter.dist, "get_backend", lambda group: "nccl")
    start(x, object(), None)
    assert calls[1]() is calls[2]() is x


def test_musa_dispatch_visible_after_load_only_and_scoped(adapter):
    adapter.AI_DEVICE = "musa"
    kernels, transformer = adapter.native_kernels, adapter.native_transformer
    original = kernels.mix_residual_streams
    policy = {"full_attention": {"order": ["flagomni"]}}
    with adapter.activate() as state:
        assert kernels.mix_residual_streams() == {}
        config = adapter.conf.load_config(
            dict(fl_dispatch=policy, magi2_musa_moe_backend="native")
        )
        assert config["fl_dispatch"] == state["fl_dispatch"] == policy
        assert state["musa_moe_backend"] == "native"
        assert kernels.mix_residual_streams(inplace=True) is state["fl_dispatch"]
        assert transformer.magi2_v2_mhc_pre_norm_fused_op() is state["fl_dispatch"]
        assert transformer.magi2_mh_moe_ranked_op() is state
        assert transformer.get_gate_bf16x3 is kernels.magi2_split_bf16x3
        for invalid in (
            dict(magi2_musa_moe_backend="bogus"),
            dict(fl_dispatch={"missing": {}}),
        ):
            with pytest.raises(ValueError):
                adapter.conf.load_config(
                    dict(parallel={"context_p_size": 2}, **invalid)
                )
            assert state["cp"] == 1 and kernels.mix_residual_streams() == policy
        adapter.conf.load_config({})
        assert kernels.mix_residual_streams() == {}
    assert transformer.mix_residual_streams is kernels.mix_residual_streams is original
    adapter.AI_DEVICE = "cuda"
    with adapter.activate():
        assert transformer.mix_residual_streams is original


def test_context_topology_sequence_and_request_guards(adapter, monkeypatch):
    parallel = dict(seq_p_size=8, context_p_size=2, ep_size=16)
    runner = adapter.runner.Magi2Runner()
    monkeypatch.setattr(adapter.dist, "get_world_size", lambda: 16)
    monkeypatch.setattr(adapter.dist, "get_rank", lambda: 9)
    progressive = dict(progressive_resolution=True)
    with adapter.activate():
        runner.config = adapter.conf.load_config({})
        assert runner._init_parallel_groups() == "native groups"
        assert adapter.parallel.init_parallel(runner.config) == "native"
        assert runner.create_input_info(progressive).progressive_resolution
        with pytest.raises(ValueError, match="progressive_resolution"):
            adapter.conf.load_config(
                dict(parallel=parallel, request_defaults=progressive)
            )
        runner.config = adapter.conf.load_config(dict(parallel=parallel))
        assert runner.config["effective_ep"] == 16
        seq = adapter.runner.Magi2OfficialSequence(sp_rank=1, sp_size=8)
        assert seq == dict(sp_size=16, sp_rank=9)
        with pytest.raises(ValueError, match="progressive_resolution"):
            runner.create_input_info(progressive)
        runner.create_input_info({})
        monkeypatch.setattr(adapter.dist, "is_initialized", lambda: True)
        with pytest.raises(RuntimeError, match="before distributed"):
            adapter.conf.load_config(dict(parallel=parallel))


@pytest.mark.parametrize("failure", ["missing", "load", "bind", "after_bind", None])
def test_checkpoint_ownership_and_cleanup(adapter, monkeypatch, failure):
    events = []

    class Slots:
        def __init__(self, policy):
            self.policy, self.host, self.slots = policy, [], []

        def capture(self, idx, block, *, expected_keys):
            assert expected_keys == {"proj"} and idx == 0
            events.append("capture")

        def bind(self, device, runtime, *, expected_count):
            assert expected_count == 1
            if failure == "bind":
                raise RuntimeError("bind")

        def close(self):
            events.append("slots closed")

    def units(**kwargs):
        try:
            assert kwargs["pin_cpu"] and kwargs["device"].type == "cpu"
            yield "pre_adapter", {}
            yield "blocks.0", {} if failure == "missing" else {"proj": torch.ones(1)}
            yield "post_adapter", {}
        finally:
            events.append("reader closed")

    def load(model):
        model.config = dict(magi2_selective_offload=True)
        model.arch_config = SimpleNamespace(num_layers=1)
        model.shard = SimpleNamespace(ep_size=16)
        model.cpu_offload = model.adapters_on_device = True
        model.offload_granularity, model._loader_mode = "block", "official"
        model.resident_block_indices = frozenset([0])
        model.cpu_offload_block_contiguous = False
        model.param_dtype, model.device = torch.bfloat16, torch.device("cpu")
        model.lora_path, model.model_path = None, "checkpoint"
        model.pre_weight = model.post_weight = SimpleNamespace(load=lambda unit: None)
        model.transformer_weights = SimpleNamespace(blocks=[model.pre_weight])
        model._load_from_checkpoint_streaming()
        if failure == "load":
            raise RuntimeError("load")
        model.transformer_infer = object.__new__(adapter.FlagOSMagiOffloadInfer)
        model._init_offload_manager()
        if failure == "after_bind":
            raise RuntimeError("after_bind")

    monkeypatch.setattr(adapter, "ProjectionSlots", Slots)
    monkeypatch.setattr(
        adapter, "projection_leaves", lambda b, p: [SimpleNamespace(weight_name="proj")]
    )
    adapter.base_model.stream_magi2_units = units
    adapter.base_model.expand_modality_weights = lambda block, unit: None
    model = object.__new__(adapter.FlagOSMagiModel)
    if failure is None:
        model.__init__(load)
        assert model.transformer_infer.projection_slots is model.projection_slots
        assert events == ["capture", "reader closed"]
        model.close()
    else:
        error = ValueError if failure == "missing" else RuntimeError
        with pytest.raises(error, match="Missing" if failure == "missing" else failure):
            model.__init__(load)
    assert events[-2:] == ["reader closed", "slots closed"]
    assert events.count("slots closed") == 1 and model.closed
    if model.transformer_infer is not None:
        assert model.transformer_infer.closed


def test_native_offload_close_runs_when_drain_fails(adapter):
    infer = object.__new__(adapter.FlagOSMagiOffloadInfer)

    def fail():
        raise RuntimeError("drain")

    infer.projection_slots = SimpleNamespace(close=fail)
    with pytest.raises(RuntimeError, match="drain"):
        infer.close()
    assert infer.closed


def test_mesh_rank_check_precedes_publishing_config(adapter, monkeypatch):
    mesh = SimpleNamespace(get_group=lambda name: name)
    ranks = {None: 9, "context_p": 1, "seq_p": 4}
    events = []

    def init_mesh(device, shape, mesh_dim_names):
        assert shape == (2, 8) and mesh_dim_names == ("context_p", "seq_p")
        return mesh

    monkeypatch.setitem(
        sys.modules,
        "torch.distributed.tensor.device_mesh",
        SimpleNamespace(init_device_mesh=init_mesh),
    )
    monkeypatch.setattr(adapter.dist, "get_world_size", lambda: 16)
    monkeypatch.setattr(adapter.dist, "get_rank", lambda group=None: ranks[group])
    monkeypatch.setattr(adapter.dist, "get_backend", lambda: "flagcx")
    monkeypatch.setattr(
        adapter.dist, "all_reduce", lambda value: events.append("warmup")
    )
    monkeypatch.setattr(adapter.dist, "group", SimpleNamespace(WORLD=object()))
    config = dict(model_cls="magi2", parallel=dict(seq_p_size=8, context_p_size=2))
    with adapter.activate():
        with pytest.raises(RuntimeError, match="ordering"):
            adapter.parallel.init_parallel(config)
        assert "device_mesh" not in config and not events
        ranks["seq_p"] = 1
        adapter.parallel.init_parallel(config)
        assert config["device_mesh"] is mesh and events == ["warmup"]
        runner = adapter.runner.Magi2Runner()
        runner.config, runner.global_rank = config, 9
        runner._init_parallel_groups()
        assert (
            runner.sp_group == "seq_p" and runner.ep_group is adapter.dist.group.WORLD
        )
        assert runner.cfg_group is None and runner.cfg_p_size == 1
