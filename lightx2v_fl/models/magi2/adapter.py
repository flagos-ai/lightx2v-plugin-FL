# SPDX-License-Identifier: Apache-2.0
"""Scoped official MAGI-2 runner overrides. The native project stays immutable."""

from collections.abc import Mapping
from contextlib import closing, contextmanager
from functools import partial, wraps
from threading import Lock

import torch
import torch.distributed as dist

# Device registration must precede the host's model and operator imports.
from lightx2v_platform.base.global_var import AI_DEVICE
from loguru import logger

# isort: split
from lightx2v.common.ops.attn import ulysses_a2a_quant
from lightx2v.models.networks.magi2 import base_model
from lightx2v.models.networks.magi2 import kernels as native_kernels
from lightx2v.models.networks.magi2.infer import transformer_infer as native_transformer
from lightx2v.models.networks.magi2.infer.offload.transformer_infer import (
    Magi2OffloadTransformerInfer,
)
from lightx2v.models.networks.magi2.model import Magi2Model
from lightx2v.models.runners.magi2 import config as conf
from lightx2v.models.runners.magi2 import magi2_runner as runner
from lightx2v.utils import parallel

from lightx2v_fl.dispatch import resolve_policy
from lightx2v_fl.models._patches import ScopedPatches

from .attention import FullAttentionMixin
from .mhc import musa_mhc_pre_norm, musa_mhc_residual_mix
from .moe import selected_ranked_moe
from .projection_slots import (
    PROJECTION_OFFLOAD_POLICIES,
    ProjectionSlots,
    projection_leaves,
)

_activation_lock = Lock()


def _check_progressive(cp, progressive):
    # The host broadcasts refinement latents from global rank 0 on each SP
    # group. Only the first CP shard contains that rank.
    if cp > 1 and progressive:
        raise ValueError("MAGI-2 CP does not support progressive_resolution")


def topology(config):
    p = config.get("parallel") or {}
    sp, cp = int(p.get("seq_p_size", 1)), int(p.get("context_p_size", 1))
    ep = int(p.get("ep_size", sp * cp))
    if sp < 1 or cp < 1 or ep < 1:
        raise ValueError("Invalid MAGI-2 topology")
    if cp > 1:
        _check_progressive(
            cp, (config.get("request_defaults") or {}).get("progressive_resolution")
        )
        if any(
            int(p.get(key, 1)) != 1
            for key in ("tensor_p_size", "cfg_p_size", "pp_size")
        ):
            raise ValueError("Context-parallel MAGI-2 does not use TP, CFG, PP")
        if ep != sp * cp or config.get("attn_type", "flash_attn3") != "flash_attn3":
            raise ValueError(
                "This MAGI-2 CP implementation requires full attention and EP across the token domain"
            )
        if any(
            p.get(key)
            for key in ("seq_p_quant_scheme", "ep_quant_scheme", "sp_head_chunk")
        ):
            raise ValueError("MAGI-2 CP requires unquantized contiguous exchanges")
    return sp, cp, ep


def _uses_flagcx(group):
    backend = str(dist.get_backend(group)).lower()
    if backend == "undefined" and hasattr(dist, "get_backend_config"):
        backend = str(dist.get_backend_config(group)).lower()
    return "flagcx" in backend


def retain_flagcx_send(original):
    """Keep the actual contiguous send buffer alive through async completion."""

    @wraps(original)
    def start(send, group, scheme, *, target=None, gate=None):
        if scheme or not _uses_flagcx(group):
            return original(send, group, scheme, target=target, gate=gate)
        storage = send.contiguous()
        finish = original(storage, group, scheme, target=target, gate=gate)

        def wait():
            nonlocal storage
            try:
                return finish()
            finally:
                storage = None

        return wait

    return start


def _stage_exchange(patches):
    original = ulysses_a2a_quant.start_exchange
    retained = retain_flagcx_send(original)
    if not hasattr(native_kernels, "get_ep_exchange"):
        # Older hosts import start_exchange directly inside the EP operation.
        patches.add(ulysses_a2a_quant, "start_exchange", retained)
        return

    # Newer hosts cache the resolved function, not just the process group.
    # Adapt both call sites after resolution so warm and cold groups behave
    # alike. The host cache never stores a plugin wrapper or loses an extension.
    resolve = native_kernels.get_ep_exchange

    @wraps(resolve)
    def get_ep_exchange(group_key):
        exchange = resolve(group_key)
        return retained if exchange is original else exchange

    patches.add(native_kernels, "get_ep_exchange", get_ep_exchange)
    if hasattr(native_transformer, "get_ep_exchange"):
        if native_transformer.get_ep_exchange is not resolve:
            raise RuntimeError("MAGI-2 EP exchange aliases disagree")
        patches.add(native_transformer, "get_ep_exchange", get_ep_exchange)


class FlagOSMagiInfer(FullAttentionMixin, native_transformer.Magi2TransformerInfer):
    pass


class FlagOSMagiOffloadInfer(FullAttentionMixin, Magi2OffloadTransformerInfer):
    projection_slots = None

    def infer_with_blocks_offload(self, block_weights, pre_infer_out):
        if self.projection_slots is None:
            return super().infer_with_blocks_offload(block_weights, pre_infer_out)
        return self.projection_slots.forward(
            self,
            block_weights.blocks,
            pre_infer_out.streams,
            self._block_args(pre_infer_out),
        )

    def close(self):
        try:
            if self.projection_slots is not None:
                self.projection_slots.close()
        finally:
            super().close()


class FlagOSMagiModel(Magi2Model):
    projection_slots = None

    @wraps(Magi2Model.__init__)
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A constructor failure leaves no model for the runner to close.
            # Until bind succeeds the model alone owns the captured slots.
            if self.projection_slots is not None:
                try:
                    self.close()
                except BaseException:
                    logger.exception("Failed to clean up MAGI-2 model initialization")
            raise

    def close(self):
        try:
            infer = getattr(self, "transformer_infer", None)
            slots = self.projection_slots
            if (
                slots is not None
                and getattr(infer, "projection_slots", None) is not slots
            ):
                slots.close()
        finally:
            super().close()

    def _init_infer_class(self):
        super()._init_infer_class()
        self.transformer_infer_class = (
            FlagOSMagiOffloadInfer if self.cpu_offload else FlagOSMagiInfer
        )

    def _init_infer(self):
        super()._init_infer()
        _, cp, _ = topology(self.config)
        if cp > 1:
            self.post_infer.sp_group = dist.group.WORLD

    def _load_from_checkpoint_streaming(self):
        policy = self.config.get("magi2_projection_offload_policy", "base")
        if policy not in PROJECTION_OFFLOAD_POLICIES:
            raise ValueError(f"Unknown MAGI-2 projection offload policy: {policy!r}")
        if not self.config.get("magi2_selective_offload", False):
            if policy != "base":
                raise ValueError(
                    "Extended MAGI-2 projection offload requires magi2_selective_offload"
                )
            return super()._load_from_checkpoint_streaming()
        n_layers = self.arch_config.num_layers
        if (
            self.shard.ep_size != 16
            or n_layers <= 0
            or len(self.transformer_weights.blocks) != n_layers
            or not self.cpu_offload
            or self.offload_granularity != "block"
            or self.resident_block_indices != frozenset(range(n_layers))
            or not self.adapters_on_device
            or self.cpu_offload_block_contiguous
            or self.param_dtype != torch.bfloat16
            or self.lora_path
            or self.config.get("dit_quantized")
            or self.config.get("magi2_slot_graph")
            or self.config.get("use_cuda_graph")
        ):
            raise ValueError(
                "Selective projections require official BF16 EP16, all nominally resident blocks, no graph or LoRA"
            )
        self.projection_slots = ProjectionSlots(policy)
        units = base_model.stream_magi2_units(
            checkpoint_dir=self.model_path,
            mode=self._loader_mode,
            arch_config=self.arch_config,
            shard=self.shard,
            param_dtype=self.param_dtype,
            device=torch.device("cpu"),
            resident_block_indices=None,
            adapters_on_device=None,
            pin_cpu=True,
            max_workers=int(self.config.get("load_workers", 8)),
        )
        # Closing the generator also releases its reader pool if load() fails.
        expected = iter(
            ["pre_adapter", *(f"blocks.{i}" for i in range(n_layers)), "post_adapter"]
        )
        with closing(units):
            for name, unit in units:
                required = next(expected, None)
                if required != name:
                    raise ValueError(f"Expected checkpoint unit {required}, got {name}")
                if name.startswith("blocks."):
                    self._load_projection_block(int(name.split(".", 1)[1]), unit)
                else:
                    for key in unit:
                        unit[key] = unit[key].to(self.device)
                    (
                        self.pre_weight if name == "pre_adapter" else self.post_weight
                    ).load(unit)
                del unit
        missing = next(expected, None)
        if missing is not None:
            raise ValueError(f"Missing checkpoint unit {missing}")

    def _load_projection_block(self, idx, unit):
        block = self.transformer_weights.blocks[idx]
        base_model.expand_modality_weights(block, unit)
        selected = {
            mm.weight_name
            for mm in projection_leaves(block, self.projection_slots.policy)
        }
        if not selected <= unit.keys():
            raise ValueError(
                f"Missing selected projection keys {selected - unit.keys()}"
            )
        for key in unit:
            if key not in selected:
                unit[key] = unit[key].to(self.device)
        block.load(unit)
        self.projection_slots.capture(idx, block, expected_keys=selected)

    def _init_offload_manager(self):
        super()._init_offload_manager()
        slots = self.projection_slots
        if slots is not None:
            slots.bind(
                self.device,
                getattr(torch, self.device.type),
                expected_count=self.arch_config.num_layers,
            )
            self.transformer_infer.projection_slots = slots
            logger.info(
                "[flagos-magi2] selective_offload: policy={}, {} layers, {} pinned bytes, {} staging bytes",
                slots.policy,
                len(slots.host),
                sum(x.numel() * x.element_size() for x in slots.host),
                sum(x.numel() * x.element_size() for x in slots.slots),
            )


def _stage_runner(patches, state):
    native_ep, native_load = conf.configure_expert_parallelism, conf.load_config
    native_parallel = parallel.init_parallel
    native_groups = runner.Magi2Runner._init_parallel_groups
    native_sequence = runner.Magi2OfficialSequence

    def configure_ep(config, seq_p_size, moe_num_heads):
        cp = topology(config)[1]
        return native_ep(config, seq_p_size * cp, moe_num_heads)

    def load_config(deployment_config):
        _, cp, _ = topology(deployment_config)
        if cp > 1 and dist.is_initialized():
            raise RuntimeError(
                "MAGI-2 CP config must be loaded before distributed initialization"
            )
        config = native_load(deployment_config)
        backend = config.get("magi2_musa_moe_backend", "mate_grouped")
        if backend not in ("mate_grouped", "flagtree", "native"):
            raise ValueError(f"Unsupported MAGI-2 MUSA MoE backend {backend}")
        overrides = config.get("fl_dispatch", {})
        if not isinstance(overrides, Mapping):
            raise TypeError("fl_dispatch must map operator names to policies")
        for op in overrides:
            resolve_policy(op, config=config)
        # The mHC partials are staged before the CLI loads its configuration.
        # Publish only validated policies, retaining their shared mapping.
        overrides = dict(overrides)
        state["fl_dispatch"].clear()
        state["fl_dispatch"].update(overrides)
        state.update(cp=cp, musa_moe_backend=backend)
        return config

    def init_parallel(config):
        if config.get("model_cls") != "magi2":
            raise ValueError(
                "The MAGI-2 plugin entry point accepts only official magi2"
            )
        sp, cp, _ = topology(config)
        if cp == 1:
            return native_parallel(config)
        if dist.get_world_size() != cp * sp:
            raise ValueError(f"Expected {cp * sp} ranks for MAGI-2 CP")
        from torch.distributed.tensor.device_mesh import init_device_mesh

        mesh = init_device_mesh(
            AI_DEVICE, (cp, sp), mesh_dim_names=("context_p", "seq_p")
        )
        rank = dist.get_rank()
        if (
            dist.get_rank(mesh.get_group("seq_p")) != rank % sp
            or dist.get_rank(mesh.get_group("context_p")) != rank // sp
        ):
            raise RuntimeError("Unexpected CP/SP rank ordering")
        dist.all_reduce(torch.ones(1, device=AI_DEVICE))
        config.update(
            device_mesh=mesh,
            seq_parallel=True,
            context_parallel=True,
            cfg_parallel=False,
            tensor_parallel=False,
            pipefusion_parallel=False,
        )

    def init_groups(self):
        sp, cp, ep = topology(self.config)
        if cp == 1:
            return native_groups(self)
        self.sp_group = self.config["device_mesh"].get_group("seq_p")
        self.cfg_group, self.cfg_rank, self.cfg_p_size = None, 0, 1
        self.ep_group = dist.group.WORLD
        logger.info(
            "[flagos-magi2] rank={} sp={} cp={} ep={} backend={}",
            self.global_rank,
            sp,
            cp,
            ep,
            dist.get_backend(),
        )

    def sequence(*args, **kwargs):
        if state["cp"] > 1:
            kwargs.update(sp_size=dist.get_world_size(), sp_rank=dist.get_rank())
        return native_sequence(*args, **kwargs)

    patches.add(conf, "configure_expert_parallelism", configure_ep)
    patches.add(conf, "load_config", load_config)
    patches.add(parallel, "init_parallel", init_parallel)
    patches.add(runner.Magi2Runner, "_init_parallel_groups", init_groups)
    patches.add(runner, "Magi2OfficialSequence", sequence)
    patches.add(runner, "Magi2Model", FlagOSMagiModel)

    native_input = getattr(runner.Magi2Runner, "create_input_info", None)
    if native_input is not None:

        @wraps(native_input)
        def create_input_info(self, request_data):
            info = native_input(self, request_data)
            _check_progressive(
                state["cp"], getattr(info, "progressive_resolution", False)
            )
            return info

        patches.add(runner.Magi2Runner, "create_input_info", create_input_info)


def _stage_musa(patches, state):
    # Use the host's exact split without its CUDA-only graph capture probe.
    replacements = {
        "get_gate_bf16x3": native_kernels.magi2_split_bf16x3,
        "magi2_v2_mhc_pre_norm_fused_op": partial(
            musa_mhc_pre_norm, dispatch_config=state["fl_dispatch"]
        ),
        "mix_residual_streams": partial(
            musa_mhc_residual_mix, dispatch_config=state["fl_dispatch"]
        ),
        "magi2_mh_moe_ranked_op": selected_ranked_moe(
            native_kernels.magi2_mh_moe_ranked_op, state
        ),
    }
    for name, replacement in replacements.items():
        patches.add(native_kernels, name, replacement)
        patches.add(native_transformer, name, replacement)


@contextmanager
def activate():
    """Scope host aliases to one official-model invocation in this process."""
    if not _activation_lock.acquire(blocking=False):
        raise RuntimeError("MAGI-2 plugin activation is already active")
    try:
        patches = ScopedPatches()
        state = {"cp": 1, "fl_dispatch": {}}
        _stage_runner(patches, state)
        _stage_exchange(patches)
        if AI_DEVICE in ("musa", "privateuseone"):
            _stage_musa(patches, state)
        patches.install()
        try:
            yield state
        finally:
            patches.restore()
    finally:
        _activation_lock.release()
