# SPDX-License-Identifier: Apache-2.0
"""Scoped official MAGI-2 runner overrides; the native project stays immutable."""
from contextlib import contextmanager
from functools import wraps
import torch
import torch.distributed as dist
from loguru import logger
from lightx2v_fl.models._patches import ScopedPatches
from lightx2v_platform.base.global_var import AI_DEVICE
from .vendor_compat import musa_vendor_imports

with musa_vendor_imports(AI_DEVICE):
    from lightx2v.models.runners.magi2 import config as conf
    from lightx2v.models.runners.magi2 import magi2_runner as runner
    from lightx2v.models.networks.magi2.model import Magi2Model
    from lightx2v.models.networks.magi2 import base_model
    from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer
    from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
    from lightx2v.common.ops.attn import ulysses_a2a_quant
    from lightx2v.utils import parallel
    from .attention import FullAttentionMixin
    from .projection_slots import ProjectionSlots, projection_leaves, PROJECTION_OFFLOAD_POLICIES
    from .moe import selected_ranked_moe
    from .mhc import musa_mhc_pre_norm, musa_chunked_mix
    from lightx2v.models.networks.magi2 import kernels as native_kernels
    from lightx2v.models.networks.magi2.infer import transformer_infer as native_transformer


def topology(config):
    p = config.get("parallel") or {}
    sp, cp = int(p.get("seq_p_size", 1)), int(p.get("context_p_size", 1))
    ep = int(p.get("ep_size", sp * cp))
    if sp < 1 or cp < 1 or ep < 1:
        raise ValueError("Invalid MAGI-2 topology")
    if cp > 1:
        if any(int(p.get(key, 1)) != 1 for key in ("tensor_p_size", "cfg_p_size", "pp_size")):
            raise ValueError("Context-parallel MAGI-2 does not use TP, CFG, PP")
        if ep != sp * cp or config.get("attn_type", "flash_attn3") != "flash_attn3":
            raise ValueError("This MAGI-2 CP implementation requires full attention and EP across the token domain")
        if any(p.get(key) for key in ("seq_p_quant_scheme", "ep_quant_scheme", "sp_head_chunk")):
            raise ValueError("MAGI-2 CP requires unquantized contiguous exchanges")
    return sp, cp, ep


def retain_flagcx_send(original):
    @wraps(original)
    def start(send, group, scheme, *, target=None, gate=None):
        if scheme or "flagcx" not in str(dist.get_backend(group)).lower():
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


class FlagOSMagiInfer(FullAttentionMixin, Magi2TransformerInfer):
    pass


class FlagOSMagiOffloadInfer(FullAttentionMixin, Magi2OffloadTransformerInfer):
    projection_slots = None

    def infer_with_blocks_offload(self, block_weights, pre_infer_out):
        if self.projection_slots is None:
            return super().infer_with_blocks_offload(block_weights, pre_infer_out)
        return self.projection_slots.forward(self, block_weights.blocks, pre_infer_out.streams,
                                            self._block_args(pre_infer_out))

    def close(self):
        if self.projection_slots is not None:
            self.projection_slots.close()
        super().close()


class FlagOSMagiModel(Magi2Model):
    def _init_infer_class(self):
        super()._init_infer_class()
        self.transformer_infer_class = FlagOSMagiOffloadInfer if self.cpu_offload else FlagOSMagiInfer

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
                raise ValueError("Extended MAGI-2 projection offload requires magi2_selective_offload")
            return super()._load_from_checkpoint_streaming()
        n_layers = self.arch_config.num_layers
        if (self.shard.ep_size != 16 or n_layers <= 0 or
            len(self.transformer_weights.blocks) != n_layers or
            not self.cpu_offload or self.offload_granularity != "block" or
            self.resident_block_indices != frozenset(range(n_layers)) or not self.adapters_on_device or
            self.cpu_offload_block_contiguous or self.param_dtype != torch.bfloat16 or
            self.lora_path or self.config.get("dit_quantized") or
            self.config.get("magi2_slot_graph") or self.config.get("use_cuda_graph")):
            raise ValueError("Selective projections require official BF16 EP16, all nominally resident blocks, no graph or LoRA")
        self.projection_slots = ProjectionSlots(policy)
        for name, unit in base_model.stream_magi2_units(
            checkpoint_dir=self.model_path, mode=self._loader_mode, arch_config=self.arch_config,
            shard=self.shard, param_dtype=self.param_dtype, device=torch.device("cpu"),
            resident_block_indices=None, adapters_on_device=None, pin_cpu=True,
            max_workers=int(self.config.get("load_workers", 8)),
        ):
            if name.startswith("blocks."):
                idx = int(name.split(".", 1)[1])
                block = self.transformer_weights.blocks[idx]
                base_model.expand_modality_weights(block, unit)
                selected = {mm.weight_name for mm in projection_leaves(block, policy)}
                if not selected <= unit.keys():
                    raise ValueError(f"Missing selected projection keys {selected - unit.keys()}")
                for key in unit:
                    if key not in selected:
                        unit[key] = unit[key].to(self.device)
                block.load(unit)
                self.projection_slots.capture(idx, block, expected_keys=selected)
            else:
                if name not in ("pre_adapter", "post_adapter"):
                    raise ValueError(f"Unexpected checkpoint unit {name}")
                for key in unit:
                    unit[key] = unit[key].to(self.device)
                (self.pre_weight if name == "pre_adapter" else self.post_weight).load(unit)
            del unit

    def _init_offload_manager(self):
        super()._init_offload_manager()
        slots = getattr(self, "projection_slots", None)
        if slots is not None:
            slots.bind(self.device, getattr(torch, self.device.type),
                       expected_count=self.arch_config.num_layers)
            self.transformer_infer.projection_slots = slots
            logger.info("[flagos-magi2] selective_offload: policy={}, {} layers, {} pinned bytes, {} staging bytes",
                        slots.policy, len(slots.host), sum(x.numel() * x.element_size() for x in slots.host),
                        sum(x.numel() * x.element_size() for x in slots.slots))


@contextmanager
def activate():
    """Activate only for the official model, restore on normal/error exit."""
    patches = ScopedPatches()
    state = {"cp": 1}
    native_ep, native_load = conf.configure_expert_parallelism, conf.load_config
    native_parallel = parallel.init_parallel
    native_groups = runner.Magi2Runner._init_parallel_groups
    native_sequence = runner.Magi2OfficialSequence

    def configure_ep(config, sp, heads):
        cp = topology(config)[1]
        return native_ep(config, sp * cp, heads)

    def load_config(deployment_config):
        sp, cp, ep = topology(deployment_config)
        if cp > 1 and dist.is_initialized():
            raise RuntimeError("MAGI-2 CP config must be loaded before distributed initialization")
        config = native_load(deployment_config)
        state["cp"] = cp
        backend = config.get("magi2_musa_moe_backend", "mate_grouped")
        if backend not in ("mate_grouped", "flagtree", "native"):
            raise ValueError(f"Unsupported MAGI-2 MUSA MoE backend {backend}")
        state["musa_moe_backend"] = backend
        return config

    def init_parallel(config):
        if config.get("model_cls") != "magi2":
            raise ValueError("The MAGI-2 plugin entry point accepts only official magi2")
        sp, cp, ep = topology(config)
        if cp == 1:
            return native_parallel(config)
        if dist.get_world_size() != cp * sp:
            raise ValueError(f"Expected {cp * sp} ranks for MAGI-2 CP")
        from torch.distributed.tensor.device_mesh import init_device_mesh
        mesh = init_device_mesh(AI_DEVICE, (cp, sp), mesh_dim_names=("context_p", "seq_p"))
        config.update(device_mesh=mesh, seq_parallel=True, context_parallel=True, cfg_parallel=False,
                      tensor_parallel=False, pipefusion_parallel=False)
        rank = dist.get_rank()
        if dist.get_rank(mesh.get_group("seq_p")) != rank % sp or dist.get_rank(mesh.get_group("context_p")) != rank // sp:
            raise RuntimeError("Unexpected CP/SP rank ordering")
        dist.all_reduce(torch.ones(1, device=AI_DEVICE))

    def init_groups(self):
        sp, cp, ep = topology(self.config)
        if cp == 1:
            return native_groups(self)
        self.sp_group = self.config["device_mesh"].get_group("seq_p")
        self.cfg_group, self.cfg_rank, self.cfg_p_size = None, 0, 1
        self.ep_group = dist.group.WORLD
        logger.info("[flagos-magi2] rank={} sp={} cp={} ep={} backend={}", self.global_rank, sp, cp, ep,
                    dist.get_backend())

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
    patches.add(ulysses_a2a_quant, "start_exchange", retain_flagcx_send(ulysses_a2a_quant.start_exchange))
    if AI_DEVICE in ("musa", "privateuseone"):
        # The existing exact split is portable; only the upstream cached
        # wrapper unconditionally probes CUDA graph capture. Avoid that
        # CUDA-only probe on MUSA, without inventing a gate or changing math.
        split = native_kernels.magi2_split_bf16x3
        patches.add(native_kernels, "get_gate_bf16x3", split)
        patches.add(native_transformer, "get_gate_bf16x3", split)
        patches.add(native_kernels, "magi2_v2_mhc_pre_norm_fused_op", musa_mhc_pre_norm)
        patches.add(native_transformer, "magi2_v2_mhc_pre_norm_fused_op", musa_mhc_pre_norm)
        mix = musa_chunked_mix(native_kernels.mix_residual_streams)
        patches.add(native_kernels, "mix_residual_streams", mix)
        patches.add(native_transformer, "mix_residual_streams", mix)
        replacement = selected_ranked_moe(native_kernels.magi2_mh_moe_ranked_op, state)
        patches.add(native_kernels, "magi2_mh_moe_ranked_op", replacement)
        patches.add(native_transformer, "magi2_mh_moe_ranked_op", replacement)
    with musa_vendor_imports(AI_DEVICE):
        patches.install()
        try:
            yield state
        finally:
            patches.restore()
