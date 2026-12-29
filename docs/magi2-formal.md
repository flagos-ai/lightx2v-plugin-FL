# Official MAGI-2 integration

The model-specific plugin CLI delegates the request, scheduler, input encoders, checkpoint loading and output to **native LightX2V**:

```bash
PLATFORM=flagos DTYPE=BF16 python -m lightx2v_fl.models.magi2.entry \
  --model_cls magi2 --task t2av --model_path /path/to/MAGI-2 \
  --config_json /path/to/config.json --prompt "..." --save_result_path /path/to/sample.mp4
```

The original model repository remains unmodified. The integration is scoped to the official (non-preview) model and restores owned host runner/module bindings on exit. The MUSA compatibility adapter requires the documented Ulysses libdevice contract and CUDA-only L2 registration contract. It rejects unknown import or dispatch layouts; use an installed LightX2V host implementing the official MAGI-2 runner and two-stage platform-hook interfaces. The exact upstream host used for hardware validation is not a public release dependency.

## Topology and numerical contract

- Intra-node Ulysses SP and inter-node context CP have separate mesh axes. Global token owners are packed over world rank order; output velocities gather from that same order.
- Context peers keep query rows local, exchange K/V for the same attention head slice, apply full FP32 LSE and a single learned sink term. Zero-live-query ranks still participate in the collective. No quantization, sparsity, CFG, TP or PP is implicitly enabled.
- EP across the full token-parallel group is currently validated for the supported BF16 deployment. The original official router retains its unbiased probabilities and biased top-K selection.
- FlagCX unquantized asynchronous exchange retains the contiguous send tensor until the work's wait completes; NCCL/MCCL and unsupported other paths remain native.
- On MUSA the full attention provider is MATE BF16 with FP32 LSE; the MUSA BF16 expert provider defaults to existing FlagOmni MATE grouped GEMMs, using the original FP32 router and bounded static chunks. A native-provider option is for matched validation. The plugin never registers CUDA-only L2 normalization on MUSA. MUSA BF16x3 gate decomposition reuses the exact native split without querying a CUDA-only capture API. MUSA mHC pre-normalization preserves the official FP32 fallback and BF16 rounding, providing independent gate storage to satisfy Torch 2.9 custom-operator no-alias semantics. Its original FP32 projection shape remains unchanged. The portable residual mix calls the original native fallback in independent 2048-token segments, retaining its exact per-token Sinkhorn iterations and rounding while bounding scratch storage.

## Selective projection offload

The official BF16 EP16 capacity policy keeps all routed expert shards on device and stages only the selected projections (attention QKV/O, dense FFNs, modality-specific shared FFNs) from pinned host memory. The selected checkpoint keys are loaded directly on CPU using the original canonical key mapping, dtype, expert sharding and interleaving. Two device buffers are reused after the last compute consumer records a free event. The ready event protects every consumer. The per-layer BF16 weight inventory, selected key set, layout, layer count and pinned storage are checked before accepting model startup; the byte budget is derived from actual tensors. The policy is restricted to BF16 EP16 with all nominal blocks resident, no graph, quantization or LoRA. The documented byte counts are observations for the validated 40-layer model.

This configuration is independent of whether the distributed backend is FlagCX or vendor-native CCL, allowing a matched dual-machine baseline. When the official host does not support CP2, the baseline must retain the necessary topology adapter and offload policy; it must not be described as an unchanged upstream CP2 deployment.

## Correctness and release gates

1. Require actual allocated hardware and exact source/checkpoint/dependency hashes.
2. Compare full K/V context attention including ragged/padded and zero-live-query ranks with independent FP64 gold and valid backend reference.
3. Confirm EP routing, send storage lifetime, actual representative dense/MoE blocks and repeated double-buffer reuse.
4. Verify actual model path, all structurally identical layers, 16 steps, video/audio decode and SHA before claiming full model release. Report cold load, warmup, actual request latency, memory and decoder separately. Do not substitute the Dev checkpoint or a Turbo decoder for a Wan result.


## Reproducible SP8 × CP2 / EP16 launch

Use two nodes with eight devices each and matching native LightX2V, official
non-Dev MAGI-2 checkpoints, auxiliary Qwen/Wan/EAR weights, and the vendor
dependencies qualified on the selected backend. Copy
`examples/magi2_official_sp8_cp2_ep16_bf16.json` and replace all example
checkpoint paths. Set `use_compile=false` on the MUSA deployment; the
portable provider is evaluated in eager execution on that runtime.

Execute on both nodes (set NODE_RANK and MASTER_ADDR appropriately):

```bash
PLATFORM=flagos DTYPE=BF16 LIGHTX2V_FL_GLOBAL_GEMS=0 MAGI2_MOE_MAX_H_GB=0.0625 torchrun --nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8   --master_addr="$MASTER_ADDR" --master_port=29671   -m lightx2v_fl.models.magi2.entry --model_cls magi2 --task t2av   --model_path /path/to/MAGI-2 --config_json /path/to/config.json   --prompt "example prompt" --seconds 10 --resolution 720p --aspect_ratio 16:9   --fps 25 --seed 42 --save_result_path /path/to/sample.mp4
```

For the topology-matched vendor CCL reference set
`LIGHTX2V_FL_DISABLE_FLAGCX=1` and, on MUSA only,
`magi2_musa_moe_backend=native` in the configuration. Keep the same
CP/EP topology, input, decoder, precision and selective projection offload;
this is a matched reference retaining necessary topology compatibility, not
an assertion of upstream native CP support.

For the baseline BF16 EP16 80-GiB configuration above, keep the existing native
`parallel.ep_chunk_size=2048` and `MAGI2_MOE_MAX_H_GB=0.0625`
on both CUDA arms. The latter limits H100 ranked-expert intermediate rows;
MUSA uses its scoped existing FlagOmni provider workspace limit. Do not use
old default 2-GiB H100 ranked workspace at full 720p context without an
independently qualified larger capacity budget.

Use the same existing native token_chunk_size=2048 on both baseline hardware arms.
This bounds dense FFNs, video post-adapter RMSNorm/projection and native
pre-adapter temporaries without changing the task, topology, or precision.

### Selective projection workspace policy

The default `magi2_projection_offload_policy: "base"` preserves the original
24.46875 GiB/rank pinned projection selection. On the official BF16 EP16
checkpoint, optional explicit configurations `shared` (additional 2.53125
GiB/rank), `splitmerge` (6.75 GiB/rank), and `both` (9.28125 GiB/rank) move whole
structural projection components in all 36 MoE layers. The large routed experts
remain resident. The native tensor keys and layout are checked at load, and the total pinned byte inventory is measured from the loaded tensors. The same two event-ordered staging slots are reused;
the largest dense-layer allocation remains unchanged for these policies.
Only enable an extended policy together with `magi2_selective_offload` and
verify device-specific workspace and measured end-to-end behavior.

### H100 tuned deployment configuration

For the measured dual-node H100 BF16 workload, keep the topology and all
request/decoder settings above, and override these fields in the example:

```json
{
  "magi2_projection_offload_policy": "both",
  "token_chunk_size": 8192,
  "parallel": {
    "ep_chunk_size": 8192
  },
  "use_compile": true
}
```

Merge the nested `parallel` override into the existing topology object; do not
replace the object. Increase `MAGI2_MOE_MAX_H_GB` to `0.5`. The larger expert
working set is enabled by staging additional projection components in host
memory, not by moving routed expert shards off device. Recheck device memory
and output quality for other model shapes or hardware. On the measured
MUSA single-sample run, the `splitmerge` policy uses
`token_chunk_size=2048`, `parallel.ep_chunk_size=2048`,
`use_compile=false`, and `magi2_musa_moe_backend=mate_grouped`; the
H100 configuration is not a portable default for MUSA.
