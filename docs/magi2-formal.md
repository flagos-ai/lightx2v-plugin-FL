# Official MAGI-2 on two nodes

This example targets the unquantized BF16 [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2)
checkpoint on **two nodes with eight H100 GPUs each**. It uses 16 denoising
steps, seed 42, 720p at 16:9, 25 fps for 10 seconds, Wan decoding and
44.1 kHz stereo audio. The Dev and Preview checkpoints are outside this profile.

## Install on both nodes

Use identical, isolated accelerator environments with the LightX2V runtime
dependencies, FlagGems and media codecs already installed. The pinned upstream
NVIDIA recipe requires PyTorch 2.11+ and Triton 3.6+. Install Hopper
FlashAttention 3 exposing `flash_attn_interface.flash_attn_func` with LSE
output. Install the matching FlagCX build for FlagCX collectives.

Run from the same plugin revision on both nodes. These commands pin the
[public host](https://github.com/ModelTC/LightX2V/tree/23a489cc754ba834a9c19a90fa28692e0d296101)
and [FlagOmni operators](https://github.com/flagos-ai/FlagOmni/pull/3) while
preserving the image's accelerator packages.

```bash
git clone --no-recurse-submodules --no-checkout https://github.com/ModelTC/LightX2V.git LightX2V
git -C LightX2V checkout --detach 23a489cc754ba834a9c19a90fa28692e0d296101
python -m pip install --no-deps --force-reinstall ./LightX2V \
  'flag-omni @ git+https://github.com/flagos-ai/FlagOmni.git@020ab0da5615269a207ebecfdd58965c849f30e9' .
python -m pip check
```

Follow the [upstream weight layout](https://github.com/ModelTC/LightX2V/blob/23a489cc754ba834a9c19a90fa28692e0d296101/scripts/magi2/README.md#download-weights).
Verify the same model revisions and checksums on both nodes. Under
`MODEL_ROOT`, LightX2V resolves the following components by default.

| Location | Component |
| --- | --- |
| `base/` | Official BF16 DiT shards and `audio_latent_stats.safetensors` |
| `text_encoder/` | Qwen/Qwen3.5-27B |
| `vae/Wan2.2_VAE.pth` | Wan-AI/Wan2.2-TI2V-5B video VAE |
| `ear_vae/pretrained_weight/ear_vae_44k.pyt` | earlab/EAR_VAE audio VAE |

## Launch

Allocate eight visible GPUs per node in matching local rank order. Set
`MASTER_ADDR` to node 0's reachable hostname, select the same free
`MASTER_PORT` on both nodes (default 29671) and set `NODE_RANK` to 0 or 1.
Set `MODEL_ROOT` to the directory above. Run one command per node with
identical inputs, using a fresh output filename for each run.

```bash
export NODE_RANK MASTER_ADDR MODEL_ROOT
prompt="A dog runs along a sandy beach at sunset. Waves break on the shore."
bash examples/run_magi2.sh "$MODEL_ROOT" results/beach.mp4 "$prompt"
```

For first-frame conditioning, pass the same image as the fourth argument on
both nodes. The launcher selects `i2av` for this request and `t2av` otherwise.

```bash
bash examples/run_magi2.sh "$MODEL_ROOT" results/beach-i2av.mp4 "$prompt" "$FIRST_FRAME"
```

The [launcher](../examples/run_magi2.sh) uses the plugin entry point to run
the host CLI with scoped model adapters. Direct `lightx2v.infer` uses the
host's own topology checks, which require EP to divide SP. This example
uses intra-node Ulysses SP8, inter-node CP2 and world EP16. Keep the
[example JSON](../examples/magi2_official_sp8_cp2_ep16_bf16.json) identical
across ranks, or point `CONFIG_JSON` to the same customized settings.

## Execution and memory

- **Attention** uses local queries and exchanges K/V across context peers,
  including ranks with zero live queries. The plugin retains the host's
  QK normalization, RoPE preparation and SP output gate. FlagOmni handles
  dense noncausal attention, padding and the learned sink using FP32 LSE.
  This profile excludes quantized exchanges, sparse attention, progressive resolution, CFG, TP and PP.
- **Communication** selects FlagCX when available. Check the actual process
  group backend in the startup log. Set `LIGHTX2V_FL_DISABLE_FLAGCX=1` on
  both nodes for a matched vendor CCL comparison with the same topology
  adapter and offload policy. A failed operator invocation propagates its
  error without retrying on a second backend.
- **Projection staging** requires block offload, all 40 blocks nominally
  resident, pinned CPU memory and two event-ordered device slots. Keep
  LoRA, quantization and slot/CUDA Graph capture disabled. The example
  enables compilation. Budget for the logged pinned bytes per rank times
  eight per node, plus the loader, encoders and decoders. Routed expert
  shards stay on device.
- **CUDA** keeps the host's ranked experts and mHC. The launcher sets
  `MAGI2_MOE_MAX_H_GB=0.5` by default for the host expert intermediate.
  This limit only covers that intermediate.

The `base` projection policy stages QKV, output, dense FFN and
modality-specific shared FFN projections. `shared` adds shared experts,
`splitmerge` adds split/merge projections, and `both` adds both groups.
The example uses `both` with `token_chunk_size=8192` and
`parallel.ep_chunk_size=8192`. For a smaller CUDA workspace, copy the JSON
and set `magi2_projection_offload_policy` to `base`, both chunk sizes to
2048 and `MAGI2_MOE_MAX_H_GB=0.0625` in the launch environment. Recheck
peak device memory because this moves more projections onto the GPU.

### Experimental MUSA path

MUSA requires a compatible host runtime, Triton and MATE varlen attention
with FP32 LSE. Use eager execution (`use_compile=false`) and size chunks
independently. FlagOmni provides mHC and local BF16 experts. The
`magi2_musa_moe_backend` setting selects MP31 `mate_grouped` (default),
`flagtree` or the host's `native` implementation. The two FlagOmni paths
require `magi2_reference_precision=false` and reject quantized weights.
Bias affects top-K selection only. Scores use unbiased probabilities.

The plugin schedules at most 8192 tokens per local MUSA expert tile and
splits tokens or heads until FlagOmni's estimated scratch fits 2 GiB.
A single head and token exceeding that budget fails before expert launch.
The estimate excludes input and output storage, allocator overhead and
vendor scratch. Total received tokens may exceed the tile size.

## Verify a deployment

Before serving traffic, validate operator accuracy against independent
references and inspect device traces for the selected kernels, communication
and staging overlap. Check all 16 ranks, the projection inventory and memory
peaks. Compare runs with the same samples, seeds, topology, precision,
execution mode and decoder. Report load, warmup and generation separately.
Check complete media decoding and stream metadata for each output.

```bash
ffmpeg -v error -xerror -i results/beach.mp4 -map 0:v:0 -map 0:a:0 -f null -
ffprobe -v error -count_frames -show_entries \
  stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels \
  -of json results/beach.mp4
```

The expected video has 250 frames at 1280×720. Record differences in video
and audio separately. A successful import or CLI parse alone cannot qualify
either accelerator path.
