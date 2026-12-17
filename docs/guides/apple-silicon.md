# Apple M2 Pro and M4 Pro

The two presets build a native arm64 CLI and shared library with Metal enabled.
Choose the preset for the machine that will run the binary. The M4 build can
use CPU instructions unavailable on M2.

## Build

Use a recent Apple Clang with support for the selected CPU, CMake 3.21 or
newer and Ninja. Only the pinned ggml submodule is required for PNG output.

```sh
git clone https://github.com/simonxluo/stable-diffusion.cpp.git
cd stable-diffusion.cpp
git submodule update --init ggml
chip=m4-pro  # use m2-pro on M2 Pro
cmake --preset "$chip"
cmake --build --preset "$chip" --parallel 6
cli="./build-$chip/bin/sd-cli"
```

Keep the CLI and its shared library together. These presets target the CLI.
See [build options](../build.md) for other backends and optional image codecs.

## Try the same image with both Metal paths

Set `model` to the local [SDXS-512 DreamShaper checkpoint](https://huggingface.co/akleine/sdxs-512/blob/17ef024d73ebee1db9b0643f9c90454dae6c5772/sdxs.safetensors).
The one-step settings below are specific to [SDXS](../models/distilled_sd.md).

```sh
model=./models/sdxs.safetensors
out=$(mktemp -d)
render_sdxs() {
    /usr/bin/time -p "$cli" -m "$model" \
        -p "A red fox in the snow, golden afternoon light" \
        --steps 1 --cfg-scale 1 --sampling-method euler --scheduler discrete \
        -W 512 -H 512 --backend MTL0 --disable-image-metadata \
        -s 705 -o "$1"
}
unset SD_METAL_IM2COL_DISABLE SD_METAL_IM2COL_3X3_DISABLE
render_sdxs "$out/tiled.png"
SD_METAL_IM2COL_3X3_DISABLE=1 render_sdxs "$out/generic.png"
cmp "$out/tiled.png" "$out/generic.png"
```

The second run disables just the tiled path. Both runs include the loader
change. A silent `cmp` with exit status zero means the PNGs match exactly.
If they differ, check the decoded RGB pixels as well. Compare on the same
machine with the same build, input, seed and sampling options.

For timings, warm up both paths, alternate the order over several rounds and
compare the medians. CLI time includes process startup, model loading and PNG
encoding. For steady-state inference, reuse one [DGL context](../dgl.md) created
with `sd_dgl_ctx_create` and exclude the first image. Record the chip, memory,
model, precision, resolution and step count alongside the times.

## What changes

- On M2 Pro and M4 Pro, adjacent threads gather 16 pixels across 16 channels
  for FP16 im2col output. This reuses input regions when preparing 3×3
  convolutions with unit stride, padding and dilation. The input must have at
  least 64 channels. The channel count and output width must be multiples of 16.
  Other shapes and devices retain the existing path. The same fallback applies
  if the specialized pipeline is unavailable.
- Model loader workers wake the progress reporter as soon as work has been
  claimed or a worker fails. The loader still joins all workers before returning.
  This change applies to all backends and can reduce latency for short loads.
- Metal attention and direct convolution keep their automatic defaults.
  The fork preserves the model weights, sampler and precision settings.

## Validation

The M4 Pro was tested with SDXS-512 DreamShaper. The M2 Pro target was built
on an M4 Pro. Timing and image comparisons on physical M2 Pro hardware are
still pending. The effect on other models depends on the operations and
tensor shapes they use.
