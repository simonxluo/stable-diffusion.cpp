#include <metal_stdlib>
using namespace metal;

// Same layout as SDMetalIm2colArgs in im2col.mm. nb2 and nb3 are the channel and batch strides of the F32
// input in bytes, and row = OW * IC is the number of threads for one output row.
struct SDMetalIm2colArgs {
    uint64_t nb2, nb3;
    int32_t IW, IH, IC;
    int32_t OW, OH;
    int32_t KW, KH;
    int32_t s0, s1, p0, p1, d0, d1;
    uint32_t row;
};

// GGML_OP_IM2COL for 2D convolutions. ggml's kernel_im2col gives each (channel, output pixel) its own
// threadgroup of KH * KW threads when the batch is 1, which leaves most of each SIMD group idle. Here
// one thread copies the KH x KW window of one channel for one output pixel, and consecutive threads
// take consecutive channels within each group of pixels.
// The values and the zero padding are the same as kernel_im2col's.
template <typename T, bool tiled>
kernel void sd_im2col(
    constant SDMetalIm2colArgs& args [[buffer(0)]],
    device const char* src [[buffer(1)]],
    device T* dst [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_index_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]]) {
    const uint u = tgpig.x * ntg.x + tpitg;
    if (u >= args.row) {
        return;
    }
    // A 16x16 tile keeps adjacent windows of the same input planes in the same
    // threadgroup, while each half SIMD group still writes consecutive channels.
    uint column = u;
    int ow, ic;
    if (tiled) {
        const uint tile          = u / 256;
        const uint channel_tiles = uint(args.IC) / 16;
        ow                       = int((tile / channel_tiles) * 16 + (u / 16) % 16);
        ic                       = int((tile % channel_tiles) * 16 + u % 16);
        column                   = uint(ow) * uint(args.IC) + uint(ic);
    } else {
        ow = int(u / uint(args.IC));
        ic = int(u - uint(ow) * uint(args.IC));
    }
    const int oh = int(tgpig.y);
    const int n  = int(tgpig.z);

    const int KH              = tiled ? 3 : args.KH;
    const int KW              = tiled ? 3 : args.KW;
    const int KHW             = KH * KW;
    device T* out             = dst + (uint64_t(n * args.OH + oh) * args.row + column) * uint64_t(KHW);
    device const float* plane = (device const float*)(src + uint64_t(n) * args.nb3 + uint64_t(ic) * args.nb2);

    for (int kh = 0; kh < KH; ++kh) {
        const int ih      = tiled ? oh + kh - 1 : oh * args.s1 + kh * args.d1 - args.p1;
        const bool row_ok = ih >= 0 && ih < args.IH;
        for (int kw = 0; kw < KW; ++kw) {
            const int iw = tiled ? ow + kw - 1 : ow * args.s0 + kw * args.d0 - args.p0;
            float value  = 0.0f;
            if (row_ok && iw >= 0 && iw < args.IW) {
                value = plane[int64_t(ih) * args.IW + iw];
            }
            out[kh * KW + kw] = T(value);
        }
    }
}

template [[host_name("sd_im2col_f32")]] kernel void sd_im2col<float, false>(
    constant SDMetalIm2colArgs&,
    device const char*,
    device float*,
    uint3,
    uint,
    uint3);
template [[host_name("sd_im2col_f16")]] kernel void sd_im2col<half, false>(
    constant SDMetalIm2colArgs&,
    device const char*,
    device half*,
    uint3,
    uint,
    uint3);
template [[host_name("sd_im2col_f16_3x3")]] kernel void sd_im2col<half, true>(
    constant SDMetalIm2colArgs&,
    device const char*,
    device half*,
    uint3,
    uint,
    uint3);
