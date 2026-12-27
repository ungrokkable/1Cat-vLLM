// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM70 VAQ decode.
//
// VAQ stores a weight as four byte streams plus a fitted curve table in the
// checkpoint's vaq.json. Rebuilding the weight is one table lookup, one sign
// flip and one multiply per element -- there is no dequant arithmetic and no
// per-group scale walk -- so the whole cost is unpacking a variable-width
// LSB-first bitstream.
//
// The awkward part of that bitstream is that item i's bit offset is the sum of
// every preceding item's width, and widths vary per sub-chunk. Random access
// therefore needs a prefix sum, so this is a two-kernel split:
//
//   1. one thread per sub-chunk emits its bit count (N * width of its curve);
//   2. an exclusive scan turns those into global bit offsets;
//   3. one thread per sub-chunk reads its N codes from a 64-bit window and
//      writes N halves.
//
// A sub-chunk is the right granularity because all N items in it share one
// curve, hence one width, so the per-item shifts are a compile-time-unrollable
// arithmetic sequence rather than another scan.
//
// Every arithmetic step here is written to match dequant() in
// vllm/model_executor/layers/vaq.py term for term, in float32, so the two
// decoders agree to within the final round to fp16. That file is the reference
// implementation; if you change one, change the other.

// torch/all.h + torch/library.h, not torch/extension.h: _C is built against the
// limited Python API, and extension.h pulls pybind11, which does not compile
// under Py_LIMITED_API. Every other op in this directory follows the same rule.
#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm {
namespace sm70 {

namespace {

// Keep in step with vaq.py: SCALE_FAMILY, LOG_FLOOR, MAX_CODE_WIDTH.
constexpr int kMaxCodeWidth = 8;
constexpr float kLogFloor = 1e-38f;
constexpr int kScaleFamilyCount = 8;

__constant__ float kScaleFamily[kScaleFamilyCount] = {
    20.f, 16.f, 13.f, 11.f, 9.f, 7.f, 6.f, 4.f};

// LSB-first fixed-width read. Widths are capped at 8, so a value touches at
// most two bytes even at the worst bit offset. Callers pad the stream by two
// bytes so the high half can be read unconditionally.
__device__ __forceinline__ uint32_t read_fixed(const uint8_t* buf,
                                               int64_t bitpos, int width) {
  const int64_t byte = bitpos >> 3;
  const int shift = static_cast<int>(bitpos & 7);
  const uint32_t word = static_cast<uint32_t>(buf[byte]) |
                        (static_cast<uint32_t>(buf[byte + 1]) << 8);
  return (word >> shift) & ((1u << width) - 1u);
}

// Same idea for the code stream, where one sub-chunk spans up to
// N * kMaxCodeWidth + 7 bits. Eight bytes is enough for every width VAQ uses.
__device__ __forceinline__ uint64_t read_window(const uint8_t* buf,
                                                int64_t bitpos) {
  const int64_t byte = bitpos >> 3;
  uint64_t word = 0;
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    word = (word << 8) | static_cast<uint64_t>(buf[byte + i]);
  }
  return word;
}

struct DecodeArgs {
  const uint8_t* codes;
  const uint8_t* index;
  const uint8_t* scale;
  int64_t* sub_bit0;
  const float* levels;
  const int32_t* level_offsets;
  const int32_t* curve_width;
  int32_t* bad;
  float base;
  float half;
  int family;
  int64_t nsub;
  int64_t nsub_per_block;
  int k_curves;
  int n_items;
  int idx_bits;
  int q_bits;
};

__device__ __forceinline__ int64_t GlobalIndex() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Emits the bit width of each sub-chunk's N codes. Also the cheapest place to
// notice an index stream that names a curve the container does not have.
__global__ void vaq_sub_bits_kernel(DecodeArgs args) {
  const int64_t i = GlobalIndex();
  if (i >= args.nsub) {
    return;
  }
  const uint32_t curve =
      read_fixed(args.index, i * args.idx_bits, args.idx_bits);
  if (static_cast<int>(curve) >= args.k_curves) {
    atomicAdd(args.bad, 1);
    args.sub_bit0[i] = 0;
    return;
  }
  args.sub_bit0[i] =
      static_cast<int64_t>(args.n_items) * args.curve_width[curve];
}

__device__ __forceinline__ float BlockScale(const DecodeArgs& args,
                                            int64_t block) {
  const uint32_t code = read_fixed(args.scale, block * args.q_bits, args.q_bits);
  // Matches decode_scale(): one exp2 over the midpoint, in float32.
  const float step = kScaleFamily[args.family];
  const float ex = args.base + (static_cast<float>(code) - args.half) / step;
  const float value = exp2f(ex);
  return value < kLogFloor ? kLogFloor : value;
}

__global__ void vaq_decode_kernel(DecodeArgs args, __half* out) {
  const int64_t i = GlobalIndex();
  if (i >= args.nsub) {
    return;
  }
  const uint32_t curve =
      read_fixed(args.index, i * args.idx_bits, args.idx_bits);
  if (static_cast<int>(curve) >= args.k_curves) {
    // Already counted by the bit-count pass; write zeros rather than read out
    // of the tables so a bad stream cannot leak neighbouring memory into a
    // weight.
    const int64_t item0 = i * args.n_items;
    for (int t = 0; t < args.n_items; ++t) {
      out[item0 + t] = __float2half_rn(0.0f);
    }
    return;
  }

  const int width = args.curve_width[curve];
  const int64_t block = i / args.nsub_per_block;
  const float scale = BlockScale(args, block);

  const uint64_t window = read_window(args.codes, args.sub_bit0[i]);
  const int64_t bitpos = args.sub_bit0[i];
  const int shift = static_cast<int>(bitpos & 7);

  const int offset = args.level_offsets[curve];
  const uint32_t mag_mask = (1u << (width - 1)) - 1u;
  const uint32_t code_mask = (1u << width) - 1u;
  const int sign_bit = width - 1;

  __half* dst = out + i * args.n_items;
  for (int t = 0; t < args.n_items; ++t) {
    const uint32_t code =
        static_cast<uint32_t>((window >> (shift + t * width)) & code_mask);
    float level = args.levels[offset + (code & mag_mask)];
    if (code & (1u << sign_bit)) {
      level = -level;
    }
    dst[t] = __float2half_rn(level * scale);
  }
}

void CheckStreams(const torch::Tensor& t, const char* what,
                  c10::ScalarType want) {
  TORCH_CHECK(t.is_cuda(), "sm70_vaq_decode: ", what, " must be on CUDA");
  TORCH_CHECK(t.scalar_type() == want, "sm70_vaq_decode: ", what,
              " has the wrong dtype");
  TORCH_CHECK(t.is_contiguous(), "sm70_vaq_decode: ", what,
              " must be contiguous");
}

}  // namespace

// Rebuild one [rows, cols] weight from its VAQ streams.
//
// `levels` is the container's flat magnitude table and `level_offsets` /
// `curve_width` index it per curve; both come straight from VaqContainer. The
// caller supplies `base` and `family` from the 5-byte meta stream because
// reading them on the host avoids a device->host round trip per tensor.
//
// Streams must be padded: codes by 8 bytes, index and scale by 2. The wrapper
// does that itself so callers can hand over the checkpoint tensors verbatim.
torch::Tensor vaq_decode(torch::Tensor codes, torch::Tensor index,
                         torch::Tensor scale, torch::Tensor levels,
                         torch::Tensor level_offsets,
                         torch::Tensor curve_width, double base,
                         int64_t family, int64_t s_items, int64_t n_items,
                         int64_t idx_bits, int64_t q_bits, int64_t rows,
                         int64_t cols) {
  CheckStreams(codes, "codes", torch::kUInt8);
  CheckStreams(index, "index", torch::kUInt8);
  CheckStreams(scale, "scale", torch::kUInt8);
  CheckStreams(levels, "levels", torch::kFloat);
  CheckStreams(level_offsets, "level_offsets", torch::kInt);
  CheckStreams(curve_width, "curve_width", torch::kInt);

  TORCH_CHECK(s_items > 0 && n_items > 0 && s_items % n_items == 0,
              "sm70_vaq_decode: S must be a positive multiple of N");
  TORCH_CHECK(cols % s_items == 0, "sm70_vaq_decode: cols=", cols,
              " is not a multiple of S=", s_items);
  TORCH_CHECK(rows > 0, "sm70_vaq_decode: rows must be positive");
  TORCH_CHECK(n_items <= kMaxCodeWidth, "sm70_vaq_decode: N=", n_items,
              " exceeds the ", kMaxCodeWidth, "-item window");
  TORCH_CHECK(idx_bits >= 1 && idx_bits <= kMaxCodeWidth,
              "sm70_vaq_decode: idx bits ", idx_bits, " out of range");
  TORCH_CHECK(q_bits >= 1 && q_bits <= kMaxCodeWidth,
              "sm70_vaq_decode: scale bits ", q_bits, " out of range");
  TORCH_CHECK(family >= 0 && family < kScaleFamilyCount,
              "sm70_vaq_decode: scale family ", family, " out of range");
  TORCH_CHECK(level_offsets.size(0) == curve_width.size(0),
              "sm70_vaq_decode: curve tables disagree in length");

  const int64_t nblock = rows * (cols / s_items);
  const int64_t nsub_per_block = s_items / n_items;
  const int64_t nsub = nblock * nsub_per_block;

  TORCH_CHECK(index.numel() >= (nsub * idx_bits + 7) / 8,
              "sm70_vaq_decode: index stream is ", index.numel(),
              " bytes, ", (nsub * idx_bits + 7) / 8, " needed");
  TORCH_CHECK(scale.numel() >= (nblock * q_bits + 7) / 8,
              "sm70_vaq_decode: scale stream is ", scale.numel(), " bytes, ",
              (nblock * q_bits + 7) / 8, " needed");

  const c10::cuda::CUDAGuard guard(codes.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Two extra bytes for the fixed-width readers, eight for the code window.
  auto pad = [&](const torch::Tensor& t, int64_t extra) {
    auto out = torch::zeros({t.numel() + extra}, t.options());
    out.narrow(0, 0, t.numel()).copy_(t, /*non_blocking=*/true);
    return out;
  };
  torch::Tensor codes_buf = pad(codes, 8);
  torch::Tensor index_buf = pad(index, 2);
  torch::Tensor scale_buf = pad(scale, 2);

  auto i64 = codes.options().dtype(torch::kLong);
  torch::Tensor sub_bit0 = torch::empty({nsub}, i64);
  torch::Tensor bad = torch::zeros({1}, codes.options().dtype(torch::kInt));

  DecodeArgs args;
  args.codes = codes_buf.data_ptr<uint8_t>();
  args.index = index_buf.data_ptr<uint8_t>();
  args.scale = scale_buf.data_ptr<uint8_t>();
  args.sub_bit0 = sub_bit0.data_ptr<int64_t>();
  args.levels = levels.data_ptr<float>();
  args.level_offsets = level_offsets.data_ptr<int32_t>();
  args.curve_width = curve_width.data_ptr<int32_t>();
  args.bad = bad.data_ptr<int32_t>();
  args.base = static_cast<float>(base);
  args.half = static_cast<float>(1 << q_bits) / 2.0f;
  args.family = static_cast<int>(family);
  args.nsub = nsub;
  args.nsub_per_block = nsub_per_block;
  args.k_curves = static_cast<int>(curve_width.size(0));
  args.n_items = static_cast<int>(n_items);
  args.idx_bits = static_cast<int>(idx_bits);
  args.q_bits = static_cast<int>(q_bits);

  const int threads = 256;
  const int64_t blocks = (nsub + threads - 1) / threads;

  auto out = torch::empty({rows, cols},
                          codes.options().dtype(torch::kHalf));

  vaq_sub_bits_kernel<<<blocks, threads, 0, stream>>>(args);
  AT_CUDA_CHECK(cudaGetLastError());

  // Exclusive scan: sub_bit0 becomes the global bit offset of each sub-chunk.
  torch::Tensor cum = torch::cumsum(sub_bit0, 0);
  sub_bit0 = cum - sub_bit0;
  args.sub_bit0 = sub_bit0.data_ptr<int64_t>();

  // at::Half, not __half: ATen only exports data_ptr<T> for a fixed list of
  // types and __half is not on it, so data_ptr<__half> links but dies at load
  // with an undefined symbol. vaq_rows_sm70.cu already does it this way.
  vaq_decode_kernel<<<blocks, threads, 0, stream>>>(
      args, reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
  AT_CUDA_CHECK(cudaGetLastError());

  // Fail closed. A curve index outside the table would otherwise have been
  // decoded as whatever sat next to the curve table in memory.
  if (bad.item<int>() != 0) {
    TORCH_CHECK(false,
                "sm70_vaq_decode: the index stream names curves outside the "
                "container; the checkpoint and vaq.json do not match");
  }
  return out;
}

}  // namespace sm70
}  // namespace vllm

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_vaq_decode(Tensor codes, Tensor index, Tensor scale, Tensor levels,"
      " Tensor level_offsets, Tensor curve_width, float base, int family,"
      " int s_items, int n_items, int idx_bits, int q_bits, int rows,"
      " int cols) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_vaq_decode", &vllm::sm70::vaq_decode);
}
