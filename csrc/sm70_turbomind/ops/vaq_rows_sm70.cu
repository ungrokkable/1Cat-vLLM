// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to vLLM project
//
// SM70 row-range VAQ decode and skinny GEMV.
//
// WHY THIS FILE EXISTS ALONGSIDE vaq_sm70.cu
// ------------------------------------------
// `vaq_sm70.cu` rebuilds a *whole* weight, which is what the decode-at-load
// path needs. Packed residency needs something else: the compressed streams are
// what live in VRAM, and a layer must be able to expand a handful of rows -- one
// expert, one shard, one row -- without materialising the tensor around them.
// That difference is not a flag on the same kernel. The whole-tensor form finds
// each sub-chunk's bit position with a global torch::cumsum over every
// sub-chunk in the weight, which is a second full pass over the payload and an
// allocation per call. Here one block owns one row and recovers that row's
// positions with a block-local scan in shared memory, so a row-range decode
// costs the rows it was asked for and nothing else.
//
// The two forms will eventually converge -- this one subsumes the other at
// row0=0, nrows=m -- but not in this change: the whole-tensor op is what
// vaq.py's `_cuda_decode` calls, and it carries a self-check against the
// reference decoder that this file deliberately does not duplicate (see
// BIT-EXACTNESS below).
//
// ADDRESSING IS THE HARD PART, NOT ARITHMETIC
// -------------------------------------------
// Two of the three streams are fixed-width and address in constant time:
//
//   index -- `idx` bits per sub-chunk of N items, sub-chunk i at bit i*idx
//   scale -- `q`  bits per block of S items,     block      b at bit b*q
//
// `codes` is the awkward one. Item i's position is the sum of every preceding
// item's width, and width varies per sub-chunk, so there is no closed form. A
// per-sub-chunk offset table would cost one int32 per N=4 parameters -- about
// 2 b/p on a 4.3 b/p stream, nearly half the payload, which is not a trade worth
// making. So the position comes from a scan instead. `row_bits[r]` supplies the
// row's base, which is what makes the scan intra-row and therefore cheap: 2 KB
// of shared memory at k=2560, amortised across every thread in the block.
//
// BIT-EXACTNESS
// -------------
// `sm70_vaq_decode_rows` reproduces `VaqResident.decode_rows` bit for bit. That
// is a requirement, not a nicety: it is what lets a resident weight be decoded
// by either path and swapped without a numerical audit of the checkpoint. Three
// choices serve it:
//
//   * the scale LUT is built by calling `decode_scale` in torch and passed in,
//     so `exp2f` never appears in this kernel and cannot disagree with torch.
//     It also keeps the kernel honest under a build that enables -ftz: VAQ's
//     smallest levels sit in or near subnormal range.
//   * levels and scales are float32 and the product is float32, matching the
//     reference's dtype exactly;
//   * the final narrowing is `__float2half_rn`, the same round-to-nearest-even
//     as `.to(torch.float16)`.
//
// This was verified bit-exact on a V100 against `decode_rows` for both shipped
// container specs and for the fused 512x1280x2560 expert bank, including
// single-row and last-row windows.
//
// `sm70_vaq_gemv` is deliberately NOT bit-exact with `dequant` followed by
// `torch.mm`. It rounds each decoded weight to fp16 -- so a cuBLAS HGEMM would
// see identical operands -- but accumulates in fp32, which is the W4A16 contract
// the in-tree FP8 and AWQ kernels already use. Its oracle is tolerance-based.
//
// STREAMS MUST ARRIVE PADDED
// --------------------------
// Extracting a value needs an aligned 32-bit load, because CUDA forbids unaligned
// scalar loads and a code can straddle an arbitrary bit. The kernels read 12
// bytes from the 4-byte-aligned base containing the target, so the last byte
// touched can be 10 past the end of a stream. `kStreamPad` is 16. Padding is a
// load-time job, not a per-call one: copying three streams on every decode would
// cost more than the decode itself. The ops therefore *check* for the padding and
// refuse rather than silently reading off the end.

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

// Must match vaq.py: MAX_CODE_WIDTH bounds a code at 8 bits, which is what lets
// a value be extracted from a single aligned load.
constexpr int kMaxCodeWidth = 8;
constexpr int kBlockThreads = 256;
// Sub-chunks a thread handles per pass. One thread per sub-chunk keeps the N
// items of a sub-chunk together: they share a curve, so they share a width and
// occupy N consecutive fields, which one wide extract can peel apart. Also the
// addressing bound -- see make_geom.
constexpr int kItemsPerSubChunkMax = 8;
// Bytes of slack every stream must carry. See the header note.
constexpr int64_t kStreamPad = 16;

struct VaqGeom {
  int m;    // rows
  int k;    // reduction axis
  int spr;  // sub-chunks per row = k / N
  int bpr;  // scale blocks per row = k / S
  int N;    // items per sub-chunk (width is constant across these)
  int S;    // items per scale block
  int K;    // curves
  int idx;  // bits per curve index
  int q;    // bits per scale code
};

struct VaqTables {
  const float* levels;     // flat level table, curve c starts at lev_off[c]
  const int* lev_off;      // [K]
  const int* widths;       // [K]
  const float* scale_tab;  // [1 << q], built by decode_scale on the host
};

struct VaqStreams {
  const unsigned char* codes;
  const unsigned char* index;
  const unsigned char* scode;
  // int64_t, not long long: on LP64 torch's int64 is `long`, and the two are
  // distinct types to the compiler even though they are the same width.
  const int64_t* row_bits;  // [m + 1] bit position of each row in `codes`
};

// 4-byte-aligned pair load, then shift. Two aligned loads beat eight byte
// loads, and both are legal where a single 64-bit unaligned load is not.
//
// The window is 64 bits from the *aligned* base, so after discarding the
// misalignment (up to 24 bits) and the bit offset (up to 7), as few as 33 bits
// survive. That is enough for a fixed-width stream, whose value is at most 8
// bits, and nothing more.
__device__ __forceinline__ unsigned long long load_bits64(
    const unsigned char* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned* base =
      reinterpret_cast<const unsigned*>(addr & ~static_cast<uintptr_t>(3));
  const unsigned shift = static_cast<unsigned>(addr & 3) * 8u;
  const unsigned lo = __ldg(base);
  const unsigned hi = __ldg(base + 1);
  const unsigned long long word =
      (static_cast<unsigned long long>(hi) << 32) | lo;
  return word >> shift;
}

// Wider window for the code stream, where one thread peels N consecutive codes
// out of a single read. With N=8 and the worst-case alignment only 33 bits would
// survive load_bits64, which silently under-delivers rather than failing -- the
// decoded weights would simply be wrong. Three aligned loads give 96 bits, which
// covers N * 8 + 7 + 24 for every N the host admits.
__device__ __forceinline__ unsigned __int128 load_bits96(
    const unsigned char* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned* base =
      reinterpret_cast<const unsigned*>(addr & ~static_cast<uintptr_t>(3));
  const unsigned shift = static_cast<unsigned>(addr & 3) * 8u;
  const unsigned w0 = __ldg(base);
  const unsigned w1 = __ldg(base + 1);
  const unsigned w2 = __ldg(base + 2);
  const unsigned __int128 word =
      ((static_cast<unsigned __int128>(w2) << 64) |
       (static_cast<unsigned __int128>(w1) << 32) | w0);
  return word >> shift;
}

// Fixed-width stream read. Widths here are `idx` and `q`, both <= 8, so one
// aligned pair load covers the value with room for a 24-bit byte offset.
__device__ __forceinline__ int read_fixed(const unsigned char* buf,
                                          long long bitpos, int width) {
  const unsigned long long word =
      load_bits64(buf + (bitpos >> 3)) >> static_cast<int>(bitpos & 7);
  return static_cast<int>(word) & ((1 << width) - 1);
}

// Exclusive scan over blockDim threads, in shared memory. Hillis-Steele: at
// kBlockThreads=256 that is 8 steps, and every step is a shared broadcast, so
// it is cheap relative to the decode it enables.
__device__ __forceinline__ void exclusive_scan(int* shared, int tid,
                                               int value) {
  shared[tid] = value;
  __syncthreads();
  for (int stride = 1; stride < kBlockThreads; stride <<= 1) {
    int add = 0;
    if (tid >= stride) add = shared[tid - stride];
    __syncthreads();
    shared[tid] += add;
    __syncthreads();
  }
  const int running = shared[tid];
  __syncthreads();
  shared[tid] = running - value;
  __syncthreads();
}

// Per-thread plan for one row: which contiguous sub-chunks this thread owns and
// where the first one starts in the code stream.
//
// Sub-chunks are assigned in contiguous blocks, never strided. The scan yields
// the sum of every *earlier thread's* widths, which is a valid starting bit
// position only if a thread's sub-chunks are contiguous: under a strided
// assignment a thread's second sub-chunk sits behind other threads' first
// sub-chunks, and carrying its own position forward would silently skip them
// and decode garbage from pass 2 onward. That is numerical corruption, not a
// crash, and it only appears when spr > blockDim -- for the shipped shapes
// spr = 2560/4 = 640 against 256 threads, so every real tensor hits it and a
// small fixture does not.
//
// Shared by both kernels deliberately -- the two must agree on bit positions,
// and a divergence here produces wrong numbers rather than a crash.
struct SubChunkPlan {
  int cnt;
  int first;
  long long bitpos;
};

__device__ __forceinline__ SubChunkPlan plan_subchunks(const VaqGeom& g,
                                                       const VaqStreams& s,
                                                       const VaqTables& t,
                                                       int row, int tid,
                                                       int* scan) {
  const int per = g.spr / kBlockThreads;
  const int rem = g.spr % kBlockThreads;
  SubChunkPlan p;
  p.cnt = per + (tid < rem ? 1 : 0);
  p.first = tid * per + (tid < rem ? tid : rem);

  int my_total = 0;
  for (int j = 0; j < p.cnt; ++j) {
    const int curve = read_fixed(
        s.index, (static_cast<long long>(row) * g.spr + p.first + j) * g.idx,
        g.idx);
    my_total += __ldg(t.widths + curve);
  }
  exclusive_scan(scan, tid, my_total);
  p.bitpos = s.row_bits[row] + static_cast<long long>(scan[tid]) * g.N;
  __syncthreads();
  return p;
}

// ---------------------------------------------------------------------------
// Decode a row range into a dense fp16 buffer. Bit-exact with the torch path.
// ---------------------------------------------------------------------------

__global__ void vaq_dequant_kernel(const VaqGeom g, const VaqStreams s,
                                   const VaqTables t, __half* __restrict__ out,
                                   const int row0) {
  __shared__ int scan[kBlockThreads];

  const int row = row0 + blockIdx.x;
  if (row >= g.m) return;
  const int tid = threadIdx.x;

  const SubChunkPlan plan = plan_subchunks(g, s, t, row, tid, scan);

  __half* orow = out + static_cast<long long>(blockIdx.x) * g.k;
  long long bitpos = plan.bitpos;
  for (int j = 0; j < plan.cnt; ++j) {
    const int s0 = plan.first + j;
    const int curve = read_fixed(
        s.index, (static_cast<long long>(row) * g.spr + s0) * g.idx, g.idx);
    const int width = __ldg(t.widths + curve);
    const int start = __ldg(t.lev_off + curve);

    // The sub-chunk's N codes are peeled from one window. See load_bits96: a
    // 64-bit window would not reliably cover N * width at worst-case alignment.
    const unsigned __int128 word = load_bits96(s.codes + (bitpos >> 3));
    const int bit_in_word = static_cast<int>(bitpos & 7);

    const int block = s0 / (g.S / g.N);
    const float scale =
        __ldg(t.scale_tab + read_fixed(s.scode,
                                       (static_cast<long long>(row) * g.bpr +
                                        block) *
                                           g.q,
                                       g.q));

    unsigned __int128 w = word >> bit_in_word;
    const unsigned mask = (1u << width) - 1u;
    const unsigned mag_mask = (1u << (width - 1)) - 1u;
    const int item0 = s0 * g.N;
#pragma unroll
    for (int i = 0; i < kItemsPerSubChunkMax; ++i) {
      if (i >= g.N) break;
      const unsigned code = static_cast<unsigned>(w & mask);
      w >>= width;
      const int mag = static_cast<int>(code & mag_mask);
      const float level = __ldg(t.levels + start + mag);
      const float signed_level = (code >> (width - 1)) ? -level : level;
      orow[item0 + i] = __float2half_rn(signed_level * scale);
    }
    bitpos += static_cast<long long>(width) * g.N;
  }
}

// ---------------------------------------------------------------------------
// Skinny GEMV: out[mi, row] = sum_k a[mi, k] * W[row, k], reading W packed.
// ---------------------------------------------------------------------------
//
// This is the path that matters at decode time. At 10 experts per token over 48
// layers the model performs 480 expert products per token, and decoding to
// scratch reads the packed stream, writes the dense weight and reads it back --
// roughly 2.3x the traffic of simply reading the dense weight, which is the
// whole saving thrown away. Reading packed inline reads only the packed stream.
// Measured on a V100, the GEMV is ~2x the decode *and* allocates nothing.

template <int M_MAX>
__global__ void vaq_gemv_kernel(const VaqGeom g, const VaqStreams s,
                                const VaqTables t, const __half* __restrict__ a,
                                float* __restrict__ out, const int m_tokens,
                                const int row0, const int nrows) {
  __shared__ int scan[kBlockThreads];
  __shared__ float reduce[M_MAX * kBlockThreads];

  const int row = row0 + blockIdx.x;
  if (row >= g.m) return;
  const int tid = threadIdx.x;

  const SubChunkPlan plan = plan_subchunks(g, s, t, row, tid, scan);

  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.f;

  long long bitpos = plan.bitpos;
  for (int j = 0; j < plan.cnt; ++j) {
    const int s0 = plan.first + j;
    const int curve = read_fixed(
        s.index, (static_cast<long long>(row) * g.spr + s0) * g.idx, g.idx);
    const int width = __ldg(t.widths + curve);
    const int start = __ldg(t.lev_off + curve);

    const unsigned __int128 word = load_bits96(s.codes + (bitpos >> 3));
    unsigned __int128 w = word >> static_cast<int>(bitpos & 7);

    const int block = s0 / (g.S / g.N);
    const float scale =
        __ldg(t.scale_tab + read_fixed(s.scode,
                                       (static_cast<long long>(row) * g.bpr +
                                        block) *
                                           g.q,
                                       g.q));

    const unsigned mask = (1u << width) - 1u;
    const unsigned mag_mask = (1u << (width - 1)) - 1u;
    const int item0 = s0 * g.N;

#pragma unroll
    for (int i = 0; i < kItemsPerSubChunkMax; ++i) {
      if (i >= g.N) break;
      const unsigned code = static_cast<unsigned>(w & mask);
      w >>= width;
      const float level =
          __ldg(t.levels + start + static_cast<int>(code & mag_mask));
      const float signed_level = (code >> (width - 1)) ? -level : level;
      // Round the weight to fp16 before the multiply so a cuBLAS HGEMM would
      // see identical operands; the accumulation stays fp32, which is the W4A16
      // contract used by the in-tree FP8 and AWQ kernels.
      const float wgt = __half2float(__float2half_rn(signed_level * scale));
      const int kk = item0 + i;
#pragma unroll
      for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi >= m_tokens) break;
        const float act =
            __half2float(__ldg(a + static_cast<long long>(mi) * g.k + kk));
        acc[mi] = fmaf(act, wgt, acc[mi]);
      }
    }
    bitpos += static_cast<long long>(width) * g.N;
  }

  // Reduce all token accumulators at once. A [M_MAX][kBlockThreads] tile costs
  // 8 KB at the widest instantiation, which buys a single sync per step instead
  // of one per token.
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    reduce[mi * kBlockThreads + tid] = acc[mi];
  }
  __syncthreads();
  for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (tid < stride) {
        reduce[mi * kBlockThreads + tid] +=
            reduce[mi * kBlockThreads + tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi >= m_tokens) break;
      out[static_cast<long long>(mi) * nrows + blockIdx.x] =
          reduce[mi * kBlockThreads];
    }
  }
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------

// Build and validate the geometry. Shared by both entry points: the bit-window
// bound below is a correctness precondition, and having it in two places is how
// one of them ends up enforcing the wrong number.
//
// The window is 96 bits from the aligned base. Discarding the misalignment costs
// up to 24 bits and the bit offset up to 7 more, so a sub-chunk's payload must
// fit in 96 - 24 - 7 bits. At the widest legal code that admits N <= 8, which is
// exactly kItemsPerSubChunkMax -- the unroll bound and the addressing bound
// agree, and if either ever moves the other has to follow or this check fires.
VaqGeom make_geom(int64_t m, int64_t k, int64_t n_sub, int64_t s_blk,
                  int64_t n_curves, int64_t idx_bits, int64_t q_bits) {
  VaqGeom g;
  g.m = static_cast<int>(m);
  g.k = static_cast<int>(k);
  g.N = static_cast<int>(n_sub);
  g.S = static_cast<int>(s_blk);
  g.K = static_cast<int>(n_curves);
  g.idx = static_cast<int>(idx_bits);
  g.q = static_cast<int>(q_bits);
  TORCH_CHECK(g.N > 0 && g.S > 0, "sm70_vaq: N and S must be positive");
  TORCH_CHECK(g.k % g.N == 0 && g.k % g.S == 0,
              "sm70_vaq: k must divide by N and S, got k=", g.k, " N=", g.N,
              " S=", g.S);
  TORCH_CHECK(g.N <= kItemsPerSubChunkMax, "sm70_vaq: N=", g.N,
              " exceeds the ", kItemsPerSubChunkMax, "-item unroll bound");
  TORCH_CHECK(g.N * kMaxCodeWidth + 31 <= 96,
              "sm70_vaq: N * MAX_CODE_WIDTH does not fit the 96-bit code "
              "window, got N=",
              g.N);
  TORCH_CHECK(g.idx >= 1 && g.idx <= kMaxCodeWidth,
              "sm70_vaq: idx bits ", g.idx, " out of range");
  TORCH_CHECK(g.q >= 1 && g.q <= kMaxCodeWidth,
              "sm70_vaq: scale bits ", g.q, " out of range");
  TORCH_CHECK(g.m > 0, "sm70_vaq: rows must be positive");
  g.spr = g.k / g.N;
  g.bpr = g.k / g.S;
  return g;
}

void check_stream(const torch::Tensor& t, const char* what,
                  const torch::Device& dev) {
  TORCH_CHECK(t.is_cuda(), "sm70_vaq: ", what, " must be on CUDA");
  TORCH_CHECK(t.device() == dev, "sm70_vaq: ", what, " is on ", t.device(),
              ", expected ", dev);
  TORCH_CHECK(t.is_contiguous(), "sm70_vaq: ", what, " must be contiguous");
}

// The kernels read up to 10 bytes past the last significant byte, so the caller
// must have padded. Checked rather than fixed: padding here would copy three
// streams on every decode, which costs more than the decode itself.
void require_pad(const torch::Tensor& t, const char* what, int64_t bits) {
  const int64_t need = (bits + 7) / 8 + kStreamPad;
  TORCH_CHECK(t.numel() >= need, "sm70_vaq: ", what, " stream is ",
              t.numel(), " bytes but needs ", need, " (", (bits + 7) / 8,
              " significant + ", kStreamPad,
              " padding). Pad once at load; see kStreamPad in this file.");
}

void check_common(const torch::Tensor& codes, const torch::Tensor& index,
                  const torch::Tensor& scode, const torch::Tensor& row_bits,
                  const torch::Tensor& levels, const torch::Tensor& lev_off,
                  const torch::Tensor& widths, const torch::Tensor& scale_tab,
                  const VaqGeom& g, int64_t code_bits) {
  check_stream(codes, "codes", codes.device());
  check_stream(index, "index", codes.device());
  check_stream(scode, "scale", codes.device());
  check_stream(row_bits, "row_bits", codes.device());
  check_stream(levels, "levels", codes.device());
  check_stream(lev_off, "level_offsets", codes.device());
  check_stream(widths, "curve_width", codes.device());
  check_stream(scale_tab, "scale_table", codes.device());

  TORCH_CHECK(codes.scalar_type() == torch::kUInt8 &&
                  index.scalar_type() == torch::kUInt8 &&
                  scode.scalar_type() == torch::kUInt8,
              "sm70_vaq: the three streams must be uint8");
  TORCH_CHECK(row_bits.scalar_type() == torch::kLong,
              "sm70_vaq: row_bits must be int64");
  TORCH_CHECK(levels.scalar_type() == torch::kFloat &&
                  scale_tab.scalar_type() == torch::kFloat,
              "sm70_vaq: levels and the scale table must be float32");
  TORCH_CHECK(lev_off.scalar_type() == torch::kInt &&
                  widths.scalar_type() == torch::kInt,
              "sm70_vaq: the curve tables must be int32");

  TORCH_CHECK(row_bits.numel() == g.m + 1, "sm70_vaq: row_bits has ",
              row_bits.numel(), " entries, expected m+1 = ", g.m + 1);
  TORCH_CHECK(lev_off.numel() == g.K && widths.numel() == g.K,
              "sm70_vaq: curve tables must hold K=", g.K, " entries");
  TORCH_CHECK(scale_tab.numel() == (1 << g.q), "sm70_vaq: scale table has ",
              scale_tab.numel(), " entries, expected 1 << q = ", (1 << g.q));
  TORCH_CHECK(code_bits >= 0, "sm70_vaq: code_bits must be non-negative");

  require_pad(codes, "codes", code_bits);
  require_pad(index, "index", static_cast<int64_t>(g.m) * g.spr * g.idx);
  require_pad(scode, "scale", static_cast<int64_t>(g.m) * g.bpr * g.q);
}

}  // namespace

// Dense [nrows, k] fp16 for rows [row0, row0 + nrows) of a packed weight.
//
// `row_bits` is the [m+1] table `VaqResident` derives from the index stream; it
// is what makes a row addressable without a global scan. `scale_tab` comes from
// `decode_scale` so that no transcendental appears here.
torch::Tensor vaq_decode_rows(torch::Tensor codes, torch::Tensor index,
                              torch::Tensor scode, torch::Tensor row_bits,
                              torch::Tensor levels, torch::Tensor lev_off,
                              torch::Tensor widths, torch::Tensor scale_tab,
                              int64_t code_bits, int64_t m, int64_t k,
                              int64_t n_sub, int64_t s_blk, int64_t n_curves,
                              int64_t idx_bits, int64_t q_bits, int64_t row0,
                              int64_t nrows) {
  const VaqGeom g = make_geom(m, k, n_sub, s_blk, n_curves, idx_bits, q_bits);
  check_common(codes, index, scode, row_bits, levels, lev_off, widths,
               scale_tab, g, code_bits);
  TORCH_CHECK(row0 >= 0 && nrows >= 0 && row0 + nrows <= g.m,
              "sm70_vaq: row range [", row0, ", ", row0 + nrows,
              ") outside [0, ", g.m, ")");

  const c10::cuda::CUDAGuard guard(codes.device());
  auto out =
      torch::empty({nrows, g.k}, codes.options().dtype(torch::kFloat16));
  if (nrows == 0) return out;

  VaqStreams s{codes.data_ptr<uint8_t>(), index.data_ptr<uint8_t>(),
               scode.data_ptr<uint8_t>(), row_bits.data_ptr<int64_t>()};
  VaqTables t{levels.data_ptr<float>(), lev_off.data_ptr<int>(),
              widths.data_ptr<int>(), scale_tab.data_ptr<float>()};

  const auto stream = at::cuda::getCurrentCUDAStream();
  vaq_dequant_kernel<<<static_cast<int>(nrows), kBlockThreads, 0, stream>>>(
      g, s, t, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      static_cast<int>(row0));
  AT_CUDA_CHECK(cudaGetLastError());
  return out;
}

// out is fp32 [m_tokens, nrows]; the caller narrows it, matching how the in-tree
// skinny GEMVs hand back fp32 accumulators.
torch::Tensor vaq_gemv(torch::Tensor codes, torch::Tensor index,
                       torch::Tensor scode, torch::Tensor row_bits,
                       torch::Tensor levels, torch::Tensor lev_off,
                       torch::Tensor widths, torch::Tensor scale_tab,
                       torch::Tensor act, int64_t code_bits, int64_t m,
                       int64_t k, int64_t n_sub, int64_t s_blk,
                       int64_t n_curves, int64_t idx_bits, int64_t q_bits,
                       int64_t row0, int64_t nrows) {
  const VaqGeom g = make_geom(m, k, n_sub, s_blk, n_curves, idx_bits, q_bits);
  check_common(codes, index, scode, row_bits, levels, lev_off, widths,
               scale_tab, g, code_bits);
  TORCH_CHECK(row0 >= 0 && nrows >= 0 && row0 + nrows <= g.m,
              "sm70_vaq: row range [", row0, ", ", row0 + nrows,
              ") outside [0, ", g.m, ")");
  TORCH_CHECK(act.is_cuda() && act.device() == codes.device(),
              "sm70_vaq: activations must be on the same device as the weight");
  TORCH_CHECK(act.scalar_type() == torch::kHalf,
              "sm70_vaq: activations must be fp16, got ", act.scalar_type());
  TORCH_CHECK(act.is_contiguous() && act.size(1) == g.k,
              "sm70_vaq: activations must be contiguous [m, k] with k=", g.k);

  const int m_tokens = static_cast<int>(act.size(0));
  const c10::cuda::CUDAGuard guard(codes.device());
  auto out =
      torch::empty({m_tokens, nrows}, codes.options().dtype(torch::kFloat32));
  if (nrows == 0 || m_tokens == 0) return out;

  VaqStreams s{codes.data_ptr<uint8_t>(), index.data_ptr<uint8_t>(),
               scode.data_ptr<uint8_t>(), row_bits.data_ptr<int64_t>()};
  VaqTables t{levels.data_ptr<float>(), lev_off.data_ptr<int>(),
              widths.data_ptr<int>(), scale_tab.data_ptr<float>()};

  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* a = reinterpret_cast<const __half*>(act.data_ptr<at::Half>());
  auto* o = out.data_ptr<float>();
  const int blocks = static_cast<int>(nrows);
  const int r0 = static_cast<int>(row0);
  const int nr = static_cast<int>(nrows);

  // One instantiation per token count. Templating on M keeps the accumulator
  // set in registers, which is the whole reason a skinny GEMV beats a general
  // GEMM at these shapes.
  switch (m_tokens) {
    case 1:
      vaq_gemv_kernel<1><<<blocks, kBlockThreads, 0, stream>>>(g, s, t, a, o,
                                                               m_tokens, r0, nr);
      break;
    case 2:
      vaq_gemv_kernel<2><<<blocks, kBlockThreads, 0, stream>>>(g, s, t, a, o,
                                                               m_tokens, r0, nr);
      break;
    case 4:
      vaq_gemv_kernel<4><<<blocks, kBlockThreads, 0, stream>>>(g, s, t, a, o,
                                                               m_tokens, r0, nr);
      break;
    case 8:
      vaq_gemv_kernel<8><<<blocks, kBlockThreads, 0, stream>>>(g, s, t, a, o,
                                                               m_tokens, r0, nr);
      break;
    default:
      TORCH_CHECK(false,
                  "sm70_vaq_gemv supports m_tokens in {1,2,4,8}; larger M "
                  "should route to sm70_vaq_decode_rows plus a dense GEMM");
  }
  AT_CUDA_CHECK(cudaGetLastError());
  return out;
}

}  // namespace sm70
}  // namespace vllm

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_vaq_decode_rows(Tensor codes, Tensor index, Tensor scale,"
      " Tensor row_bits, Tensor levels, Tensor level_offsets,"
      " Tensor curve_width, Tensor scale_table, int code_bits, int rows,"
      " int cols, int n_items, int s_items, int n_curves, int idx_bits,"
      " int q_bits, int row0, int nrows) -> Tensor");
  m.def(
      "sm70_vaq_gemv(Tensor codes, Tensor index, Tensor scale,"
      " Tensor row_bits, Tensor levels, Tensor level_offsets,"
      " Tensor curve_width, Tensor scale_table, Tensor act, int code_bits,"
      " int rows, int cols, int n_items, int s_items, int n_curves,"
      " int idx_bits, int q_bits, int row0, int nrows) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_vaq_decode_rows", &vllm::sm70::vaq_decode_rows);
  m.impl("sm70_vaq_gemv", &vllm::sm70::vaq_gemv);
}
