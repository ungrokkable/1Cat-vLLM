// Trained 16-level codebook for NVFP4-weighted MoE on SM70.
//
// WHY THIS EXISTS
// ---------------
// The NVFP4 decoders in this tree recover a weight from a 4-bit code with a
// bit trick (see dequant_e2m1x8 in ops/mxfp4_qpn_m1_sm70.cu):
//
//     value = ((packed << 12) & 0x80008000) | ((packed << 9) & 0x0e000e00)
//
// Inserting three code bits at half-bit positions 9..11 yields, exactly,
//
//     {0, 2^-15, 2^-14, 1.5*2^-14, 2^-13, 1.5*2^-13, 2^-12, 1.5*2^-12}
//         = E2M1 * 2^-14
//
// Two mantissas across four binades. That is a fixed grid, and it is why the
// trick is fast. It is also why the trick cannot express a *trained* grid: a
// Lloyd-Max codebook for real weight tensors is close to uniform with a gently
// expanding tail, which needs arbitrary mantissas. No choice of mask or shift
// fixes that -- the trick's output family simply does not contain those values.
//
// So a trained codebook needs a table lookup. This header provides one that
// costs nothing when no codebook is loaded.
//
// THE TABLE CARRIES THE 2^-14, NOT THE CALL SITES
// -----------------------------------------------
// Every decoder in the tree cancels the trick's 2^-14 somewhere of its own, and
// not in the same place. ops/mxfp4_qpn_m1_sm70.cu has an `exponent_rebias` half2,
// a `nvfp4_clamp_hmma_scale`, and four `scaled_global` multiplies;
// ops/nvfp4_grouped_decode_sm70.cu has two scale helpers; ops/nvfp4_qpn2_sm70.cu
// threads it through a `RebiasedScale` template parameter plus several host-side
// range guards; ops/nvfp4_qpn4_sm70.cu, ops/flashnext_prefill_sm70.cu and
// ops/skinny_moe_qpn_sm70.cu each do it their own way again. Seven files.
//
// If the table held levels at natural scale, every one of those compensations
// would have to shrink by the same factor, and missing even one leaves that path
// silently mis-scaled by 4x on the serving instance.
//
// So the table stores level * 2^-14 and reproduces the bit trick's output range
// EXACTLY. No call site changes except the decode itself. That is the whole
// point of this file: it turns a seven-file scale audit into a one-line swap per
// site.
//
// The cost of that choice is that the two smallest levels land in fp16
// subnormals -- but so do the bit trick's own two smallest levels (0x0200 and
// 0x0400 are below the 2^-14 normal floor), so this is the range NVIDIA's
// kernels already run in. Measured on real Flash-Next routed-expert weights
// (tools/shift_risk.py), fp16 rounding of a trained grid costs 0.040% worst
// level error and 0.000% end-to-end at every shift from 0 through 4. Precision
// was never the binding constraint; seven chances to get a scale wrong was.
//
// ZERO REGRESSION
// ---------------
// kNvfp4CodebookIsE2M1 is true unless a codebook has been uploaded, and the
// branch is uniform across the whole grid, so the untuned path costs one
// predicate. With the flag set the code below is the original bit trick,
// producing bit-identical results. A model without a codebook sidecar therefore
// sees no numerical change at all. (Because the table carries the 2^-14, the
// lookup path is *also* bit-identical for E2M1 -- the flag is belt-and-braces,
// and it keeps the default path literally the original instructions rather than
// something that has to be re-proven equivalent.)
//
// CONSTANT MEMORY, AND WHY IT CANNOT BE SHARED
// ---------------------------------------------
// The main `_C` module is built without CUDA_SEPARABLE_COMPILATION (only
// `_sm70_sampler_C` sets it, CMakeLists.txt:816-821), so device symbols cannot
// be referenced across translation units. nvcc says so directly:
//
//     warning #20044-D: extern declaration of the entity
//     vllm::sm70::kNvfp4CodebookHalfBits is treated as a static definition
//
// An `extern __constant__` declared in this header and defined in one .cu would
// therefore give every *other* TU its own zero-initialised copy. Three TUs
// decode NVFP4 experts -- mxfp4_qpn_m1_sm70.cu, nvfp4_grouped_decode_sm70.cu,
// and sm70_884_4.cu via transform.h -- so an upload would reach one of them and
// the other two would decode every expert weight as zero. Silent, total
// corruption on the serving instance.
//
// So each TU gets its own copy, defined here with the identity values as its
// initialiser, and each copy registers itself with a process-wide list at load
// time. One upload writes all of them. The host-side list is ordinary C++ and
// links normally; only the storage is per-TU.
//
// The initialisers are what make this fail safe: a TU that somehow never gets
// an upload still decodes E2M1 correctly, so the worst case is a missing
// codebook rather than a zeroed one. `nvfp4_codebook_upload` reads every slot
// back and reports how many it wrote, so a missing registration is loud.
//
// Note kNvfp4E2m1HalfBits in ops/awq_sm70_gemm.cu is NOT precedent for sharing
// a __constant__ across TUs -- it is defined and read in the same file.
//
// CODE ORDERING
// -------------
// Entries are indexed by the raw NVFP4 nibble: bit 3 is the sign, bits 0..2 the
// magnitude, matching sign-magnitude order
//
//     {0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6}
//
// so a decoder can index with the nibble directly and needs no sign handling.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace vllm {
namespace sm70 {

// Identity values: the bit trick's own output pattern, level * 2^-14. A TU that
// never receives an upload decodes exactly as it does today.
#define NVFP4_CODEBOOK_IDENTITY                                   \
  0x0000, 0x0200, 0x0400, 0x0600, 0x0800, 0x0a00, 0x0c00, 0x0e00, \
      0x8000, 0x8200, 0x8400, 0x8600, 0x8800, 0x8a00, 0x8c00, 0x8e00

// Internal linkage is forced (see the note above), so this is one table per
// translation unit. Do not make it extern.
__device__ __constant__ unsigned short kNvfp4CodebookHalfBits[16] = {
    NVFP4_CODEBOOK_IDENTITY};

// True while the table above is untouched. Uniform across every thread.
__device__ __constant__ bool kNvfp4CodebookIsE2M1 = true;

namespace codebook_detail {

// One node per translation unit that included this header. The registrar object
// itself is the node, so nothing is allocated during static initialisation.
struct Node {
  const void* table;  // host stub for this TU's __constant__ array
  const void* flag;
  Node* next;
};

// A function-local static in an inline function: exactly one instance for the
// whole module, which is why the list can be shared but the storage cannot.
inline Node** Head() {
  static Node* head = nullptr;
  return &head;
}

struct Registrar {
  Node node;
  Registrar(const void* table, const void* flag) : node{table, flag, nullptr} {
    node.next = *Head();
    *Head() = &node;
  }
};

}  // namespace codebook_detail

namespace {
const codebook_detail::Registrar kNvfp4CodebookRegistrar(
    &kNvfp4CodebookHalfBits, &kNvfp4CodebookIsE2M1);
}  // namespace

// Decodes eight packed nibbles into the four half2 words a decoder needs, with
// no scale applied. Split out because the TurboMind prefill converter applies a
// different scale to every pair of halves, so it cannot use the fused form
// below; sharing the lookup is what keeps the two paths from drifting.
__device__ __forceinline__ void nvfp4_codebook_words8(unsigned packed,
                                                      unsigned words[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x0e000e00u;
  if (kNvfp4CodebookIsE2M1) {
    // Verbatim from dequant_e2m1x8. Do not reorder: the shipped accuracy
    // baseline and every parity test in this tree depend on it.
    words[0] = ((packed << 12) & kSign) | ((packed << 9) & kExponentMantissa);
    words[1] = ((packed << 8) & kSign) | ((packed << 5) & kExponentMantissa);
    words[2] = ((packed << 4) & kSign) | ((packed << 1) & kExponentMantissa);
    words[3] = (packed & kSign) | ((packed >> 3) & kExponentMantissa);
    return;
  }

  // Table path. words[i] holds nibble i in its low half and nibble i+4 in its
  // high half -- the pairing the bit trick above produces. The sign is already
  // in the entry, so there is no separate sign handling to keep consistent.
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    const unsigned low =
        static_cast<unsigned>(kNvfp4CodebookHalfBits[packed & 0xfu]);
    const unsigned high =
        static_cast<unsigned>(kNvfp4CodebookHalfBits[(packed >> 16) & 0xfu]);
    packed >>= 4;
    words[index] = low | (high << 16);
  }
}

// Decodes eight packed nibbles into four half2 lanes and applies the group
// scale. `packed` holds nibble 0 in the low bits, matching the NVFP4 tensor
// layout every call site already uses.
__device__ __forceinline__ void nvfp4_codebook_decode8(unsigned packed,
                                                       half2 scale,
                                                       half2 out[4]) {
  unsigned words[4];
  nvfp4_codebook_words8(packed, words);
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    out[index] = __hmul2(*reinterpret_cast<const half2*>(&words[index]), scale);
  }
}

// Uploads a codebook to every translation unit that included this header.
// `half_bits` must already carry the 2^-14 factor;
// vllm/model_executor/layers/nvfp4_codebook.py derives them from the trained
// magnitudes and validates them. Passing the identity table with
// is_e2m1_identity = true restores the bit-trick path.
//
// Returns the number of slots written, and throws if any of them failed or
// reads back wrong. A caller that got fewer slots than it expected has a TU
// that decoded with a stale table, which is exactly the failure this design is
// built to make impossible to miss.
//
// Must run once per process before CUDA graph capture: constant memory cannot
// be rewritten while a graph is capturing.
inline int nvfp4_codebook_upload(const unsigned short half_bits[16],
                                 bool is_e2m1_identity) {
  const unsigned short kIdentity[16] = {NVFP4_CODEBOOK_IDENTITY};
  int written = 0;
  for (codebook_detail::Node* node = *codebook_detail::Head(); node;
       node = node->next) {
    cudaError_t table = cudaMemcpyToSymbol(node->table, half_bits,
                                           sizeof(unsigned short) * 16);
    cudaError_t flag =
        cudaMemcpyToSymbol(node->flag, &is_e2m1_identity, sizeof(bool));
    if (table != cudaSuccess || flag != cudaSuccess) {
      if (table != cudaSuccess) {
        throw std::runtime_error(std::string("nvfp4 codebook: cudaMemcpyToSymbol "
                                             "for the table failed: ") +
                                 cudaGetErrorString(table));
      }
      throw std::runtime_error(std::string("nvfp4 codebook: cudaMemcpyToSymbol "
                                           "for the flag failed: ") +
                               cudaGetErrorString(flag));
    }
    // Read back rather than trust the copy. A half-applied codebook means the
    // weights were requantised against levels the kernel is not using, which is
    // far worse than no codebook at all.
    unsigned short check[16];
    bool check_flag = false;
    if (cudaMemcpyFromSymbol(check, node->table, sizeof(check)) !=
            cudaSuccess ||
        cudaMemcpyFromSymbol(&check_flag, node->flag, sizeof(bool)) !=
            cudaSuccess) {
      throw std::runtime_error("nvfp4 codebook: read-back failed");
    }
    if (check_flag != is_e2m1_identity ||
        std::memcmp(check, half_bits, sizeof(check)) != 0 ||
        (!is_e2m1_identity &&
         std::memcmp(check, kIdentity, sizeof(check)) == 0)) {
      throw std::runtime_error(
          "nvfp4 codebook: a decoder's table does not match what was uploaded");
    }
    ++written;
  }
  if (written == 0) {
    throw std::runtime_error(
        "nvfp4 codebook: no decoder registered; the codebook would be ignored");
  }
  return written;
}

}  // namespace sm70
}  // namespace vllm
