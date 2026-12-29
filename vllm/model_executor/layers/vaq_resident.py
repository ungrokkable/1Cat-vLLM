# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed VAQ weights held resident, decodable a row-range at a time.

`vaq.dequant` rebuilds a whole weight at load time and hands the model a dense
tensor, which is exactly why VAQ as shipped saves disk and not VRAM: the
compressed streams are freed the moment they are expanded, so the device ends up
holding a full-width weight anyway. This module inverts which representation is
primary. The four streams *are* the resident weight, and dense values exist only
inside an explicit :meth:`VaqResident.decode_rows` call whose output the caller
owns and can release.

Why row ranges are the right unit
---------------------------------
Two of the three streams are fixed-width and so address in constant time:

* ``index`` -- ``spec.idx`` bits per sub-chunk, so sub-chunk ``i`` starts at bit
  ``i * idx``.
* ``scale`` -- ``spec.Q`` bits per block of ``S`` items, so block ``b`` starts at
  bit ``b * Q``.

``codes`` is the awkward one: item ``i``'s bit position is the sum of every
preceding item's width, and widths vary per sub-chunk, so there is no closed
form. A row-aligned tile needs only one prefix sum per row, which is computed
once and kept; addressing *inside* a row would need one per block, which is
40x the table for a 2560-wide tensor and is left to the fused-GEMM stage.

For fused MoE that row granularity is not a limitation but the whole point. A
``[512, 1280, 2560]`` expert bank is 3.36 GB dense in fp16, but the router
selects a handful of experts per token, so decoding one expert's 1280 rows into
a 6.5 MB scratch and calling an ordinary grouped GEMM on it keeps 511/512ths of
the bank compressed at all times.

Bit-exactness
-------------
``decode_rows`` mirrors ``vaq.dequant`` term for term, in the same dtypes and the
same order, so a row-range decode and a whole-tensor decode produce identical
bits. That is the property the tests assert, and it is what lets the fused
kernel added later be checked against this as its reference.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.vaq import (
    DECODE_CHUNK_ITEMS,
    STREAM_PAD,
    VaqContainer,
    VaqError,
    VaqPayload,
    _decode_chunk_rows,
    _resolve_row_ops,
    decode_scale,
    unpack_bits,
    unpack_fixed,
)

logger = init_logger(__name__)

# Rows per pass when building the row offset table. The index stream is unpacked
# into int64, so an unbounded pass on a fused expert (655,360 rows x 640
# sub-chunks) would need 3.4 GB of temporaries to derive a 5 MB table.
OFFSET_CHUNK_ROWS = 4096

# Set False for the rest of the process if the fused row kernel is ever caught
# disagreeing with the reference below. Mirrors vaq._cuda_decode's policy: a
# kernel that cannot be trusted is dropped rather than trusted anyway.
_DEVICE_DECODE_OK = True
_DEVICE_DECODE_CHECKED = False

# The fused GEMV is instantiated per token count, so those counts are fixed by
# the build rather than chosen here. See vaq_rows_sm70.cu.
GEMV_TOKEN_COUNTS = (1, 2, 4, 8)
GEMV_MAX_TOKENS = max(GEMV_TOKEN_COUNTS)

# Retired separately from the row decoder: a GEMV can be wrong for reasons a
# plain decode is not (accumulator layout, token stride), and losing it should
# not cost the decode path that is known good.
_DEVICE_GEMV_OK = True
_DEVICE_GEMV_CHECKED = False

# Each device path verifies itself against the reference exactly once per
# process, on the first range that happens to decode. A checkpoint can carry
# more than one container spec -- this one holds (3:1),(4:3) for the experts and
# (6:2),(7:2) for attention, with different scale-code widths -- and one passing
# check says nothing about a spec it never exercised. VAQ_FORCE_REFERENCE retires
# the kernels up front, which separates "the kernel is wrong for this spec" from
# "the weight or the shard is wrong" without changing the weights, the placement
# or the parallel layout. Scoping it to named containers matters in practice:
# retiring the expert kernels too makes a boot so slow the window expires
# before it can answer anything.
_FORCE_REF_SCOPE: frozenset[str] | None = None
_FORCED_LOGGED: set[str] = set()


def _parse_force_reference(raw: str) -> frozenset[str] | None:
    """None when off; a set of container names when on; empty set means all.

    Returning one value rather than an `(all, names)` pair is deliberate: the
    first version did, and `"attn"` came back as `all=True, names={"attn"}`,
    which every consumer read as "force everything" -- so scoping silently
    forced the experts too, which is both the wrong experiment and the one that
    makes a boot too slow to finish.
    """
    raw = (raw or "").strip()
    if raw in ("", "0", "off", "false", "False"):
        return None
    if raw in ("1", "on", "true", "True", "all"):
        return frozenset()
    names = frozenset(p.strip() for p in raw.split(",") if p.strip())
    return names or None


_FORCE_REF_SCOPE = _parse_force_reference(envs.VAQ_FORCE_REFERENCE)


def _forced_reference(container_name: str | None) -> bool:
    """True when the device kernels are off for this container by request.

    Logged once per container: the serve decodes tens of thousands of weights,
    and a reader of the log has to be able to tell a deliberate switch from a
    kernel that retired itself, which returns the same value by a different
    route.
    """
    scope = _FORCE_REF_SCOPE
    if scope is None:
        return False
    if scope and container_name not in scope:
        return False
    key = container_name or "*"
    if key not in _FORCED_LOGGED:
        _FORCED_LOGGED.add(key)
        logger.info(
            "VAQ: VAQ_FORCE_REFERENCE=%s disables the sm70 kernels for container "
            "%r; using the torch reference decode and a plain matmul there",
            "all" if not scope else ",".join(sorted(scope)),
            key,
        )
    return True


def _row_offsets(index: torch.Tensor, spec: Any, m: int, k: int):
    """Bit position in the code stream at the start of every row.

    Returns ``(int64[m + 1], total_bits)``. Derived, not stored: the container
    does not carry it, so adding it costs no re-conversion and cannot drift from
    the index stream it comes from.

    Chunked because the index stream unpacks to int64 -- an unbounded pass on a
    fused expert (655,360 rows x 640 sub-chunks) would need 3.4 GB of temporaries
    to derive a 5 MB table.
    """
    spr = k // spec.N
    widths = torch.tensor(
        list(spec.width_of_curve), dtype=torch.long, device=index.device
    )
    off = torch.zeros(m + 1, dtype=torch.long, device=index.device)
    for r0 in range(0, m, OFFSET_CHUNK_ROWS):
        r1 = min(m, r0 + OFFSET_CHUNK_ROWS)
        nc = (r1 - r0) * spr
        curve = unpack_fixed(index, spec.idx, nc, bit_offset=r0 * spr * spec.idx)
        off[r0 + 1 : r1 + 1] = widths[curve].view(r1 - r0, spr).sum(dim=1) * spec.N
        del curve
    off.cumsum_(dim=0)
    return off, int(off[m].item())


def _checked_row_bits(
    row_bits: torch.Tensor, dev: torch.device, m: int, name: str
) -> torch.Tensor:
    """Validate a caller-supplied offset table before trusting it as this one.

    Cheap on purpose -- a dtype, a length and a device. The expensive question,
    whether the table actually matches the code stream, is the slack test the
    caller performs right after.
    """
    if row_bits.dtype != torch.long:
        raise VaqError(
            f"{name}: a supplied row_bits table must be int64, got {row_bits.dtype}"
        )
    if row_bits.numel() != m + 1:
        raise VaqError(
            f"{name}: a supplied row_bits table covers {row_bits.numel() - 1} "
            f"rows, this resident has {m}"
        )
    if row_bits.device != dev:
        raise VaqError(
            f"{name}: row_bits is on {row_bits.device} but the streams are on {dev}"
        )
    return row_bits.contiguous()


def _extract_bits(
    buf: torch.Tensor, b0: int, b1: int
) -> torch.Tensor:
    """Bits ``[b0, b1)`` of an LSB-first stream, re-aligned to start at bit 0.

    This is what tensor parallelism needs: a rank owning rows ``[r0, r1)`` must
    end up holding only those rows' bytes, or sharding saves no VRAM and the
    whole exercise is pointless. Re-alignment matters as much as the cut -- the
    decoder starts every stream at bit 0, so a slice that merely offsets into
    the parent would have to carry the offset everywhere.

    The tail byte is masked rather than left holding whatever followed the
    range. Unmasked, two ranks slicing the same tensor would disagree on a byte
    that is never decoded, and any later comparison of packed streams -- for a
    checksum, or for a re-shard -- would report a difference that is not one.
    """
    if buf.dtype != torch.uint8:
        raise VaqError(f"bit streams are uint8, got {buf.dtype}")
    if not (0 <= b0 <= b1):
        raise VaqError(f"bad bit range [{b0}, {b1})")
    n = b1 - b0
    if n == 0:
        return torch.zeros(0, dtype=torch.uint8, device=buf.device)
    need = (b1 + 7) // 8
    if buf.numel() < need:
        raise VaqError(
            f"stream is {buf.numel()} bytes, {need} needed for bits [{b0}, {b1})"
        )

    s0 = b0 // 8
    sh = b0 % 8
    src = buf[s0:need]
    if sh == 0:
        out = src.clone()
    else:
        # One byte past the range is read to complete the final shifted byte.
        # Those bits are beyond b1 and get masked off below, so a zero is as
        # good as the real value and keeps the slice valid at end-of-stream.
        nxt = torch.cat(
            [
                src[1:],
                torch.zeros(1, dtype=torch.uint8, device=buf.device),
            ]
        )
        a = src.to(torch.int16)
        b = nxt.to(torch.int16)
        out = ((a >> sh) | ((b << (8 - sh)) & 0xFF)).to(torch.uint8)

    out = out[: (n + 7) // 8]
    spare = out.numel() * 8 - n
    if spare:
        # 0xFF with the top `spare` bits cleared. Not torch.ones(): that is the
        # value 1, and ANDing a whole stream with it leaves every byte's low bit
        # and nothing else, which decodes to plausible-looking garbage.
        out[-1] = out[-1] & (0xFF >> spare)
    return out.contiguous()


def slice_packed(
    payload: VaqPayload,
    spec: Any,
    m: int,
    k: int,
    r0: int,
    r1: int,
    row_bits: torch.Tensor | None = None,
) -> VaqPayload:
    """Rows ``[r0, r1)`` of a packed tensor, still packed.

    The three streams cut at different places. The code stream's row boundaries
    are irregular because widths vary, so ``row_bits`` is the only thing that
    knows where they are and has to be derived over the whole tensor first. The
    index stream is ``idx`` bits per sub-chunk and the scale stream ``Q`` bits
    per block of ``S`` items, so both land on exact multiples of ``k / N`` and
    ``k / S`` per row respectively -- conflating the two is easy and produces a
    scale stream that is too short by the ratio ``S / N``.

    ``meta`` is copied whole. It is five bytes and holds the scale family and
    base, which describe the tensor's encoding rather than any particular rows.

    Pass ``row_bits`` when cutting several ranges out of one tensor. Deriving it
    costs a full pass over the index stream, which is negligible on a 48-row
    fixture and about eight seconds on a ``[512, 1280, 2560]`` expert bank --
    enough to turn loading a model into a fourteen-hour job, since an expert
    bank is cut once per expert.
    """
    if not (0 <= r0 <= r1 <= m):
        raise VaqError(f"row range [{r0}, {r1}) outside [0, {m})")
    if row_bits is None:
        row_bits, _ = _row_offsets(payload.index, spec, m, k)
    spr = k // spec.N
    bpr = k // spec.S
    codes = _extract_bits(
        payload.codes, int(row_bits[r0]), int(row_bits[r1])
    )
    index = _extract_bits(
        payload.index, r0 * spr * spec.idx, r1 * spr * spec.idx
    )
    scale = _extract_bits(
        payload.scale, r0 * bpr * spec.Q, r1 * bpr * spec.Q
    )
    return VaqPayload(codes, index, scale, payload.meta.clone())


class VaqResident:
    """One packed weight, resident in its compressed form."""

    __slots__ = (
        "codes",
        "index",
        "scale",
        "meta",
        "spec",
        "container",
        "shape",
        "m",
        "k",
        "levels",
        "level_offsets",
        "widths",
        "row_bits",
        "base",
        "family",
        "name",
        "_total_code_bits",
        "_pad_len",
        "_scale_tab",
    )

    def __init__(
        self,
        name: str,
        payload: VaqPayload,
        container: VaqContainer,
        shape: tuple[int, ...],
        row_bits: torch.Tensor | None = None,
        total_code_bits: int | None = None,
    ) -> None:
        """``row_bits`` carries an already-derived offset table.

        Deriving it is a full pass over the index stream, which is fine once and
        ruinous repeated: an expert bank is cut into 128 residents per tensor per
        layer, and a resident built on the device from a host resident that
        already knows its own offsets would otherwise re-derive them on the GPU.
        That pass unpacks the index to int64 in ``OFFSET_CHUNK_ROWS`` chunks, so
        it transiently wants tens of megabytes per resident -- which is exactly
        the allocation that tips a nearly-full card over.

        Passing the table skips the derivation, not the check. The slack test
        below still compares the table against the code stream, so a resident
        whose offsets and bytes disagree still fails here. What it no longer
        catches is an index stream cut wrong in a way that leaves the code stream
        looking right -- and on the path that passes a table, the host resident
        it came from already ran that check on the same bytes.

        ``total_code_bits`` avoids a device read of ``row_bits[m]``, which would
        be a host sync per resident on the load path.
        """
        shape = tuple(int(d) for d in shape)
        if len(shape) < 2:
            raise VaqError(f"{shape}: VAQ stores matrices or fused stacks of them")
        spec = container.spec
        m, k = int(math.prod(shape[:-1])), shape[-1]
        if k % spec.S:
            raise VaqError(
                f"{'x'.join(map(str, shape))}: trailing dim is not a "
                f"multiple of S={spec.S}"
            )

        dev = payload.codes.device
        self.name = name
        self.spec = spec
        # Kept so a slice can be built into a resident of its own without the
        # caller threading the container through; the level tables below are the
        # container's own cached tensors, so this costs a reference.
        self.container = container
        self.shape = shape
        self.m, self.k = m, k
        self.codes = payload.codes
        self.index = payload.index
        self.scale = payload.scale
        self.meta = payload.meta
        self.base = payload.base
        self.family = payload.family
        self.levels = container.level_table(dev, torch.float32)
        self.level_offsets = container.level_offsets(dev)
        self.widths = container.width_table(dev)

        if row_bits is None:
            self.row_bits, self._total_code_bits = _row_offsets(self.index, spec, m, k)
        else:
            self.row_bits = _checked_row_bits(row_bits, dev, m, name)
            self._total_code_bits = (
                int(self.row_bits[m])
                if total_code_bits is None
                else int(total_code_bits)
            )
        slack = (int(self.codes.numel()) << 3) - self._total_code_bits
        if not 0 <= slack < 8:
            raise VaqError(
                f"{name}: row offsets end {slack} bits from the end of the "
                f"{int(self.codes.numel()) << 3}-bit code stream; the index and "
                f"code streams disagree"
            )
        # Lengths of the three streams once the kernels' over-read padding is
        # appended, or None while they are still unpadded. See _device_streams.
        self._pad_len: dict[str, int] | None = None
        self._scale_tab: torch.Tensor | None = None

    # -- size ------------------------------------------------------------------

    @property
    def total_code_bits(self) -> int:
        """Bits of code stream this resident occupies. Known without a device read."""
        return self._total_code_bits

    @property
    def _streams(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """The three bit streams, keyed as ``_pad_len`` keys them.

        ``meta`` is deliberately absent: it is a small header the kernels read in
        full, never streamed past the end, so it is never padded.
        """
        return (
            ("codes", self.codes),
            ("index", self.index),
            ("scale", self.scale),
        )

    def stream_bytes(self) -> int:
        return (
            sum(self._exact(name, t).numel() for name, t in self._streams)
            + self.meta.numel()
        )

    def _exact(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """A stream with the kernels' over-read padding taken back off.

        ``_device_streams`` may have replaced the stream with a padded copy, so
        anything that reasons about the payload's *length* -- this size report,
        the payload a slice is cut from -- has to look through it. Anything that
        passes an explicit item count or bit offset (both decoders) need not,
        which is why the padding is harmless where it is.
        """
        if self._pad_len is None:
            return t
        return t.narrow(0, 0, self._pad_len[name])

    def resident_bytes(self) -> int:
        """Everything this weight keeps on device, including the offset table."""
        return (
            self.stream_bytes()
            + int(self.row_bits.numel()) * self.row_bits.element_size()
        )

    def dense_bytes(self, dtype: torch.dtype = torch.float16) -> int:
        return (
            int(self.m)
            * self.k
            * (2 if dtype in (torch.float16, torch.bfloat16) else 4)
        )

    def bits_per_param(self) -> float:
        return 8.0 * self.resident_bytes() / (self.m * self.k)

    def compression(self, dtype: torch.dtype = torch.float16) -> float:
        return self.dense_bytes(dtype) / self.resident_bytes()

    def __repr__(self) -> str:
        return (
            f"VaqResident({self.name} {'x'.join(map(str, self.shape))} "
            f"spec={self.spec} {self.bits_per_param():.4f} b/p "
            f"{self.compression():.2f}x vs fp16)"
        )

    @property
    def payload(self) -> VaqPayload:
        """The four streams, as the payload this resident was built from.

        Reconstructed rather than stored: the resident already holds exactly these
        tensors, so this is four references, and keeping it a property means there
        is no second copy of the streams to fall out of step with the first.

        Narrowed rather than handed straight back, because the streams may have
        been replaced by padded copies. ``slice`` cuts a new resident out of this,
        and a resident whose code stream ran 16 bytes long would fail its own
        slack test for reasons that have nothing to do with the checkpoint.
        """
        codes, index, scale = (
            self._exact(name, t) for name, t in self._streams
        )
        return VaqPayload(codes, index, scale, self.meta)

    # -- sub-ranges ------------------------------------------------------------

    def slice(self, r0: int, r1: int) -> "VaqResident":
        """A resident over rows ``[r0, r1)`` of this one, with its own streams.

        Row ranges are how a fused rank-3 tensor reaches a sharded world. A
        ``[512, 1280, 2560]`` gate/up bank is 655360 rows and expert *e* is rows
        ``[1280*e, 1280*(e+1))``; the gate/up split is another row range on top
        of that. Rows cut exactly, so the result is a first-class
        ``VaqResident`` that decodes, reports its size, and can be sliced again.

        It does NOT alias the parent's storage: it holds its own trimmed index
        and code streams, so the parent bank can be released once every expert
        has been cut out. That is the point -- an expert-parallel rank keeps its
        own experts and forgets the rest, rather than pinning all 512.

        The row offsets come from ``self.row_bits`` instead of being recomputed,
        rebased so the sub-resident's stream still starts at bit zero. Deriving
        them walks the index stream, and a fused bank is cut once per expert per
        tensor: 128 experts across 49 layers is ~7.6 s per derivation, which is
        most of a fourteen-hour load spent arriving at the same answer every
        time. Measured on the server, reusing the table took a 128-expert cut
        from 12.7 s to 0.1 s.

        What is *not* skipped is the agreement check. The sub-resident still
        compares its own code stream length against the last offset, so offsets
        and bytes that disagree still raise. Re-deriving over the slice's own
        index would additionally catch a mis-cut index stream, but that cut is
        ``_extract_bits`` with a per-row width that is a closed-form constant --
        and ``test_a_resident_slice_matches_one_that_recomputed_its_offsets``
        compares all four streams and the decode of a slice against a resident
        that did recompute, on every fixture tensor.
        """
        sub = slice_packed(
            self.payload,
            self.spec,
            self.m,
            self.k,
            r0,
            r1,
            row_bits=self.row_bits,
        )
        base = self.row_bits[r0]
        return VaqResident(
            f"{self.name}[{r0}:{r1}]",
            sub,
            self.container,
            (r1 - r0, self.k),
            row_bits=self.row_bits[r0 : r1 + 1] - base,
            total_code_bits=int(self.row_bits[r1]) - int(base),
        )

    # -- decode ----------------------------------------------------------------

    def _device_streams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three streams, padded once for the kernels' aligned reads.

        The padding is 16 bytes per stream. The cache that holds it is not:
        ``torch.cat`` returns a fresh allocation of the whole stream plus the
        pad, so caching it *beside* the originals would double what a resident
        retains. That is no rounding error here. A routed-expert bank is cut
        into 128 residents per tensor per layer and each one decodes on the
        first step that routes to it, so "48 bytes" shows up ~384 times per
        layer -- about the size of the bank over again -- and it shows up while
        serving, after the memory profile has been taken and the KV cache sized
        against whatever was left. The first such growth is what tipped a card
        over at 2 MiB with 3 GiB of reserved-but-unallocated fragments.

        So the padded copy *replaces* the streams instead of shadowing them, and
        the true lengths are recorded so ``payload`` and ``stream_bytes`` still
        see the payload rather than the slack. Retention rises by 48 bytes
        rather than by 100%.

        Still lazy: a resident that only ever decodes on CPU should not pay for
        padding it will never read.
        """
        if self._pad_len is not None:
            return self.codes, self.index, self.scale
        self._pad_len = {name: t.numel() for name, t in self._streams}
        padded = {
            name: torch.cat(
                [
                    t.contiguous(),
                    torch.zeros(STREAM_PAD, dtype=torch.uint8, device=t.device),
                ]
            )
            for name, t in self._streams
        }
        self.codes, self.index, self.scale = (
            padded["codes"],
            padded["index"],
            padded["scale"],
        )
        return self.codes, self.index, self.scale

    def _device_tables(self) -> tuple[torch.Tensor, ...]:
        """The four lookup tables, cast to the dtypes the kernels want.

        Cached because ``apply`` reaches for them on every decode step, and a
        ``.to`` that turns out to be a no-op is still Python on the fastest path
        in the server.
        """
        return (
            self.row_bits,
            self.levels.to(torch.float32),
            self.level_offsets.to(torch.int32),
            self.widths.to(torch.int32),
            self._device_scale_table(),
        )

    def _device_scale_table(self) -> torch.Tensor:
        """``decode_scale`` over every code, so no exp2 appears in the kernel.

        Keeping the transcendental on this side is what makes bit-exactness
        achievable at all: the kernel cannot round differently from torch if it
        never evaluates the function, and it stays correct under a build that
        enables ``-ftz``, which would otherwise flush VAQ's subnormal levels.
        """
        if self._scale_tab is None:
            codes = torch.arange(
                1 << self.spec.Q, dtype=torch.long, device=self.codes.device
            )
            self._scale_tab = decode_scale(
                self.base, self.family, codes, self.spec.Q
            ).to(torch.float32)
        return self._scale_tab

    def decode_rows_on_device(self, r0: int, r1: int) -> torch.Tensor | None:
        """Row-range decode through the sm_70 kernels, or None to use torch.

        The first range a process decodes is decoded by both paths and compared,
        and any disagreement retires the kernel for the rest of the process. A
        kernel that cannot launch at all retires the same way -- the op being
        registered only proves the build has it. Packed residency puts this code
        on the path that produces the numbers a model is computed from, so it
        fails closed -- the same bargain ``vaq._cuda_decode`` strikes for the
        whole-tensor kernel.
        """
        global _DEVICE_DECODE_OK, _DEVICE_DECODE_CHECKED

        if _forced_reference(getattr(self.container, "name", None)):
            return None

        ops = _resolve_row_ops()
        if ops is None or not _DEVICE_DECODE_OK:
            return None
        if not self.codes.is_cuda or self.codes.device.type != "cuda":
            return None
        decode_rows_op, _ = ops

        if not _DEVICE_DECODE_CHECKED:
            _DEVICE_DECODE_CHECKED = True
            ref = self._decode_rows_torch(r0, r1, torch.float16)
            try:
                out = self._rows_kernel(decode_rows_op, r0, r1)
            except Exception as exc:
                # The op being registered says the build has the kernel, not that
                # this card can execute it -- the shipped _C carries sm_70 cubins
                # and nothing else. Every card here is sm_70, so this should never
                # fire; when it does, the alternative is a fatal crash on the
                # first decode a packed weight is asked for.
                _DEVICE_DECODE_OK = False
                logger.warning(
                    "VAQ: the sm70 row decode cannot run on %s (%s: %s); using "
                    "the torch decoder for the rest of this process",
                    self.codes.device,
                    type(exc).__name__,
                    exc,
                )
                return None
            if not bool(torch.equal(out, ref)):
                n = int((out != ref).sum())
                logger.warning(
                    "VAQ: the sm70 row decode disagrees with the reference on "
                    "%d/%d entries of %s; using the torch decoder for the rest "
                    "of this process",
                    n,
                    out.numel(),
                    self.name,
                )
                _DEVICE_DECODE_OK = False
                return None
            logger.info("VAQ: sm70 row decode matches the reference decoder")
            return out
        return self._rows_kernel(decode_rows_op, r0, r1)

    def _rows_kernel(self, decode_rows_op: Any, r0: int, r1: int) -> torch.Tensor:
        """The row-range kernel itself, with this resident's streams and tables."""
        spec = self.spec
        codes, index, scale = self._device_streams()
        return decode_rows_op(
            codes,
            index,
            scale,
            self.row_bits,
            self.levels.to(torch.float32),
            self.level_offsets.to(torch.int32),
            self.widths.to(torch.int32),
            self._device_scale_table(),
            self._total_code_bits,
            self.m,
            self.k,
            spec.N,
            spec.S,
            spec.K,
            spec.idx,
            spec.Q,
            r0,
            r1 - r0,
        )

    def decode_rows(
        self,
        r0: int,
        r1: int,
        out_dtype: torch.dtype = torch.float16,
        chunk_items: int | None = None,
    ) -> torch.Tensor:
        """Dense ``[r1 - r0, k]`` for rows ``[r0, r1)``.

        Uses the fused kernel when the build has it, and the torch decoder
        otherwise; the two are bit-identical, which is the entire point. An
        explicit ``chunk_items`` asks for the bounded torch walk and gets it, so a
        caller testing the chunking behaviour is not silently given the kernel.
        """
        if not (0 <= r0 <= r1 <= self.m):
            raise VaqError(f"row range [{r0}, {r1}) outside [0, {self.m})")
        if r1 == r0:
            return torch.empty((0, self.k), dtype=out_dtype, device=self.codes.device)
        if chunk_items is None and out_dtype == torch.float16:
            got = self.decode_rows_on_device(r0, r1)
            if got is not None:
                return got
        return self._decode_rows_torch(r0, r1, out_dtype, chunk_items)

    def _decode_rows_torch(
        self,
        r0: int,
        r1: int,
        out_dtype: torch.dtype = torch.float16,
        chunk_items: int | None = None,
    ) -> torch.Tensor:
        """The reference decoder. Mirrors ``dequant`` term for term.

        Walks row chunks for the same reason ``dequant`` does: ``unpack_bits``
        builds one int64 per item, so an unbounded range on a fused expert bank
        (512x1280x2560 = 1.68B items) asks for 12.5 GiB in a single
        allocation. Row chunks are cheaper here than in ``dequant`` because
        ``row_bits`` already maps a row straight to its bit position, so no
        state has to be carried between chunks.
        """
        spec = self.spec
        spr = self.k // spec.N
        bpr = self.k // spec.S
        rows = _decode_chunk_rows(
            r1 - r0, self.k, DECODE_CHUNK_ITEMS if chunk_items is None else chunk_items
        )
        out = torch.empty(
            (r1 - r0, self.k), dtype=torch.float32, device=self.codes.device
        )

        for a in range(r0, r1, rows):
            b = min(r1, a + rows)
            nc = (b - a) * spr

            curve = unpack_fixed(
                self.index, spec.idx, nc, bit_offset=a * spr * spec.idx
            )
            if nc and int(curve.max()) >= spec.K:
                raise VaqError(
                    f"{self.name}: index stream names a curve outside the spec"
                )

            item_width = self.widths[curve].repeat_interleave(spec.N)
            codes = unpack_bits(
                self.codes,
                item_width,
                (b - a) * self.k,
                bit_offset=int(self.row_bits[a]),
            )
            mag_idx = codes & ((1 << (item_width - 1)) - 1)
            neg = (codes >> (item_width - 1)).bool()
            starts = self.level_offsets[curve].repeat_interleave(spec.N)
            levels = self.levels[starts + mag_idx]
            levels = torch.where(neg, -levels, levels)

            # scale is fixed-width, so unpacking just these blocks is the same
            # arithmetic as slicing the whole-tensor result.
            scode = unpack_fixed(
                self.scale, spec.Q, (b - a) * bpr, bit_offset=a * bpr * spec.Q
            )
            scale = decode_scale(self.base, self.family, scode, spec.Q)

            out[a - r0 : b - r0] = (levels.view(-1, spec.S) * scale.unsqueeze(1)).view(
                b - a, self.k
            )
            del curve, item_width, codes, mag_idx, neg, starts, levels, scode, scale

        return out.to(out_dtype)

    def decode(self, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Whole weight as ``[*shape]``. Present for comparison against ``dequant``."""
        return self.decode_rows(0, self.m, out_dtype).view(self.shape)

    # -- compute ---------------------------------------------------------------

    def gemv(self, act: torch.Tensor) -> torch.Tensor | None:
        """``act @ W.T`` from the codes without ever forming ``W``, or None.

        Returning None is a normal answer, not a failure: it means "use
        ``decode_rows`` and an ordinary GEMM". The kernel only exists for a few
        token counts, only runs on CUDA, and is retired for the process the first
        time it disagrees with the reference -- the same bargain
        :meth:`decode_rows_on_device` strikes.

        The token count is padded up to one of ``{1, 2, 4, 8}`` rather than
        refused. Speculative decoding makes a batch of three or five tokens
        routine, and the alternative -- routing those batches through a full
        dense decode of the weight -- would make the common case slower than the
        rare one.

        The one-time check compares against a dense matmul, so it is a tolerance
        comparison and not the bit-exact one ``decode_rows`` gets: the kernel
        accumulates in fp32 in its own order, and no reordering of a reduction
        reproduces torch's. What it does catch is the failure that matters, which
        is a kernel reading the wrong stream.
        """
        global _DEVICE_GEMV_OK, _DEVICE_GEMV_CHECKED

        if _forced_reference(getattr(self.container, "name", None)):
            return None

        ops = _resolve_row_ops()
        if ops is None or not _DEVICE_GEMV_OK:
            return None
        gemv_op = ops[1]

        if not self.codes.is_cuda or act.device != self.codes.device:
            return None
        m_tokens = int(act.shape[0])
        if m_tokens == 0 or m_tokens > GEMV_MAX_TOKENS:
            return None
        if act.dtype != torch.float16:
            return None

        pad = 8
        if m_tokens <= 1:
            pad = 1
        elif m_tokens <= 2:
            pad = 2
        elif m_tokens <= 4:
            pad = 4
        if pad != m_tokens:
            wide = act.new_zeros((pad, act.shape[1]))
            wide[:m_tokens] = act
            act = wide
        if not act.is_contiguous():
            act = act.contiguous()

        spec = self.spec
        codes, index, scale = self._device_streams()

        def _run() -> torch.Tensor:
            return gemv_op(
                codes,
                index,
                scale,
                *self._device_tables(),
                act,
                self._total_code_bits,
                self.m,
                self.k,
                spec.N,
                spec.S,
                spec.K,
                spec.idx,
                spec.Q,
                0,
                self.m,
            )

        if not _DEVICE_GEMV_CHECKED:
            _DEVICE_GEMV_CHECKED = True
            ref = self.decode_rows(0, self.m, torch.float16).to(torch.float32)
            ref = act.to(torch.float32) @ ref.T
            scale_out = ref.abs().amax().clamp_(min=1.0)
            try:
                out = _run()
            except Exception as exc:
                # The same bargain as decode_rows_on_device: a kernel that cannot
                # launch retires itself rather than aborting the run.
                _DEVICE_GEMV_OK = False
                logger.warning(
                    "VAQ: the sm70 GEMV cannot run on %s (%s: %s); using decode "
                    "+ GEMM for the rest of this process",
                    self.codes.device,
                    type(exc).__name__,
                    exc,
                )
                return None
            err = (out - ref).abs().amax()
            if not bool(torch.isfinite(out).all()) or float(err) > 2e-2 * float(scale_out):
                logger.warning(
                    "VAQ: the sm70 GEMV disagrees with a dense matmul on %s "
                    "(max abs err %.3g vs scale %.3g); using decode + GEMM for "
                    "the rest of this process",
                    self.name,
                    float(err),
                    float(scale_out),
                )
                _DEVICE_GEMV_OK = False
                return None
            logger.info("VAQ: sm70 GEMV matches a dense matmul on %s", self.name)
        else:
            out = _run()

        return out[:m_tokens] if pad != m_tokens else out
