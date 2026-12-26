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

from vllm.model_executor.layers.vaq import (
    DECODE_CHUNK_ITEMS,
    VaqContainer,
    VaqError,
    VaqPayload,
    _decode_chunk_rows,
    decode_scale,
    unpack_bits,
    unpack_fixed,
)

# Rows per pass when building the row offset table. The index stream is unpacked
# into int64, so an unbounded pass on a fused expert (655,360 rows x 640
# sub-chunks) would need 3.4 GB of temporaries to derive a 5 MB table.
OFFSET_CHUNK_ROWS = 4096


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


class VaqResident:
    """One packed weight, resident in its compressed form."""

    __slots__ = (
        "codes",
        "index",
        "scale",
        "meta",
        "spec",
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
    )

    def __init__(
        self,
        name: str,
        payload: VaqPayload,
        container: VaqContainer,
        shape: tuple[int, ...],
    ) -> None:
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

        self.row_bits, self._total_code_bits = _row_offsets(self.index, spec, m, k)
        slack = (int(self.codes.numel()) << 3) - self._total_code_bits
        if not 0 <= slack < 8:
            raise VaqError(
                f"{name}: row offsets end {slack} bits from the end of the "
                f"{int(self.codes.numel()) << 3}-bit code stream; the index and "
                f"code streams disagree"
            )

    # -- size ------------------------------------------------------------------

    def stream_bytes(self) -> int:
        return int(
            self.codes.numel()
            + self.index.numel()
            + self.scale.numel()
            + self.meta.numel()
        )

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

    # -- decode ----------------------------------------------------------------

    def decode_rows(
        self,
        r0: int,
        r1: int,
        out_dtype: torch.dtype = torch.float16,
        chunk_items: int | None = None,
    ) -> torch.Tensor:
        """Dense ``[r1 - r0, k]`` for rows ``[r0, r1)``. Mirrors ``dequant``.

        Walks row chunks for the same reason ``dequant`` does: ``unpack_bits``
        builds one int64 per item, so an unbounded range on a fused expert bank
        (512x1280x2560 = 1.68B items) asks for 12.5 GiB in a single
        allocation. Row chunks are cheaper here than in ``dequant`` because
        ``row_bits`` already maps a row straight to its bit position, so no
        state has to be carried between chunks.
        """
        if not (0 <= r0 <= r1 <= self.m):
            raise VaqError(f"row range [{r0}, {r1}) outside [0, {self.m})")
        spec = self.spec
        if r1 == r0:
            return torch.empty((0, self.k), dtype=out_dtype, device=self.codes.device)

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
