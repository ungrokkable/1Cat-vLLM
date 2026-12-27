# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project
"""Load VAQ-packed weights out of a checkpoint.

WHAT VAQ IS
-----------
Variable Adaptive Quantization: a block-scaled quantizer whose *cost structure*
varies with the data. A tensor is a scale block (``S`` items, one scale) of
sub-chunks (``N`` items, one curve index) of items (one ``w_r``-bit code). Each
sub-chunk is routed by its own peak amplitude to one of ``K`` regions, and a
region names both how many curves it holds and how wide its codes are. Small
weights land on a narrow curve and cost 3 bits; the rare loud one lands on a
wide curve and costs 6. The average is what you pay, not the maximum.

A container is written ``(S, N, K: [(w0:k0), (w1:k1), ...])``. This build ships two:

    expert     (64, 4, 4: [(3:1), (4:3)])   4.3182 b/p  23.101 dB
    attention  (64, 4, 4: [(5:2), (6:2)])   6.0673 b/p  33.564 dB

WHAT THE DECODER NEEDS
----------------------
Three bit streams plus two scalars per tensor, and one shared table per container:

    scale stream  Q bits   x one per scale block
    index stream  idx bits x one per sub-chunk
        (idx = ceil(log2 K), SAME for every region)
    code stream   N*w_r bits x one per sub-chunk
        (w_r comes from the curve the index names)
    base (fp32) + family selector (1 byte) per tensor

The decoder never sees a threshold. It reads the index, which names a curve, which names
a width, which says how many bits the next ``N`` codes occupy. That is the whole trick:
the routing decision is already paid for by the index field, so adaptivity costs nothing
at decode time beyond one table lookup. ``Q`` is likewise not free -- it costs ``Q/S``
b/p -- but it is not tied to the region widths either. The default is ``max(max w_r, 5)
- 1``; a container may override it, and ``from_dict`` honours whatever the sidecar says.

FAIL CLOSED
-----------
Absent sidecar -> return None, the checkpoint is not VAQ and the caller proceeds as
today. Present but wrong in any way -> raise. A half-applied container decodes every
weight into noise without ever looking wrong, which is far worse than refusing to
start.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FORMAT_TAG = "vaq-v1"
SIDECAR_NAME = "vaq.json"

# The shared logarithmic scale-step family, in 1/step octaves per code. One byte per
# tensor picks an entry, so the per-block cost is just the Q-bit code. Encoder and
# decoder must agree exactly; changing this silently re-scales every checkpoint ever
# written.
SCALE_FAMILY: tuple[int, ...] = (20, 16, 13, 11, 9, 7, 6, 4)

# Guards a degenerate (all-zero) scale block and the routing statistic of a sub-chunk
# the scale code pushed entirely to zero. Both are far below any real weight.
LOG_FLOOR = 1e-38
STAT_FLOOR = 1e-12

# Encoder-only normalisation. It folds into `base`, so the decoder never sees it; it is
# recorded here so a re-encode of a shipped checkpoint reproduces its codes bit for bit.
MAX_TOP = 0.9053295469086033

# Streams as they appear in the checkpoint, appended to the weight's own name.
STREAM_SUFFIXES = ("vaq_codes", "vaq_index", "vaq_scale", "vaq_meta")
STREAM_ROLES = {
    "vaq_codes": "codes",
    "vaq_index": "index",
    "vaq_scale": "scale",
    "vaq_meta": "meta",
}

# A code spans at most this many bytes; the unpacker gathers that many and shifts.
# Widths above 8 are rejected outright rather than silently truncating.
MAX_CODE_WIDTH = 8

# The decode table is float32, so a level below this is subnormal there and has lost too
# many significant bits to reconstruct anything. torch exposes no constant for it.
_F32_MIN_NORMAL = 1.1754943508222875e-38

# Items per decode chunk. The reference decoder's intermediates are one int64 per item,
# so this is what bounds peak host memory at load time; see dequant. Overridable for
# testing the single-pass form, which must produce bit-identical output.
DECODE_CHUNK_ITEMS = int(os.environ.get("VAQ_DECODE_CHUNK_ITEMS", 1 << 23))


def _decode_chunk_rows(m: int, k: int, chunk_items: int) -> int:
    """Rows per chunk, so one chunk's working set stays bounded."""
    if not chunk_items:
        return m
    return max(1, min(m, int(chunk_items) // max(k, 1)))


class VaqError(ValueError):
    """A VAQ checkpoint is present and wrong. Never recoverable, so never a warning."""


# --------------------------------------------------------------------------------------
# spec
# --------------------------------------------------------------------------------------


class VaqSpec:
    """``(S, N, K: [(w0:k0), (w1:k1), ...])``, regions in order of increasing amplitude.

    `q` is the scale-code width. It defaults to the VAQ sec. 6 rule,
    `max(max w_r, 5) - 1`, but a checkpoint may carry it explicitly: what Q has
    to cover is the tensor population's dynamic range, which the rule does not
    measure. `from_dict` always passes the sidecar's value, so the rule only
    applies to specs built from a bare spec string.
    """

    __slots__ = (
        "S",
        "N",
        "regions",
        "K",
        "idx",
        "Q",
        "nsub_per_block",
        "region_of_curve",
        "width_of_curve",
        "curve_base",
    )

    def __init__(
        self, S: int, N: int, regions: list[tuple[int, int]], q: int | None = None
    ) -> None:
        regions = tuple((int(w), int(k)) for w, k in regions)
        if S <= 0 or N <= 0 or S % N:
            raise VaqError(f"VAQ spec needs S % N == 0, got S={S} N={N}")
        if not regions:
            raise VaqError("a VAQ spec needs at least one region")
        if any(w < 1 or k < 1 or w > MAX_CODE_WIDTH for w, k in regions):
            raise VaqError(
                f"VAQ region widths must be in 1..{MAX_CODE_WIDTH}, got {regions}"
            )
        if q is not None and int(q) < 2:
            raise VaqError(f"VAQ scale-code width must be >= 2, got {q}")
        widths = [w for w, _k in regions]
        if any(b <= a for a, b in zip(widths, widths[1:])):
            raise VaqError(f"VAQ regions must increase in width, got {regions}")

        self.S = int(S)
        self.N = int(N)
        self.regions = regions
        self.K = sum(k for _w, k in regions)
        # ceil, not int(): int(log2(3)) == 1, which would name a 3-curve region with one
        # bit.
        self.idx = int(math.ceil(math.log2(self.K) - 1e-9))
        self.Q = int(q) if q is not None else max(max(widths), 5) - 1
        self.nsub_per_block = self.S // self.N

        region_of: list[int] = []
        width_of: list[int] = []
        for ri, (w, k) in enumerate(regions):
            region_of.extend([ri] * k)
            width_of.extend([w] * k)
        self.curve_base = tuple([0] + list(_cumsum([k for _w, k in regions]))[:-1])
        self.region_of_curve = tuple(region_of)
        self.width_of_curve = tuple(width_of)

    def __str__(self) -> str:
        body = ", ".join(f"{w}:{k}" for w, k in self.regions)
        return f"({self.S}, {self.N}, {self.K}: [{body}])"

    def __repr__(self) -> str:
        return f"VaqSpec({self})"

    @property
    def rate_identity(self) -> str:
        return "b/p = idx/N + sum_r f_r*w_r + Q/S"

    def rate(self, fracs: list[float]) -> float:
        """Bits per parameter for region occupancies `fracs` -- the identity, not an
        estimate."""
        if len(fracs) != len(self.regions):
            raise VaqError(
                f"{self} has {len(self.regions)} regions, got {len(fracs)} fractions"
            )
        payload = sum(f * w for f, (w, _k) in zip(fracs, self.regions))
        return self.idx / self.N + payload + self.Q / self.S

    def to_dict(self) -> dict[str, Any]:
        return {
            "S": self.S,
            "N": self.N,
            "regions": [[w, k] for w, k in self.regions],
            "q": self.Q,
            "text": str(self),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> VaqSpec:
        # `q` is authoritative rather than re-derived: a container may carry a
        # scale-code width its region widths do not imply, and decoding it with
        # the rule's value would read the scale stream at the wrong stride and
        # corrupt every weight in the tensor.
        q = d.get("q")
        return VaqSpec(
            int(d["S"]),
            int(d["N"]),
            [(int(w), int(k)) for w, k in d["regions"]],
            q=None if q is None else int(q),
        )

    @staticmethod
    def parse(text: str, q: int | None = None) -> VaqSpec:
        """``"(64, 4, 4: [(3:1), (4:3)])"`` -> VaqSpec.

        The sidecar itself stores the structured form; this reads the spelling
        the format is specified in, so a hand-written manifest and the fitting
        tools' JSON agree with the loader. The declared ``K`` is checked rather
        than trusted -- a transcription slip in a region list should not silently
        change the rate.
        """
        body = str(text).strip().strip("()")
        head, sep, tail = body.partition(":")
        if not sep:
            raise VaqError(f"expected (S, N, K: [(w:k), ...]), got {text!r}")
        parts = [p.strip() for p in head.split(",")]
        if len(parts) != 3 or not all(p.lstrip("-").isdigit() for p in parts):
            raise VaqError(f"expected (S, N, K: [(w:k), ...]), got {text!r}")
        S, N, K = (int(p) for p in parts)
        pairs: list[tuple[int, int]] = []
        for chunk in tail.strip().lstrip("[").rstrip("]").split(")"):
            chunk = chunk.strip().strip(",").strip().strip("(").strip()
            if not chunk:
                continue
            w, wsep, k = chunk.partition(":")
            if not wsep or not w.strip().isdigit() or not k.strip().isdigit():
                raise VaqError(f"malformed region {chunk!r} in {text!r}")
            pairs.append((int(w.strip()), int(k.strip())))
        spec = VaqSpec(S, N, pairs, q=q)
        if spec.K != K:
            raise VaqError(f"{text} declares K={K} but its regions sum to {spec.K}")
        return spec

    @property
    def q_rule(self) -> int:
        """The Q the sec. 6 rule would produce, so an override is reportable."""
        return max(max(w for w, _k in self.regions), 5) - 1


def _cumsum(values: list[int]) -> list[int]:
    out, run = [], 0
    for v in values:
        run += v
        out.append(run)
    return out


# --------------------------------------------------------------------------------------
# container
# --------------------------------------------------------------------------------------


class VaqContainer:
    """Spec + curve tables + region thresholds: everything a tensor under it shares."""

    __slots__ = ("name", "spec", "curves", "thresholds", "note")

    def __init__(
        self,
        name: str,
        spec: VaqSpec,
        curves: list[list[float]],
        thresholds: list[float],
        note: str = "",
    ) -> None:
        self.name = name
        self.spec = spec
        if len(curves) != spec.K:
            raise VaqError(f"{name}: {len(curves)} curves for K={spec.K}")
        self.curves: list[tuple[float, ...]] = []
        for ci, raw in enumerate(curves):
            mags = tuple(float(v) for v in raw)
            want = 1 << (spec.width_of_curve[ci] - 1)
            if len(mags) != want:
                raise VaqError(
                    f"{name}: curve {ci} has {len(mags)} levels, width "
                    f"{spec.width_of_curve[ci]} needs {want}"
                )
            if any(not math.isfinite(v) for v in mags) or mags[0] < 0.0:
                raise VaqError(
                    f"{name}: curve {ci} levels must be finite and non-negative"
                )
            if any(b <= a for a, b in zip(mags, mags[1:])):
                raise VaqError(f"{name}: curve {ci} levels must strictly increase")
            self.curves.append(mags)
        if len(thresholds) != len(spec.regions) - 1:
            raise VaqError(
                f"{name}: need {len(spec.regions) - 1} thresholds, "
                f"got {len(thresholds)}"
            )
        self.thresholds = [float(t) for t in thresholds]
        self.note = note

    # -- serialisation -----------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        # "fp32" names the width the *decoder* uses, not the width the JSON is written
        # in: the numbers below are full-precision float64 and are rounded once, on
        # building the table.
        return {
            "spec": self.spec.to_dict(),
            "thresholds": self.thresholds,
            "curves": [list(c) for c in self.curves],
            "level_dtype": "fp32",
            "note": self.note,
        }

    @staticmethod
    def from_dict(name: str, d: dict[str, Any]) -> VaqContainer:
        c = VaqContainer(
            name,
            VaqSpec.from_dict(d["spec"]),
            d["curves"],
            d["thresholds"],
            d.get("note", ""),
        )
        _check_level_precision(name, c)
        return c

    # -- device state ------------------------------------------------------------------

    def level_table(
        self, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Flat table: curve c's levels start at ``sum(len(curve) for curve < c)``."""
        flat: list[float] = []
        for c in self.curves:
            flat.extend(c)
        return torch.tensor(flat, dtype=dtype, device=device)

    def level_offsets(self, device: torch.device) -> torch.Tensor:
        counts = [len(c) for c in self.curves]
        starts = [0] + _cumsum(counts)[:-1]
        return torch.tensor(starts, dtype=torch.long, device=device)

    def width_table(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(
            list(self.spec.width_of_curve), dtype=torch.long, device=device
        )


def _check_level_precision(name: str, c: VaqContainer) -> None:
    """Refuse levels the float32 decode table cannot hold at all.

    The encoder fits in float64 and both decoders -- the torch table here and
    the sm_70 kernel -- multiply a float32 table, so every level is rounded to
    float32 before use. That rounding is bounded at half an ulp, 2**-24
    relative, which is six orders of magnitude below the error the 3-6 bit
    codebooks themselves introduce. It is a rounding, not a defect, and chasing
    it would mean storing the codebook in float32 and re-fitting every design.

    What *is* a defect is a level that float32 cannot represent as a usable
    number: one that flushes to zero silently deletes a reconstruction, and one
    that lands in the subnormal range loses precision without bound. Neither
    can be recovered downstream, so they fail at load. Corruption and tampering
    of the manifest as a whole are the ``sha256`` seal's job, not this check's.
    """
    for ci, mags in enumerate(c.curves):
        for li, v in enumerate(mags):
            # Round-tripping through torch would make a pure manifest check
            # depend on the active device, and the model is built on the meta
            # device, where `.item()` has no value to return. struct refuses
            # a value float32 cannot hold at all rather than saturating, which
            # is the same verdict the finite check below reaches.
            try:
                f = struct.unpack("<f", struct.pack("<f", v))[0]
            except OverflowError:
                f = math.inf
            if f == 0.0 and v != 0.0:
                raise VaqError(
                    f"{name}: curve {ci} level {li} = {v!r} underflows float32"
                )
            if 0.0 < abs(f) < _F32_MIN_NORMAL:
                raise VaqError(
                    f"{name}: curve {ci} level {li} = {v!r} is subnormal in "
                    f"float32 ({f!r}); the decode table cannot hold it"
                )
            if not math.isfinite(f):
                raise VaqError(
                    f"{name}: curve {ci} level {li} = {v!r} overflows float32"
                )


# --------------------------------------------------------------------------------------
# sidecar
# --------------------------------------------------------------------------------------


def json_sha(obj: dict[str, Any]) -> str:
    """sha256 over the canonical payload with ``sha256`` removed, so the digest
    can live in the file it signs. Same convention as ``nvfp4-codebook.json``."""
    payload = {k: v for k, v in obj.items() if k != "sha256"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((blob + "\n").encode("utf-8")).hexdigest()


def load_sidecar(path: str | Path) -> tuple[dict[str, Any], dict[str, VaqContainer]]:
    """Read and validate ``vaq.json``. Raises :class:`VaqError` on anything wrong."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise VaqError(f"{path.name}: not valid JSON ({exc})") from exc
    return validate_sidecar(raw, path.name)


def validate_sidecar(
    raw: dict[str, Any], origin: str = "vaq.json"
) -> tuple[dict[str, Any], dict[str, VaqContainer]]:
    """The checks ``load_sidecar`` applies, exposed so a test can feed a dict."""

    def fail(reason: str) -> None:
        raise VaqError(f"{origin}: refusing to load VAQ manifest, {reason}")

    if not isinstance(raw, dict):
        fail("top level is not an object")
    if raw.get("format") != FORMAT_TAG:
        fail(f"format is {raw.get('format')!r}, this build reads {FORMAT_TAG!r}")
    if raw.get("sha256") != json_sha(raw):
        fail("sha256 does not match the payload it is recorded in")
    if tuple(raw.get("scale_family", ())) != SCALE_FAMILY:
        fail(
            f"scale family {raw.get('scale_family')!r} "
            f"is not this build's {list(SCALE_FAMILY)}"
        )

    containers: dict[str, VaqContainer] = {}
    body = raw.get("containers")
    if not isinstance(body, dict) or not body:
        fail("no containers")
    for name, d in body.items():
        try:
            containers[name] = VaqContainer.from_dict(str(name), d)
        except VaqError as exc:
            fail(str(exc))

    tensors = raw.get("tensors")
    if not isinstance(tensors, dict):
        fail("tensors is not an object")
    for tname, info in tensors.items():
        if not isinstance(info, dict):
            fail(f"tensor {tname!r} entry is not an object")
        cname = info.get("container")
        if cname not in containers:
            fail(f"tensor {tname!r} names container {cname!r}, which is not defined")
        shape = info.get("shape")
        # Rank >= 2, not rank == 2. Fused MoE layers store all experts in one
        # checkpoint tensor as [E, out, in], and VAQ encodes that as a single
        # entry: scale blocks are contiguous S-wide runs along the last axis and
        # rows never interact, so folding the leading axes is exact. `dequant`
        # already decodes any rank; a manifest gate that only admitted matrices
        # would refuse every real MoE checkpoint while claiming to validate it.
        if not isinstance(shape, list) or len(shape) < 2:
            fail(f"tensor {tname!r} needs a shape of rank >= 2, got {shape!r}")
        if any(int(d) <= 0 for d in shape):
            fail(f"tensor {tname!r} has a non-positive dimension, got {shape!r}")
        spec = containers[str(cname)].spec
        if int(shape[-1]) % spec.S:
            fail(
                f"tensor {tname!r} has trailing dim {shape[-1]}, "
                f"not a multiple of S={spec.S}"
            )
    return raw, containers


def resolve_model_dir(model: str | Path) -> Path | None:
    """Best-effort local directory for a model name or path.

    Returns None rather than raising: a checkpoint with no sidecar must keep loading
    exactly as it does today, and failing to find a file is not the same as finding a
    bad one.
    """
    candidate = Path(model)
    if candidate.is_dir():
        return candidate
    try:
        from vllm.transformers_utils.repo_utils import get_model_path

        resolved = get_model_path(str(model))
    except Exception:  # noqa: BLE001 - offline, network, or unknown repo
        return None
    path = Path(resolved)
    return path if path.is_dir() else None


def load_vaq_manifest(
    model_dir: str | Path | None,
) -> tuple[dict[str, Any], dict[str, VaqContainer]] | None:
    """Returns None when the model ships no VAQ manifest; raises when it ships a broken
    one."""
    if model_dir is None:
        return None
    path = Path(model_dir) / SIDECAR_NAME
    if not path.is_file():
        return None
    return load_sidecar(path)


# --------------------------------------------------------------------------------------
# bit unpacking
# --------------------------------------------------------------------------------------


def unpack_bits(
    buf: torch.Tensor,
    widths: torch.Tensor,
    count: int | None = None,
    bit_offset: int = 0,
) -> torch.Tensor:
    """LSB-first unpack of ``widths[i]``-bit values, in order, from a byte buffer.

    Every value spans at most two bytes because widths are capped at 8, so gathering
    ``byte`` and ``byte + 1`` and shifting is exact. The encoder in the converter packs
    the same way; the two are pinned together by
    ``tests/quantization/test_vaq_codec.py``.

    ``bit_offset`` is where the first value starts within ``buf``. It exists so a caller
    can decode a row-chunk out of the middle of a stream: the code stream's bit position
    depends on the widths of everything before it, which are only known after reading
    the index stream, so chunking is impossible without carrying that position.
    """
    if buf.dtype != torch.uint8:
        raise VaqError(f"bit streams are uint8, got {buf.dtype}")
    if widths.dim() != 1:
        raise VaqError("widths must be 1-D")
    if widths.numel() and int(widths.max()) > MAX_CODE_WIDTH:
        raise VaqError(f"code widths above {MAX_CODE_WIDTH} are not supported")
    if bit_offset < 0:
        raise VaqError(f"bit_offset must be non-negative, got {bit_offset}")
    if count is None:
        count = int(widths.numel())
    elif count != int(widths.numel()):
        raise VaqError(f"count {count} disagrees with {int(widths.numel())} widths")
    if count == 0:
        return torch.zeros(0, dtype=torch.long, device=buf.device)

    total = int(widths.sum()) + bit_offset
    need = (total + 7) // 8
    if buf.numel() < need:
        raise VaqError(
            f"stream is {buf.numel()} bytes, {need} needed for {count} values "
            f"at bit {bit_offset}"
        )

    padded = torch.cat([buf[:need], buf.new_zeros(1)])
    bitpos = torch.cumsum(widths, 0, dtype=torch.long) - widths  # exclusive prefix sum
    bitpos = bitpos + bit_offset
    byte = bitpos >> 3
    shift = (bitpos & 7).to(torch.int32)
    word = padded[byte].to(torch.int32) | (padded[byte + 1].to(torch.int32) << 8)
    mask = (torch.ones_like(bitpos) << widths.to(torch.int64)) - 1
    return (word.to(torch.int64) >> shift.to(torch.int64)) & mask


def unpack_fixed(
    buf: torch.Tensor, width: int, count: int, bit_offset: int = 0
) -> torch.Tensor:
    """The common case: every value the same width (the scale and index streams)."""
    widths = torch.full((count,), int(width), dtype=torch.long, device=buf.device)
    return unpack_bits(buf, widths, count, bit_offset=bit_offset)


# --------------------------------------------------------------------------------------
# decode
# --------------------------------------------------------------------------------------


class VaqPayload:
    """The four byte streams of one packed tensor, still on whatever device they were
    read on."""

    __slots__ = ("codes", "index", "scale", "meta")

    def __init__(
        self,
        codes: torch.Tensor,
        index: torch.Tensor,
        scale: torch.Tensor,
        meta: torch.Tensor,
    ) -> None:
        if meta.numel() != 5:
            raise VaqError(
                f"vaq_meta is 5 bytes (family byte + fp32 base), got {meta.numel()}"
            )
        self.codes = codes.contiguous().to(torch.uint8)
        self.index = index.contiguous().to(torch.uint8)
        self.scale = scale.contiguous().to(torch.uint8)
        self.meta = meta.contiguous().to(torch.uint8)

    def to(self, device: Any) -> "VaqPayload":
        """The same streams on another device. ``meta`` comes along whole."""
        return VaqPayload(
            self.codes.to(device),
            self.index.to(device),
            self.scale.to(device),
            self.meta.to(device),
        )

    @property
    def family(self) -> int:
        return int(self.meta[0].item())

    @property
    def base(self) -> float:
        raw = self.meta[1:5].to(torch.uint8).cpu().numpy().tobytes()
        return float(struct.unpack("<f", raw)[0])

    @classmethod
    def from_checkpoint(cls, name: str, weights: dict[str, torch.Tensor]) -> VaqPayload:
        missing = [
            f"{name}.{s}" for s in STREAM_SUFFIXES if f"{name}.{s}" not in weights
        ]
        if missing:
            raise VaqError(f"{name}: missing VAQ streams {missing}")
        return cls(
            weights[f"{name}.vaq_codes"],
            weights[f"{name}.vaq_index"],
            weights[f"{name}.vaq_scale"],
            weights[f"{name}.vaq_meta"],
        )


def decode_scale(
    base: float,
    family: int,
    codes: torch.Tensor,
    q: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``2**base * 2**(code / step)`` in the form the encoder fit: one exp2 over the
    midpoint."""
    if not 0 <= family < len(SCALE_FAMILY):
        raise VaqError(
            f"scale family selector {family} is outside 0..{len(SCALE_FAMILY) - 1}"
        )
    half = (1 << q) // 2
    step = float(SCALE_FAMILY[family])
    ex = (
        torch.as_tensor(base, dtype=torch.float32, device=codes.device)
        + (codes.to(torch.float32) - half) / step
    )
    return torch.clamp(torch.exp2(ex), min=LOG_FLOOR).to(dtype)


# --------------------------------------------------------------------------------------
# device decode
# --------------------------------------------------------------------------------------

# Resolved on first use so importing this module never touches the CUDA extension,
# and set back to None if the kernel ever disagrees with the reference decoder.
_CUDA_DECODE_OP: Any = None
_CUDA_DECODE_RESOLVED = False
_CUDA_DECODE_CHECKED = False


def _resolve_cuda_decode_op() -> Any:
    global _CUDA_DECODE_OP, _CUDA_DECODE_RESOLVED
    if not _CUDA_DECODE_RESOLVED:
        _CUDA_DECODE_RESOLVED = True
        try:
            op = torch.ops._C.sm70_vaq_decode
        except (AttributeError, RuntimeError):
            op = None
        _CUDA_DECODE_OP = op if callable(op) else None
    return _CUDA_DECODE_OP


def _cuda_decode(
    payload: VaqPayload,
    container: VaqContainer,
    shape: tuple[int, int],
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Decode on device with the fused kernel, or None to use the reference path.

    The first tensor of a process is decoded twice -- once by the kernel and once
    by :func:`dequant` -- and the two are compared. Any disagreement at all drops
    the kernel for the rest of the process. That costs one extra decode and buys
    the guarantee that a kernel which drifts from the reference can never quietly
    change a model's weights. A kernel that cannot launch on this card at all is
    dropped the same way; see the comment at the call.
    """
    global _CUDA_DECODE_CHECKED, _CUDA_DECODE_OP
    if out_dtype != torch.float16:
        return None
    op = _resolve_cuda_decode_op()
    if op is None:
        return None
    spec = container.spec
    device = payload.codes.device

    def _run() -> torch.Tensor:
        return op(
            payload.codes,
            payload.index,
            payload.scale,
            container.level_table(device, torch.float32),
            container.level_offsets(device).to(torch.int32),
            container.width_table(device).to(torch.int32),
            float(payload.base),
            int(payload.family),
            int(spec.S),
            int(spec.N),
            int(spec.idx),
            int(spec.Q),
            int(shape[0]),
            int(shape[1]),
        )

    if not _CUDA_DECODE_CHECKED:
        _CUDA_DECODE_CHECKED = True
        ref = dequant(payload, container, shape, out_dtype)
        try:
            out = _run()
        except Exception as exc:
            # Registration says the build has the op, not that this card can
            # execute it -- the shipped _C carries sm_70 cubins and nothing else.
            # Every card here is sm_70, so this should never fire. It exists
            # because the alternative is a fatal crash on the first decode, in a
            # module whose policy everywhere else is to retire a kernel it cannot
            # run and keep computing.
            logger.warning(
                "VAQ: the sm70 decode kernel cannot run on %s (%s: %s); using "
                "the reference decoder for the rest of this process",
                device,
                type(exc).__name__,
                exc,
            )
            _CUDA_DECODE_OP = None
            return ref
        if bool((out != ref).any()):
            logger.warning(
                "VAQ: the sm70 decode kernel disagrees with the reference decoder "
                "on %d/%d entries of the first tensor; using the reference decoder "
                "for the rest of this process",
                int((out != ref).sum()),
                out.numel(),
            )
            _CUDA_DECODE_OP = None
            return ref
        logger.info("VAQ: sm70 decode kernel matches the reference decoder")
    else:
        out = _run()
    return out


# ---------------------------------------------------------------------------
# Row-range kernels: the packed-resident path.
# ---------------------------------------------------------------------------

# Must match kStreamPad in csrc/sm70_turbomind/ops/vaq_rows_sm70.cu. The kernels
# read 12 bytes from a 4-byte-aligned base up to 3 bytes before the target, so
# the last byte touched can be 10 past the end of a stream. The ops check for
# this rather than padding on the caller's behalf, because copying three streams
# per decode would cost more than the decode.
STREAM_PAD = 16

_ROW_OPS: tuple[Any, Any] | None = None
_ROW_OPS_RESOLVED = False
_ROW_OPS_CHECKED = False


def _resolve_row_ops() -> tuple[Any, Any] | None:
    """Resolve ``(decode_rows, gemv)`` once, or None if this build lacks them.

    A wheel built without CUDA arch 7.0 -- or one predating these kernels -- must
    still import and still decode correctly on the torch path, so resolution is
    lazy and failure is not an error. It is, however, observable: see
    :func:`has_vaq_row_ops`.
    """
    global _ROW_OPS, _ROW_OPS_RESOLVED
    if not _ROW_OPS_RESOLVED:
        _ROW_OPS_RESOLVED = True
        try:
            dec = torch.ops._C.sm70_vaq_decode_rows
            mv = torch.ops._C.sm70_vaq_gemv
        except (AttributeError, RuntimeError):
            dec = mv = None
        _ROW_OPS = (dec, mv) if callable(dec) and callable(mv) else None
    return _ROW_OPS


def has_vaq_row_ops() -> bool:
    """Whether this build can decode a VAQ row range on device.

    Reported rather than assumed. Falling back to torch silently is right for
    correctness and wrong for performance -- the torch path is ~50x slower on a
    V100 -- so a caller deciding whether to keep weights packed needs to be able
    to ask, and an operator diagnosing a slow server needs to see the answer.
    """
    return _resolve_row_ops() is not None


def dequant(
    payload: VaqPayload,
    container: VaqContainer,
    shape: tuple[int, ...],
    out_dtype: torch.dtype = torch.float16,
    chunk_items: int | None = None,
) -> torch.Tensor:
    """Rebuild one weight. Needs the spec, the curves and the three streams -- nothing
    else. No thresholds, no statistics, no arithmetic beyond one multiply.

    ``shape`` may have any rank; only the trailing axis is the reduction axis, so
    a fused ``[E, out, in]`` expert tensor decodes as one entry.

    Decoding walks row chunks, and that is not an optimisation. Every intermediate
    here -- the per-item widths, the unpacked codes, the magnitude indices, the
    level offsets -- is one integer per item, and torch's integer dtype is 64 bits.
    A fused expert layer is 1.68 G items, so the whole-tensor form needed well over
    100 GB of temporaries for a single weight and the OOM killer took the process
    down at load time. Row chunks carry the bit position forward instead, and the
    peak becomes one chunk plus the output the caller asked for. ``chunk_items=0``
    forces the single-pass form.
    """
    spec = container.spec
    shape = tuple(int(d) for d in shape)
    if len(shape) < 2:
        raise VaqError(f"{shape}: VAQ stores matrices or fused stacks of them")
    m = int(math.prod(shape[:-1]))
    k = shape[-1]
    if k % spec.S:
        raise VaqError(
            f"{'x'.join(map(str, shape))}: trailing dim is not a multiple of S={spec.S}"
        )
    if payload.codes.is_cuda:
        fast = _cuda_decode(payload, container, (m, k), out_dtype)
        if fast is not None:
            return fast.view(shape)

    dev = payload.codes.device
    bpr = k // spec.S  # scale blocks per row
    spr = k // spec.N  # sub-chunks per row
    nblock = m * bpr
    rows = _decode_chunk_rows(
        m, k, DECODE_CHUNK_ITEMS if chunk_items is None else chunk_items
    )

    scode = unpack_fixed(payload.scale, spec.Q, nblock)
    scale = decode_scale(payload.base, payload.family, scode, spec.Q)

    widths_of = container.width_table(dev)
    starts_of = container.level_offsets(dev)
    table = container.level_table(dev)

    out = torch.empty((m, k), dtype=torch.float32, device=dev)
    ibit = 0  # position in the index stream
    cbit = 0  # position in the code stream
    for r0 in range(0, m, rows):
        r1 = min(m, r0 + rows)
        nc = (r1 - r0) * spr

        curve = unpack_fixed(payload.index, spec.idx, nc, bit_offset=ibit)
        ibit += nc * spec.idx
        if nc and int(curve.max()) >= spec.K:
            raise VaqError("index stream names a curve outside the spec")

        # code = [sign | magnitude index], sign is the MSB, so the low w-1 bits are the
        # level.
        item_width = widths_of[curve].repeat_interleave(spec.N)
        codes = unpack_bits(payload.codes, item_width, (r1 - r0) * k, bit_offset=cbit)
        cbit += int(item_width.sum())

        mag_idx = codes & ((1 << (item_width - 1)) - 1)
        neg = (codes >> (item_width - 1)).bool()
        starts = starts_of[curve].repeat_interleave(spec.N)
        levels = table[starts + mag_idx]
        levels = torch.where(neg, -levels, levels)

        out[r0:r1] = (
            levels.view(-1, spec.S) * scale[r0 * bpr : r1 * bpr].unsqueeze(1)
        ).view(r1 - r0, k)

    return out.view(shape).to(out_dtype)


def dequant_many(
    payloads: dict[str, VaqPayload],
    manifest: dict[str, Any],
    containers: dict[str, VaqContainer],
    out_dtype: torch.dtype = torch.float16,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Decode every tensor a manifest describes. Tables are built once per container."""
    out: dict[str, torch.Tensor] = {}
    for name, info in manifest["tensors"].items():
        if name not in payloads:
            continue
        payload = payloads[name]
        if device is not None:
            payload = VaqPayload(
                payload.codes.to(device),
                payload.index.to(device),
                payload.scale.to(device),
                payload.meta.to(device),
            )
        out[name] = dequant(
            payload, containers[info["container"]], tuple(info["shape"]), out_dtype
        )
    return out


# --------------------------------------------------------------------------------------
# packed blobs
# --------------------------------------------------------------------------------------

BLOB_MAGIC = b"VAQ1"
BLOB_VERSION = 1
# magic (4) + version and spare (4) + u32 header length (4). The length cannot
# live at byte 8 and the header start at byte 8 as well; that off-by-four is the
# first thing a round-trip test catches and the last thing anyone wants to
# rediscover from a corrupt checkpoint.
_BLOB_HEADER = 12


def pack_blob(
    name: str,
    container: str,
    shape: tuple[int, ...],
    payload: VaqPayload,
) -> torch.Tensor:
    """The four streams as one 1-D uint8 tensor.

    A packed weight reaches a layer through the ordinary weight loader, which
    means it has to be a single tensor under one name. Carrying the name, the
    container and the shape *inside* the blob is what lets the layer identify it
    without a name map: the model remaps ``model.language_model.`` to ``model.``
    before a weight ever reaches a parameter, so by then the checkpoint's own
    name is gone, and the merged modules (``qkv_proj``, ``in_proj_qkvz``) have no
    checkpoint name at all.

    The header is JSON rather than a struct so that a blob can be read out of a
    failing load with two lines at a prompt. It costs a couple of hundred bytes
    on a tensor that is never smaller than a few kilobytes.
    """
    lens = [
        int(payload.codes.numel()),
        int(payload.index.numel()),
        int(payload.scale.numel()),
        int(payload.meta.numel()),
    ]
    head = json.dumps(
        {
            "v": BLOB_VERSION,
            "name": name,
            "container": container,
            "shape": [int(d) for d in shape],
            "lens": lens,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    body = [payload.codes, payload.index, payload.scale, payload.meta]
    out = torch.empty(
        _BLOB_HEADER + len(head) + sum(lens), dtype=torch.uint8
    )
    out[:4] = torch.tensor(list(BLOB_MAGIC), dtype=torch.uint8)
    out[4] = BLOB_VERSION
    out[8:12] = torch.tensor(
        [(len(head) >> (8 * i)) & 0xFF for i in range(4)], dtype=torch.uint8
    )
    pos = _BLOB_HEADER
    out[pos : pos + len(head)] = torch.frombuffer(bytearray(head), dtype=torch.uint8)
    pos += len(head)
    for stream, n in zip(body, lens):
        out[pos : pos + n] = stream.detach().to("cpu", torch.uint8)
        pos += n
    return out


def _blob_head(blob: torch.Tensor) -> tuple[bytes, int]:
    """The blob's magic and header length, without parsing the header."""
    return (
        bytes(blob[:4].numpy().tobytes()),
        int.from_bytes(bytes(blob[8:12].numpy().tobytes()), "little"),
    )


def read_blob_header(blob: torch.Tensor) -> dict[str, Any]:
    """Parse a blob's header, or raise. Does not touch the streams."""
    if blob.dtype != torch.uint8 or blob.ndim != 1:
        raise VaqError(
            f"a VAQ blob is a 1-D uint8 tensor, got {blob.dtype} rank {blob.ndim}"
        )
    if blob.numel() < _BLOB_HEADER:
        raise VaqError(
            f"a VAQ blob is at least {_BLOB_HEADER} bytes, got {blob.numel()}"
        )
    magic, n = _blob_head(blob)
    if magic != BLOB_MAGIC:
        raise VaqError("not a VAQ blob: wrong magic")
    if blob.numel() < _BLOB_HEADER + n:
        raise VaqError("VAQ blob header is truncated")
    hdr = json.loads(
        bytes(blob[_BLOB_HEADER : _BLOB_HEADER + n].numpy().tobytes())
    )
    if int(hdr["v"]) != BLOB_VERSION:
        raise VaqError(f"VAQ blob version {hdr['v']}, this build writes {BLOB_VERSION}")
    return hdr


def unpack_blob(blob: torch.Tensor) -> tuple[str, str, tuple[int, ...], VaqPayload]:
    """``(name, container, shape, payload)`` out of a blob from :func:`pack_blob`."""
    hdr = read_blob_header(blob)
    lens = [int(x) for x in hdr["lens"]]
    _magic, n = _blob_head(blob)
    pos = _BLOB_HEADER + n
    streams = []
    for ln in lens:
        streams.append(blob[pos : pos + ln].clone())
        pos += ln
    if pos != blob.numel():
        raise VaqError(
            f"{hdr['name']}: VAQ blob carries {blob.numel() - pos} trailing bytes"
        )
    return (
        str(hdr["name"]),
        str(hdr["container"]),
        tuple(int(d) for d in hdr["shape"]),
        VaqPayload(*streams),
    )


def is_vaq_blob(tensor: torch.Tensor) -> bool:
    """Whether this tensor is a blob from :func:`pack_blob`.

    Cheap enough to call on every weight: dtype, rank and four bytes. The
    weight loader asks this of everything the checkpoint yields.
    """
    return (
        tensor.dtype == torch.uint8
        and tensor.ndim == 1
        and tensor.numel() >= _BLOB_HEADER
        and _blob_head(tensor)[0] == BLOB_MAGIC
    )


_PACKED_REQUESTED = False


def request_packed_weights(enabled: bool = True) -> bool:
    """Record that a :class:`VaqConfig` in *this* process wants packed weights.

    Kept for callers that have no config to hand the iterator. The loader does
    have one and passes ``packed=`` to :func:`wrap_weights_iterator` instead,
    which is the only thing that can be correct: this flag lives in process
    memory, and the process that streams weights is normally a TP worker holding
    a *deserialized* config, for which ``__init__`` never ran.

    Only a :class:`VaqConfig` should ask, because only it knows a layer will be
    around to receive the result. The weights iterator is installed for *any*
    load of a directory holding a ``vaq.json``, including one where the operator
    never passed ``--quantization vaq``; packing there would hand a byte blob to
    a dense weight loader. So the default is off, and the answer is
    ``and has_vaq_row_ops()`` -- a build without the kernels cannot compute from
    codes, and must decode densely exactly as it always did.

    Returns what was actually granted, which is what the config logs.
    """
    global _PACKED_REQUESTED
    _PACKED_REQUESTED = bool(enabled) and has_vaq_row_ops()
    return _PACKED_REQUESTED


def packed_weights_requested() -> bool:
    return _PACKED_REQUESTED


# Modules the model builds with ``quant_config=None``, hard-coded, so no
# quantization config is ever consulted for them and a packed blob handed to
# their weight loader is a shape error in the middle of a load. The
# hyper-connection mixes are built that way on purpose and stage their weights
# on the CPU (``_vllm_keep_on_cpu``), so nothing downstream could take a VAQ
# method for them even if one were offered.
#
# They are coded in the checkpoint already, and re-converting 164 GiB to store
# 0.54 GiB differently is not worth it: leaving them out of the packed set
# makes the weights iterator decode them in place, which is the fallback the
# iterator already has for any name no layer claims. The cost is 659 M params
# held dense (1.23 GiB in fp16) instead of coded, 0.5% of the coded weights --
# they compress at 0.44 of bf16, the same as every other rank-2 family, so this
# is a real if small loss taken deliberately.
#
# Matched on the owner's last component, so the per-layer mixes and the
# model-level and MTP copies are all covered by one entry.
UNRECEIVABLE_OWNERS = frozenset(
    {
        "attn_hyper_connection",
        "mlp_hyper_connection",
        "hyper_connection_mixer",
    }
)


def _receivable(name: str) -> bool:
    """Whether some layer could actually take this tensor packed.

    Decided from the name alone, like the rest of the rule, so the weights
    iterator and :class:`VaqConfig` cannot disagree about it. The owning
    module is the second-to-last segment of a checkpoint weight name, which
    needs none of the layer-relative normalisation the claim rule does: the
    owner is the same however the model root is spelled.
    """
    parts = name.removesuffix(".weight").split(".")
    return not (len(parts) >= 2 and parts[-2] in UNRECEIVABLE_OWNERS)


def packed_tensor_names(
    tensors: dict[str, Any], ranks: tuple[int, ...] = (2, 3)
) -> set[str]:
    """Which manifest entries stay packed instead of decoding at load time.

    Deliberately a rule about the manifest alone rather than about the model:
    the weights iterator and :class:`VaqConfig` have to agree on this set
    without talking to each other, and a name the iterator packs that no layer
    claims -- or the reverse -- is a load that dies in the middle.

    Rank 2 is the set of ordinary matrix weights: attention and linear-attention
    projections, the shared expert, and everything else a linear layer can take.
    Rank 3 is a fused ``[512, 1280, 2560]`` expert bank, which is 95% of the
    checkpoint's bytes and is taken apart per expert by
    :class:`VaqFusedMoEMethod` rather than being decoded whole.

    ``ranks`` exists because the two ranks are claimed by different kinds of
    layer. :class:`VaqConfig` matches rank-2 names against *linear* layers, and
    letting rank-3 names into that comparison would let an expert bank's name
    claim an unrelated linear that happened to share its owner.

    Entries whose owning module is never given a quantization method are left
    out entirely -- see :data:`UNRECEIVABLE_OWNERS`.
    """
    return {
        name
        for name, info in tensors.items()
        if isinstance(info, dict)
        and len(info.get("shape") or ()) in ranks
        and _receivable(name)
    }


# --------------------------------------------------------------------------------------
# weight-iterator hook
# --------------------------------------------------------------------------------------


def _stream_role(suffix: str) -> str | None:
    return STREAM_ROLES.get(suffix)


def wrap_weights_iterator(
    weights: Any,
    model_dir: str | Path | None,
    out_dtype: torch.dtype = torch.float16,
    packed: bool | None = None,
    complete: bool = True,
) -> Any:
    """Turn a checkpoint iterator's VAQ entries back into dense tensors.

    ``complete`` says whether ``weights`` is the *whole* checkpoint. It is not,
    for a caller that filters before the tensors are touched: the PLE offload
    worker passes ``skip_weight=lambda name: not is_offload_weight(name)`` to
    ``get_all_weights`` precisely so it never reads the 49 GiB it does not need,
    and VAQ then sees a stream containing nothing but the n-gram table. Both
    end-of-stream checks are claims about a checkpoint, so on a filtered stream
    they reported all 788 manifest tensors as never supplied -- in a process that
    was never meant to see them. The loader knows which it built and passes this;
    nothing here has to guess.

    ``packed`` is the caller's answer to "will a VAQ layer be here to receive a
    byte blob". It is passed, not read from process state, because the process
    that loads weights is usually not the process that built the quantization
    config: a worker receives a *deserialized* ``VaqConfig``, and unpickling does
    not run ``__init__``, so a flag set there is invisible here. Leaving it to
    process state made every worker decode all 788 tensors densely while still
    attaching ``VaqLinearMethod``, which then refused the dense weight it was
    handed. ``None`` falls back to :func:`packed_weights_requested` for callers
    with no config to consult -- tests, mostly.

    The four ``<name>.vaq_*`` byte streams arrive in shard order, which is not
    necessarily together, so a name is held until its last stream lands.
    Everything the manifest does not mention -- and every checkpoint without a
    manifest -- passes straight through untouched.

    Rank-2 entries are handed on *packed*, as a single blob under the
    checkpoint's own name, rather than decoded here. That is the whole point of
    the format: decoding at this point would materialise the dense weight, which
    is what the packed streams exist to avoid. A layer that claims the name
    (:class:`~vllm.model_executor.layers.quantization.vaq.VaqLinearMethod`) keeps
    it packed and computes from the codes; anything that does not claim it gets
    it decoded in place, so the fallback costs nothing and needs no flag.

    Rank-3 entries -- the fused expert banks -- are packed too, and reach
    :class:`~vllm.model_executor.layers.quantization.vaq_moe.VaqFusedMoEMethod`
    whole. A bank cannot be sliced into experts by the ordinary weight loader
    because it is one tensor, so the method takes the bank once and cuts it per
    expert itself.

    Decoding here rather than in each layer is deliberate: the model's own
    ``load_weights`` and every existing fp16 kernel keep working, so the format
    costs nothing in the compute path. It also means a VAQ checkpoint cannot
    half-load: a missing stream raises when the iterator is exhausted, before
    any layer has been handed a partially decoded weight.
    """
    loaded = load_vaq_manifest(model_dir)
    if loaded is None:
        return weights
    manifest, containers = loaded
    wanted = manifest["tensors"]
    if packed is None:
        packed = packed_weights_requested()
    pack = packed_tensor_names(wanted) if packed else set()

    def generate() -> Any:
        pending: dict[str, dict[str, torch.Tensor]] = {}
        seen: set[str] = set()
        for name, tensor in weights:
            head, _, suffix = name.rpartition(".")
            role = _stream_role(suffix) if head else None
            if head and role and head in wanted:
                if head in seen:
                    # Shards are read once each, so a repeat means the
                    # checkpoint genuinely ships the same stream twice.
                    raise VaqError(f"{head}: stream {role} appeared twice")
                slot = pending.setdefault(head, {})
                if role in slot:
                    raise VaqError(f"{head}: stream {role} appeared twice")
                slot[role] = tensor
                if len(slot) == len(STREAM_SUFFIXES):
                    info = wanted[head]
                    if head in pack:
                        payload = VaqPayload(
                            slot["codes"], slot["index"], slot["scale"], slot["meta"]
                        )
                        yield head, pack_blob(
                            head,
                            str(info["container"]),
                            tuple(info["shape"]),
                            payload,
                        )
                    else:
                        yield (
                            head,
                            _decode_entry(
                                head, slot, info, containers, out_dtype
                            ),
                        )
                    del pending[head]
                    seen.add(head)
                continue
            if name in wanted:
                raise VaqError(
                    f"{name} is listed in {SIDECAR_NAME} as a VAQ tensor but the "
                    f"checkpoint also ships it dense; refusing to guess which one "
                    f"the model should get"
                )
            yield name, tensor
        if not complete:
            # A filtered stream is not evidence about the checkpoint: an entry
            # whose other streams the filter left out is expected here, not a
            # fault, and the manifest's other tensors were never in scope.
            return
        if pending:
            raise VaqError(
                "checkpoint ended with incomplete VAQ entries: "
                + ", ".join(
                    sorted(f"{k} (have {sorted(v)})" for k, v in pending.items())
                )
            )
        missing = sorted(set(wanted) - seen)
        if missing:
            raise VaqError(
                f"{SIDECAR_NAME} lists {len(missing)} tensor(s) the checkpoint never "
                f"supplied, e.g. {missing[:3]}"
            )

    logger.info(
        "VAQ: %d tensors from %s (%d kept packed, %d decoded at load)",
        len(wanted),
        model_dir,
        len(pack),
        len(wanted) - len(pack),
    )
    return generate()


def _decode_entry(
    name: str,
    slot: dict[str, torch.Tensor],
    info: dict[str, Any],
    containers: dict[str, VaqContainer],
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    try:
        payload = VaqPayload(slot["codes"], slot["index"], slot["scale"], slot["meta"])
    except VaqError as exc:
        raise VaqError(f"{name}: {exc}") from exc
    container = containers[info["container"]]
    try:
        return dequant(payload, container, tuple(info["shape"]), out_dtype)
    except VaqError as exc:
        raise VaqError(f"{name}: {exc}") from exc
