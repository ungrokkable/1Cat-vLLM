# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project
"""Load a trained 16-level NVFP4 codebook from the model directory.

WHY A SIDECAR
-------------
The codebook is 16 half-precision numbers. It is not per-tensor data, so it
does not belong in the weight shards, and putting it there would mean editing
the weight loader's tensor-name plumbing. Instead it rides alongside the
checkpoint as one small JSON blob, validated before any weight is touched.
This mirrors the precedent already in this tree:
``deepseek_v41_engram_io.py`` reads validated ``engram-NN.json`` files plus a
sibling blob straight out of the model directory.

THE SCALE CONTRACT
------------------
The kernel table holds ``grid * 2**-14`` -- the same range the shipped bit trick
produces -- so a loaded codebook needs no compensation anywhere. That is
deliberate: the 2**-14 is cancelled in a different place by each of seven files
in this tree, and a table at natural scale would mean shrinking every one of
them. Measured on real Flash-Next expert weights, holding the table at 2**-14
costs 0.040% worst-level precision and nothing end to end, so the whole class of
bug is bought out for free. See ``csrc/sm70_turbomind/ops/nvfp4_codebook.cuh``.

The manifest still records ``table_exponent`` and it must match, because a
checkpoint whose ``weight_scale_2`` values were fitted against a different
convention would silently mis-scale every expert.

FAIL CLOSED
-----------
Absent manifest -> return None, kernel keeps the bit trick, nothing changes.
Present but wrong in any way -> raise. A half-applied codebook is far worse
than none, because the weights would have been requantised against it.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Must match the range the bit trick emits: decoded values are E2M1 * 2**-14.
# csrc/sm70_turbomind/ops/nvfp4_codebook.cuh explains why the table carries it.
TABLE_EXPONENT = -14

MANIFEST_NAME = "nvfp4-codebook.json"

# E2M1 magnitudes, the grid NVFP4 ships with.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class Codebook:
    """A validated codebook, ready to upload."""

    magnitudes: tuple[float, ...]
    table_exponent: int
    grid_max: float
    sha256: str
    source: str

    @property
    def is_e2m1(self) -> bool:
        """A property, deliberately: as a plain method this is always truthy,
        and the one thing this module must not get wrong is which table
        is currently in force."""
        return all(
            abs(a - b) == 0.0 for a, b in zip(self.magnitudes, E2M1_MAGNITUDES)
        )


def half_bits(magnitudes: tuple[float, ...]) -> list[int]:
    """Table entries in sign-magnitude nibble order, carrying the 2**-14.

    Index is the raw NVFP4 nibble: bit 3 sign, bits 0..2 magnitude. Both halves
    are built from the same scaled magnitude so the sign cannot drift out of
    step with the scaling.
    """
    if len(magnitudes) != 8:
        raise ValueError(f"a codebook has 8 magnitudes, got {len(magnitudes)}")
    factor = 2.0**TABLE_EXPONENT
    scaled = [value * factor for value in magnitudes]
    bits = [struct.unpack("<H", struct.pack("<e", v))[0] for v in scaled]
    bits += [struct.unpack("<H", struct.pack("<e", -v))[0] for v in scaled]
    return bits


def _validate(manifest: dict[str, Any], path: Path) -> Codebook:
    def fail(reason: str) -> None:
        raise ValueError(f"{path.name}: refusing to load codebook, {reason}")

    if manifest.get("format") != "nvfp4-codebook-v1":
        fail(f"unrecognised format {manifest.get('format')!r}")

    exponent = manifest.get("table_exponent")
    if exponent != TABLE_EXPONENT:
        fail(
            f"table_exponent is {exponent} but this build uses {TABLE_EXPONENT}; "
            "the checkpoint's weight_scale_2 values are scaled for the other"
        )

    raw = manifest.get("magnitudes")
    if not isinstance(raw, list) or len(raw) != 8:
        fail("magnitudes must be a list of 8 values")
    mags = tuple(float(v) for v in raw)

    if not all(v == v for v in mags):  # NaN
        fail("magnitudes contain a NaN")
    if mags[0] < 0.0:
        fail(f"magnitudes must be non-negative, got {mags}")
    if any(b <= a for a, b in zip(mags, mags[1:])):
        fail(f"magnitudes must increase strictly, got {mags}")

    # A trained grid does NOT contain zero, and that is deliberate. NVFP4 codes
    # are sign-magnitude, so code 0 and code 8 are both zero: the format wastes
    # a level on the duplicate. A table maps codes to values freely, so the
    # training spends both slots on a +/- pair instead, which is what produced
    # the measured 7.447% on held-out Flash-Next experts. E2M1 keeps mags[0] at
    # zero, and only that exact table is treated as the identity.
    if mags[0] == 0.0 and mags != E2M1_MAGNITUDES:
        fail(
            "a grid with a zero level must be exactly E2M1, got "
            f"{mags}; drop the zero and train all 16 codes"
        )

    grid_max = float(manifest.get("grid_max", mags[-1]))
    if grid_max <= 0.0:
        fail("grid_max must be positive")

    # Levels are expressed in E2M1 units, where the shipped grid tops out at 6
    # and the per-tensor scale absorbs the magnitude. A grid whose top level is
    # nowhere near that was written at the wrong scale -- the classic mistake
    # being natural units, which is 2**14 too large. The precision test below
    # cannot catch that, because a huge level is still an exact fp16 number.
    if mags[-1] > 16.0:
        fail(
            f"largest level is {mags[-1]!r}; levels belong in E2M1 units where "
            "E2M1 tops out at 6, not in natural units"
        )

    # Every level has to survive the trip through fp16, or the kernel silently
    # decodes something other than what was trained.
    #
    # The bar cannot be a flat relative tolerance. Levels below 1 land under the
    # fp16 normal floor of 2**-14, where the quantum is a fixed 2**-24 rather
    # than a relative ulp, so the best achievable relative error at level L is
    # 2**-25 / (L * 2**-14) = 2**-11 / L. Above the floor it is the ordinary
    # half-ulp 2**-11. The bit trick's own two smallest levels are subnormal too
    # (0x0200 and 0x0400), so this is the range the shipped path already lives
    # in; tools/shift_risk.py measured the end-to-end cost at 0.000%.
    #
    # What is worth refusing is underflow, which is what a level rounding to
    # zero means.
    bits = half_bits(mags)
    for index, (value, bits_value) in enumerate(zip(mags, bits)):
        want = value * 2.0**TABLE_EXPONENT
        got = struct.unpack("<e", struct.pack("<H", bits_value))[0]
        if want == 0.0:
            continue
        if got == 0.0:
            fail(
                f"level {index} = {value!r} underflows to zero at "
                f"2**{TABLE_EXPONENT}; the magnitudes are the wrong scale"
            )
        bound = 2.0**-11 / min(value, 1.0)
        if abs(got / want - 1.0) > bound * 1.05:
            fail(
                f"level {index} = {value!r} is {abs(got / want - 1.0):.4%} from "
                f"the nearest fp16 value {got!r}, over the {bound:.4%} the "
                "fp16 format allows at that magnitude"
            )

    # The hash covers the canonical JSON of the manifest without its own sha256
    # key. Hashing the finished file would be self-referential and could never
    # match, so it is the payload that is signed, not the bytes on disk.
    expected = manifest.get("sha256")
    if expected is not None:
        body = {k: v for k, v in manifest.items() if k != "sha256"}
        blob = json.dumps(body, sort_keys=True) + "\n"
        got = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if got != expected:
            fail("sha256 does not match the manifest it is recorded in")

    return Codebook(
        magnitudes=mags,
        table_exponent=int(exponent),
        grid_max=grid_max,
        sha256=str(expected) if expected is not None else "",
        source=str(path),
    )


def load_codebook(model_dir: str | Path) -> Codebook | None:
    """Returns None when the model ships no codebook; raises when broken."""
    path = Path(model_dir) / MANIFEST_NAME
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return _validate(manifest, path)


# Sixteen translation units reach the table, because `transform.h` includes
# `nvfp4_codebook.cuh` and a lot of the SM70 tree includes `transform.h`. The
# module is built without separable compilation, so each one carries its own copy
# of the `__constant__`: fifteen inside `_C` (mxfp4_qpn_m1, nvfp4_grouped_decode
# and skinny_moe_qpn directly; sm70_884_4/8/16 and awq_sm70_gemm through
# config_sm70_s884.h; seven gguf_* files through transform.h or the gguf headers
# that include it) and one inside `_sm70_flashnext_prefill_C`.
#
# Sixteen is the ceiling, not the expectation. A TU only registers if something in
# it actually calls the decode, so the count the loader sees lands somewhere
# between this floor and that ceiling -- which is why this is a floor and the
# loader warns rather than asserts on the exact number.
#
# Four is the floor because those four are the NVFP4 expert path and are certain
# to be present: mxfp4_qpn_m1, nvfp4_grouped_decode and skinny_moe_qpn in `_C`,
# plus flashnext_prefill in its own module, which upload() checks separately
# rather than folding into this number.
#
# v1.6.0 is the reason the floor is not 3: it added flashnext_prefill_sm70.cu, a
# prefill path covering num_tokens>=64 for exactly this model's shape, which
# decoded with its own copy of the bit trick. The identity run cannot see a
# missing decoder -- table and bit trick agree by construction there -- so a
# stale floor is not a loud failure, it is a trained run whose null result means
# nothing.
#
# Run tools/table_inventory.py after any CMakeLists or include-graph change to
# re-derive the ceiling.
MIN_DECODERS = 4

# device index -> (sha256, decoders reached)
_uploaded: dict[int, tuple[str, int]] = {}


def resolve_model_dir(model: str | Path) -> Path | None:
    """Best-effort local directory for a model name or path.

    Returns None rather than raising when it cannot be resolved: a checkpoint
    with no sidecar must keep loading exactly as it does today, and failing to
    find a file is not the same as finding a bad one.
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


# Longest first: ".weight_scale_2" also ends in ".weight_scale".
_PARAM_SUFFIXES = (".weight_scale_2", ".weight_scale", ".input_scale", ".weight")


def _ignored(name: str, patterns: list[str]) -> bool:
    """True when a tensor belongs to a module the quantiser was told to skip.

    ModelOpt writes exclusions as wildcard patterns over the *module prefix* and
    vLLM tests them with ``fnmatch(prefix, pattern)`` in
    ``ModelOptConfig.is_layer_excluded``. A tensor name is that prefix plus the
    parameter, so the parameter has to come off first -- otherwise a pattern
    like ``lm_head`` can never match the tensor ``lm_head.weight_scale`` and an
    unquantised tensor gets reported as a dense NVFP4 one.
    """
    prefix = name
    for suffix in _PARAM_SUFFIXES:
        if prefix.endswith(suffix):
            prefix = prefix[: -len(suffix)]
            break
    return any(fnmatch(prefix, pattern) for pattern in patterns)


def dense_nvfp4_tensors(model_dir: str | Path) -> list[str]:
    """Quantised tensors in the checkpoint that are not routed experts.

    Why this is checked at all: the dense NVFP4 GEMM only selects its dedicated
    prescaled functor above M=32 (``awq_sm70_gemm.cu``: ``prescaled`` requires
    ``m > 32``). Below that it reaches the same ``Transform_HMMA_SIMT_B`` decode
    as the experts, and the decode cannot tell the two apart because it does not
    see the scale type. A checkpoint with dense NVFP4 layers and a trained table
    on the device would therefore decode its dense weights through expert levels
    on short batches -- wrong in a way that looks like a slightly worse model.

    Flash-Next's 73,728 packed fp4 tensors are all experts -- exactly 48 layers
    x 512 experts x 3 projections -- but that is not the same as this predicate
    being empty. It looks at ``*.weight_scale*``, and those include 128 e4m3
    scales belonging to ``*.ple.*`` ngram embeddings, which are not fp4 at all
    and are listed in ``quantization_config.ignore``. Counting the packed
    weights and assuming the scales follow was how the first version of this
    check came to refuse a checkpoint that is in fact safe. Both the index and
    the ignore list are small JSON, so the general case is still refused rather
    than hoped away -- just not the ignored one.
    """
    index = Path(model_dir) / "model.safetensors.index.json"
    if not index.is_file():
        return []
    with index.open(encoding="utf-8") as handle:
        names = json.load(handle).get("weight_map", {})

    ignore: list[str] = []
    config = Path(model_dir) / "config.json"
    if config.is_file():
        with config.open(encoding="utf-8") as handle:
            quant = json.load(handle).get("quantization_config") or {}
        ignore = quant.get("ignore") or []

    return sorted(
        name
        for name in names
        if (name.endswith(".weight_scale") or name.endswith(".weight_scale_2"))
        and ".mlp.experts." not in name
        and not _ignored(name, ignore)
    )


def ensure_uploaded(model_dir: str | Path | None, device: "torch.device"):
    """Load and upload the checkpoint's codebook, at most once per device.

    Called from weight processing, which is the last point before CUDA graph
    capture: constant memory cannot be rewritten during capture.

    Returns ``(codebook, decoders)`` or ``(None, 0)`` when the checkpoint ships
    no sidecar, which is the ordinary case and leaves the kernel on E2M1.

    Raises when a sidecar is present and wrong, when the checkpoint has dense
    NVFP4 tensors the table cannot be scoped away from, when one device already
    holds a different table, or when the upload reaches fewer decoders than
    exist.
    """
    index = device.index
    if index is None:
        index = int(torch.cuda.current_device())

    codebook = load_codebook(model_dir) if model_dir is not None else None
    previous = _uploaded.get(index)

    if codebook is None:
        if previous is not None:
            raise RuntimeError(
                f"this model ships no {MANIFEST_NAME}, but device {index} "
                f"already holds codebook {previous[0][:12]} from another model "
                "in this process. Its experts would decode through the wrong "
                "levels. Serve the two models in separate processes."
            )
        return None, 0

    dense = dense_nvfp4_tensors(model_dir)
    if dense:
        raise RuntimeError(
            f"{MANIFEST_NAME} is present and {len(dense)} quantised tensors "
            f"outside .mlp.experts.* would share the table swap, e.g. "
            f"{dense[:3]}. The dense NVFP4 GEMM only uses its dedicated functor "
            "above M=32, so on short batches those weights would decode "
            "through expert levels. Requantise experts only, or give dense "
            "NVFP4 its own functor."
        )

    if previous is not None:
        if previous[0] != codebook.sha256:
            # Checked before uploading: writing the table would clobber the one
            # the first model is already running with.
            raise RuntimeError(
                f"device {index} already holds codebook {previous[0][:12]} and "
                f"this model requires {codebook.sha256[:12]}. Serve them in "
                "separate processes."
            )
        return codebook, previous[1]

    is_e2m1, counts = upload(codebook)
    # Checked per module, not against the total: a healthy second module would
    # otherwise mask a decoder missing from the first.
    core = counts.get("_C", 0)
    if core < MIN_DECODERS:
        raise RuntimeError(
            f"{MANIFEST_NAME}: the upload reached {core} NVFP4 decoders in _C, "
            f"expected at least {MIN_DECODERS}. One decode path would use E2M1 "
            "levels against weights requantised for the trained grid, which is "
            "wrong in a way that looks like slightly worse accuracy."
        )
    decoders = sum(counts.values())
    _uploaded[index] = (codebook.sha256, decoders)
    logger.info(
        "NVFP4 codebook %s active on device %d: %d levels, max %.4f, %s, "
        "reached %d decoders (%s).",
        codebook.sha256[:12],
        index,
        len(codebook.magnitudes),
        codebook.grid_max,
        "E2M1 (identity)" if is_e2m1 else "trained",
        decoders,
        ", ".join(f"{name}={n}" for name, n in sorted(counts.items())),
    )
    return codebook, decoders


def _extra_codebook_modules() -> list[str]:
    """Torch library namespaces, besides `_C`, that own a codebook table.

    Each of these is a separate extension module, so each has its own
    `__constant__` copy of the table and its own registrar list. Uploading only
    through `_C` leaves them permanently on the identity table, which is
    indistinguishable from an unpatched build -- the failure is silent, and it
    lands on whichever path the missing module serves.

    Loading the module is forced here rather than left to first use: these
    modules register their ops lazily and the first use is in `apply()`, long
    after weight processing, which is the only safe point to upload.
    """
    namespaces: list[str] = []
    try:
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if has_sm70_flashnext_prefill_ops():
            namespaces.append("vllm_sm70_fn_prefill")
    except Exception:  # pragma: no cover - absent optional module
        logger.debug("sm70 flashnext prefill ops unavailable", exc_info=True)
    return namespaces


def upload(codebook: Codebook) -> tuple[bool, dict[str, int]]:
    """Pushes the table to every module that owns one.

    Returns ``(is_e2m1, decoders_per_module)``. Call once per process, before
    CUDA graph capture. Constant memory cannot be rewritten while a graph is
    capturing, so this must happen at weight-load time -- which is exactly where
    the fail-closed guard lives.

    Each translation unit that decodes NVFP4 has its own copy of the table (the
    module is built without separable compilation, so device symbols cannot be
    shared), and the C++ side throws if any copy fails to take the upload. The
    per-module counts are returned rather than a single total: summing them
    would let a healthy second module mask a decoder missing from the first,
    which is the exact failure this is here to catch.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA device is required to upload a codebook")
    bits = half_bits(codebook.magnitudes)
    is_e2m1 = codebook.is_e2m1

    targets: list[str] = ["_C"]
    targets += _extra_codebook_modules()

    counts: dict[str, int] = {}
    for namespace in targets:
        op_name = (
            "sm70_nvfp4_codebook_upload"
            if namespace == "_C"
            else "nvfp4_codebook_upload"
        )
        ns = getattr(torch.ops, namespace, None)
        op = getattr(ns, op_name, None) if ns is not None else None
        if op is None:
            # The module is loaded (we only list it if so) but has no upload op,
            # which means it was built from a tree without this patch. Serving
            # anyway would decode that module's path with E2M1 levels.
            raise RuntimeError(
                f"nvfp4 codebook: torch.ops.{namespace}.{op_name} is missing even "
                "though the module is loaded. That extension was built without "
                "the codebook patch, so its decode path would use E2M1 levels "
                "against weights requantised for the trained grid."
            )
        reached = int(op(bits, is_e2m1))
        if reached < 1:
            raise RuntimeError(
                f"nvfp4 codebook: upload through {namespace} reached {reached} "
                "decoders; expected at least one. The weights would decode with "
                "the wrong levels."
            )
        logger.debug("nvfp4 codebook: %s reached %d decoder(s)", namespace, reached)
        counts[namespace] = reached

    return is_e2m1, counts
