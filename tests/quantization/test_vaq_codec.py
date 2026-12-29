# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the VAQ decoder.

VAQ is a checkpoint container format: a weight arrives as four byte streams
plus a ``vaq.json`` describing the entropy container that produced them, and
the loader rebuilds it while it streams off disk. There is no quantized kernel
to route to and nothing here needs a GPU, so these tests run everywhere.

The fixture under ``data/vaq/`` comes from ``tools/vaq_make_fixture.py``, which
encodes two real Qwen3.8-Flash-Next BF16 tensors -- one per shipped container --
and commits the sources as well, so SNR is measured against what was actually
quantised rather than against a number the encoder wrote about itself.
"""

import hashlib
import json
import math
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.model_executor.layers.vaq as vaq_module
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.vaq import (
    VaqConfig,
    VaqLinearMethod,
    VaqWeight,
    _check_partition_sizes,
    _merged_blocks,
    _row_shard,
)
from vllm.model_executor.layers.vaq import (
    SIDECAR_NAME,
    STREAM_PAD,
    STREAM_SUFFIXES,
    VaqContainer,
    VaqError,
    VaqPayload,
    VaqSpec,
    dequant,
    is_vaq_blob,
    json_sha,
    load_sidecar,
    load_vaq_manifest,
    pack_blob,
    packed_tensor_names,
    unpack_bits,
    unpack_blob,
    unpack_fixed,
    validate_sidecar,
    wrap_weights_iterator,
)

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data", "vaq")
PAYLOAD = os.path.join(DATA, "vaq-payload.safetensors")
SIDECAR = os.path.join(DATA, SIDECAR_NAME)

# The fixture's two tensors, by their checkpoint names. The layer prefix a
# quant config is asked about is the same string without the ``.weight``.
ATTN = "fixture.attn.in_proj_a.weight"
EXPERT = "fixture.expert.gate_proj.weight"
ATTN_LAYER = ATTN[: -len(".weight")]
EXPERT_LAYER = EXPERT[: -len(".weight")]


@pytest.fixture(autouse=True)
def _isolate_packing_flag(monkeypatch):
    """`request_packed_weights` sets a process global; tests must not leak it.

    A `VaqConfig` built by one test would otherwise flip every later iterator
    test from "hand back dense tensors" to "hand back blobs", and which tests
    break would depend on file order.
    """
    monkeypatch.setattr(
        vaq_module, "_PACKED_REQUESTED", vaq_module.packed_weights_requested()
    )
    yield


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


EXPECTED = _read_json(os.path.join(DATA, "expected.json"))["tensors"]

MANIFEST, CONTAINERS = load_vaq_manifest(DATA)


def _streams():
    from safetensors.torch import load_file

    return load_file(PAYLOAD)


def _coded_entries():
    """The fixture's stream entries, minus the committed source tensors."""
    return [(n, t) for n, t in _streams().items() if not n.endswith(".source")]


def _source(name: str) -> torch.Tensor:
    """The committed pre-quantisation tensor, widened from BF16 bits to fp32.

    ``view``, not ``to``: the tensor is stored as BF16, so torch hands back a
    real bfloat16 tensor and a numeric cast would convert 0.003 to 0.
    """
    bits = _streams()[f"{name}.source"].view(torch.uint16).to(torch.int32)
    return (bits << 16).view(torch.float32)


def _decode_all(out_dtype=torch.float16):
    """Decode the fixture through the production path: the weight-iterator hook."""
    return dict(wrap_weights_iterator(_coded_entries(), DATA, out_dtype=out_dtype))


def _payload(name: str) -> VaqPayload:
    s = _streams()
    return VaqPayload(
        s[f"{name}.vaq_codes"],
        s[f"{name}.vaq_index"],
        s[f"{name}.vaq_scale"],
        s[f"{name}.vaq_meta"],
    )


def _snr(original: torch.Tensor, rec: torch.Tensor) -> float:
    original, rec = original.double(), rec.double()
    return 10.0 * math.log10(
        float((original**2).sum()) / float(((original - rec) ** 2).sum())
    )


# ---------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------


def test_spec_parses_both_shipped_containers():
    expert = VaqSpec.parse("(64, 4, 4: [(3:1), (4:3)])")
    attn = VaqSpec.parse("(64, 4, 4: [(5:2), (6:2)])")
    assert (expert.S, expert.N, expert.K, expert.Q) == (64, 4, 4, 4)
    assert (attn.S, attn.N, attn.K, attn.Q) == (64, 4, 4, 5)
    assert expert.nsub_per_block == 16
    # Region widths expand into a per-curve ladder, in region order.
    assert list(expert.width_of_curve) == [3, 4, 4, 4]
    assert list(attn.width_of_curve) == [5, 5, 6, 6]


def test_spec_rate_identity_matches_measured_rate():
    """b/p = idx/N + sum_r f_r*w_r + Q/S, against the bytes actually on disk.

    Asserting the identity at invented occupancies would only restate the
    formula; using each fixture tensor's own recorded region fractions and its
    own packed stream length makes it a check on the encoder too.
    """
    streams = _streams()
    for name, want in EXPECTED.items():
        info = MANIFEST["tensors"][name]
        spec = CONTAINERS[info["container"]].spec
        nitem = int(np.prod(info["shape"]))
        used = sum(
            streams[f"{name}.vaq_{s}"].numel() for s in ("codes", "index", "scale")
        )
        predicted = spec.rate(info["fracs"])
        on_disk = 8 * used / nitem
        # Byte rounding can only push the packed rate up, and by less than the
        # three stream terminations' worth of slack.
        assert predicted <= on_disk < predicted + 24.0 / nitem, (
            name,
            predicted,
            on_disk,
        )
        assert want["bp"] == pytest.approx(predicted, abs=1e-9), name


def test_spec_rate_identity_is_independent_of_occupancy_shape():
    """The identity is linear in the occupancies, and they must sum to one."""
    expert = VaqSpec.parse("(64, 4, 4: [(3:1), (4:3)])")
    attn = VaqSpec.parse("(64, 4, 4: [(5:2), (6:2)])")
    assert (expert.S, expert.N, expert.K, expert.Q, expert.idx) == (64, 4, 4, 4, 2)
    assert (attn.S, attn.N, attn.K, attn.Q, attn.idx) == (64, 4, 4, 5, 2)
    # All-low-region and all-high-region bracket everything in between.
    assert expert.rate([1.0, 0.0]) < expert.rate([0.0, 1.0])
    assert attn.rate([1.0, 0.0]) < attn.rate([0.0, 1.0])
    assert expert.rate([1.0, 0.0]) == pytest.approx(2 / 4 + 3 + 4 / 64)
    assert attn.rate([0.0, 1.0]) == pytest.approx(2 / 4 + 6 + 5 / 64)
    with pytest.raises(VaqError):
        expert.rate([0.5])


def test_spec_rejects_malformed_strings():
    for bad in ("(64, 4, 3: [(3:1)])", "(0, 4, 4: [(3:1), (4:3)])", "nonsense"):
        with pytest.raises(VaqError):
            VaqSpec.parse(bad)


def test_spec_honours_an_explicit_q_over_the_rule():
    """What Q has to cover is the population's dynamic range, not its widths.

    The shipped checkpoint encodes attention at Q=7 and both expert containers at
    Q=5, neither of which the sec. 6 rule produces. The override has to survive
    construction, and the rule has to stay reportable so an override is auditable.
    """
    plain = VaqSpec.parse("(64, 4, 4: [(6:2), (7:2)])")
    assert (plain.Q, plain.q_rule) == (6, 6)
    raised = VaqSpec.parse("(64, 4, 4: [(6:2), (7:2)])", q=7)
    assert (raised.Q, raised.q_rule) == (7, 6)
    # Q is rate: one extra scale bit per S items, and nothing else moves.
    fracs = [0.5, 0.5]
    assert raised.rate(fracs) - plain.rate(fracs) == pytest.approx(1 / 64)
    assert list(raised.width_of_curve) == list(plain.width_of_curve)


def test_spec_q_survives_the_sidecar_round_trip():
    spec = VaqSpec.parse("(64, 4, 4: [(6:2), (7:2)])", q=7)
    d = spec.to_dict()
    assert d["q"] == 7
    assert VaqSpec.from_dict(d).Q == 7
    # A sidecar written before Q was recordable must still load, at the rule's value.
    d.pop("q")
    assert VaqSpec.from_dict(d).Q == 6


def test_spec_rejects_a_q_the_codec_cannot_use():
    for bad in (0, 1, -3):
        with pytest.raises(VaqError):
            VaqSpec.parse("(64, 4, 4: [(6:2), (7:2)])", q=bad)


# ---------------------------------------------------------------------------
# bit unpacking
# ---------------------------------------------------------------------------


def _pack_bits(values, widths):
    """LSB-first packer, restated here so the decoder is pinned against an
    independent implementation rather than against its own encoder."""
    buf = bytearray((sum(widths) + 7) // 8)
    pos = 0
    for value, width in zip(values, widths):
        for b in range(width):
            if (value >> b) & 1:
                buf[(pos + b) >> 3] |= 1 << ((pos + b) & 7)
        pos += width
    return torch.frombuffer(bytes(buf), dtype=torch.uint8)


def test_unpack_bits_round_trips_arbitrary_widths():
    g = torch.Generator().manual_seed(11)
    for _ in range(20):
        n = int(torch.randint(1, 400, (1,), generator=g))
        widths = torch.randint(1, 9, (n,), generator=g, dtype=torch.long)
        values = (torch.rand(n, generator=g) * 2.0 ** widths.float()).floor().long()
        values = torch.minimum(values, (1 << widths) - 1)
        buf = _pack_bits(values.tolist(), widths.tolist())
        assert torch.equal(unpack_bits(buf, widths, n), values)


def test_unpack_fixed_matches_the_variable_width_path():
    buf = torch.tensor([0b10110100, 0b00001111], dtype=torch.uint8)
    widths = torch.full((4,), 4, dtype=torch.long)
    assert torch.equal(unpack_fixed(buf, 4, 4), unpack_bits(buf, widths, 4))


def test_unpack_bits_rejects_streams_that_are_too_short():
    widths = torch.full((100,), 7, dtype=torch.long)
    with pytest.raises(VaqError, match="needed for"):
        unpack_bits(torch.zeros(4, dtype=torch.uint8), widths, 100)


def test_unpack_bits_rejects_widths_above_the_format_cap():
    with pytest.raises(VaqError, match="widths above"):
        unpack_bits(
            torch.zeros(8, dtype=torch.uint8), torch.full((4,), 9, dtype=torch.long), 4
        )


# ---------------------------------------------------------------------------
# sidecar validation
# ---------------------------------------------------------------------------


def test_sidecar_loads_and_covers_both_containers():
    raw, containers = load_sidecar(SIDECAR)
    assert raw["format"] == "vaq-v1"
    assert set(containers) >= {"expert", "attn"}
    for cont in containers.values():
        assert len(cont.curves) == cont.spec.K
        assert len(cont.thresholds) == len(cont.spec.regions) - 1
        for curve in cont.curves:
            assert all(b > a for a, b in zip(curve, curve[1:]))


def test_sidecar_rejects_a_tampered_payload():
    raw, _ = load_sidecar(SIDECAR)
    raw["tensors"][next(iter(raw["tensors"]))]["snr_db"] += 1.0
    with pytest.raises(ValueError, match="sha256"):
        validate_sidecar(raw)


def test_sidecar_rejects_an_unknown_format_tag():
    raw, _ = load_sidecar(SIDECAR)
    raw["format"] = "vaq-v0"
    with pytest.raises(ValueError, match="vaq-v0"):
        validate_sidecar(raw)


def _resign(raw: dict) -> dict:
    """Re-seal a tampered manifest so the integrity gate stops it *after* the
    semantic check.

    ``validate_sidecar`` verifies the digest before it looks at any curve, so a
    test that wants a specific rejection has to get past the digest first.
    """
    raw["sha256"] = json_sha(raw)
    return raw


def test_sidecar_admits_a_fused_moe_shape():
    """A fused ``[E, out, in]`` expert tensor is one VAQ entry, not E of them.

    Scale blocks are contiguous S-wide runs along the last axis and rows never
    interact, so folding the leading axes is exact and ``dequant`` decodes any
    rank. The manifest gate still required rank 2, which refused every real MoE
    checkpoint -- including every expert tensor this format was built for. It
    was caught by round-tripping a converted checkpoint, not by the fixture,
    because the fixture only ever stored matrices.
    """
    raw, _ = load_sidecar(SIDECAR)
    name = next(iter(raw["tensors"]))
    raw["tensors"][name]["shape"] = [512, 1280, 2560]
    validate_sidecar(_resign(raw))


def test_sidecar_rejects_a_rank_one_shape():
    """A vector has no scale blocks, so it cannot be a VAQ tensor at all."""
    raw, _ = load_sidecar(SIDECAR)
    name = next(iter(raw["tensors"]))
    raw["tensors"][name]["shape"] = [2560]
    with pytest.raises(ValueError, match=r"rank >= 2"):
        validate_sidecar(_resign(raw))


def test_sidecar_rejects_a_non_positive_dimension():
    raw, _ = load_sidecar(SIDECAR)
    name = next(iter(raw["tensors"]))
    raw["tensors"][name]["shape"] = [0, 2560]
    with pytest.raises(ValueError, match="non-positive"):
        validate_sidecar(_resign(raw))


def test_sidecar_rejects_levels_that_do_not_increase():
    raw, _ = load_sidecar(SIDECAR)
    raw["containers"]["expert"]["curves"][0][1] = raw["containers"]["expert"]["curves"][
        0
    ][0]
    with pytest.raises(ValueError, match="strictly increase"):
        validate_sidecar(_resign(raw))


def test_sidecar_rejects_levels_the_decode_table_cannot_hold():
    """A level that flushes to zero in float32 silently deletes a reconstruction.

    The manifest carries float64 and the decode table is float32, so ordinary
    rounding is expected and harmless (see the bound test). Underflow is not:
    the code still decodes, it just decodes to the wrong value forever.
    """
    raw, _ = load_sidecar(SIDECAR)
    curve = raw["containers"]["expert"]["curves"][0]
    curve[0] = 1e-50  # still ordered, still positive
    assert curve[0] < curve[1]
    with pytest.raises(ValueError, match="underflows float32"):
        validate_sidecar(_resign(raw))


def test_sidecar_rejects_subnormal_levels():
    """A subnormal float32 level lost its significant bits, not just its last one."""
    raw, _ = load_sidecar(SIDECAR)
    curve = raw["containers"]["expert"]["curves"][0]
    curve[0] = 1e-42  # float32 subnormal, not zero
    with pytest.raises(ValueError, match="subnormal"):
        validate_sidecar(_resign(raw))


def test_shipped_levels_round_to_float32_within_one_ulp():
    """The float64 -> float32 table rounding is the format's only codebook rounding.

    It has to stay negligible against a 3-6 bit codebook, and it is bounded by
    half a float32 ulp. If a future container stores levels that need more than
    that, the decode table is no longer the table the encoder fitted.
    """
    for name, cont in CONTAINERS.items():
        table = cont.level_table(torch.device("cpu"))
        assert table.dtype == torch.float32
        for ci, mags in enumerate(cont.curves):
            for li, v in enumerate(mags):
                got = table[sum(len(m) for m in cont.curves[:ci]) + li].item()
                assert abs(got - v) <= 2.0**-24 * abs(v), (name, ci, li, v, got)


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------


def test_decode_matches_the_committed_fixture():
    out = _decode_all()
    assert set(out) == set(EXPECTED)
    for name, want in EXPECTED.items():
        got = out[name]
        assert got.dtype == torch.float16
        assert tuple(got.shape) == tuple(MANIFEST["tensors"][name]["shape"])
        raw = got.contiguous().view(torch.uint16).numpy()
        assert hashlib.sha256(raw.tobytes()).hexdigest() == want["sha256_f16"], name
        # The reference codec multiplies in float64 and this decoder in float32,
        # so the two can straddle an fp16 tie. That is a property of the format,
        # not a bug -- but it has to stay a rounding of one unit on a handful of
        # elements, or something real has drifted.
        assert want["fp16_ties_vs_reference"] <= raw.size // 1000, name
        assert (
            want["sha256_f16_reference"] != want["sha256_f16"]
            or want["fp16_ties_vs_reference"] == 0
        ), name


def test_decode_recovers_the_recorded_snr_against_the_source():
    """The real gate: SNR against the tensor that was actually quantised.

    A wrong curve table, a wrong scale family, or a one-bit bitstream shift all
    survive every structural check above and cannot survive this one.
    """
    out = _decode_all()
    for name, want in EXPECTED.items():
        original = _source(name)
        assert out[name].shape == original.shape
        assert _snr(original, out[name]) == pytest.approx(want["snr_db"], abs=0.05), (
            name
        )


def test_decode_consumes_the_recorded_q():
    """Q is load-bearing, not decorative.

    Both committed fixture containers sit exactly at the sec. 6 rule's value, so a
    decoder that re-derived Q from the region widths instead of reading `spec.Q`
    would pass every other test in this file -- and would then read the scale stream
    of the real checkpoint at the wrong stride, corrupting every weight in it, since
    attention is stored at Q=7 and both expert containers at Q=5.

    Both directions are checked because they fail differently, and the difference is
    the point. Widening the stride asks the scale stream for more bytes than the
    tensor has, and the decoder refuses rather than reading off the end. Narrowing it
    stays in bounds, so nothing complains and the weight is simply wrong -- which is
    why the stride has to come from the sidecar and not from a rule.
    """
    name = "fixture.attn.in_proj_a.weight"
    info = MANIFEST["tensors"][name]
    cont = CONTAINERS[info["container"]]
    shape = tuple(info["shape"])
    original = _source(name)
    good = dequant(_payload(name), cont, shape, out_dtype=torch.float32)

    def at(q):
        return VaqContainer(
            cont.name,
            VaqSpec(cont.spec.S, cont.spec.N, list(cont.spec.regions), q=q),
            cont.curves,
            cont.thresholds,
        )

    with pytest.raises(VaqError):
        dequant(_payload(name), at(cont.spec.Q + 1), shape, out_dtype=torch.float32)

    narrow = dequant(
        _payload(name), at(cont.spec.Q - 1), shape, out_dtype=torch.float32
    )
    assert not torch.equal(good, narrow)
    assert _snr(original, narrow) < _snr(original, good) - 3.0


@pytest.mark.parametrize("chunk", [1, 3, 4096, 1 << 20])
def test_dequant_is_bit_identical_across_chunk_sizes(chunk):
    """Chunking the decode is a memory fix, so it must not move a single bit.

    The reference decoder's intermediates are one int64 per item, and a fused
    ``[512, 1280, 2560]`` expert needed well over 100 GB of them in one shot --
    the OOM killer killed a real converted checkpoint at load time. Walking row
    chunks instead means the code stream's bit position has to be carried across
    chunk boundaries, and it is only computable from the index stream, so an
    off-by-one in that carry is exactly the failure this pins. A chunk of one row
    is included because it maximises the number of carries.
    """
    streams = _streams()
    for name, info in MANIFEST["tensors"].items():
        cont = CONTAINERS[info["container"]]
        payload = VaqPayload(
            streams[f"{name}.vaq_codes"],
            streams[f"{name}.vaq_index"],
            streams[f"{name}.vaq_scale"],
            streams[f"{name}.vaq_meta"],
        )
        shape = tuple(info["shape"])
        whole = dequant(payload, cont, shape, out_dtype=torch.float32, chunk_items=0)
        part = dequant(payload, cont, shape, out_dtype=torch.float32, chunk_items=chunk)
        assert torch.equal(whole, part), (name, chunk)


def test_unpack_bits_bit_offset_agrees_with_a_full_pass():
    """Reading a suffix from an arbitrary bit must equal skipping it in a full pass.

    ``dequant`` relies on this to decode row chunks, and the code stream's widths
    vary per item, so the offset is a bit position rather than a byte position
    for every chunk after the first.
    """
    g = torch.Generator().manual_seed(7)
    widths = torch.randint(1, 9, (512,), generator=g, dtype=torch.long)
    vals = torch.randint(0, 256, (512,), generator=g, dtype=torch.long) & (
        (1 << widths) - 1
    )
    buf = _pack_bits(vals.tolist(), widths.tolist())
    assert torch.equal(unpack_bits(buf, widths, 512), vals)
    for cut in (1, 17, 63, 64, 255, 511):
        tail = unpack_bits(
            buf, widths[cut:], 512 - cut, bit_offset=int(widths[:cut].sum())
        )
        assert torch.equal(tail, vals[cut:]), cut


def test_decode_rate_matches_the_recorded_bits_per_item():
    streams = _streams()
    for name, want in EXPECTED.items():
        nitem = int(np.prod(MANIFEST["tensors"][name]["shape"]))
        used = sum(
            streams[f"{name}.vaq_{s}"].numel() for s in ("codes", "index", "scale")
        )
        # Packed streams are byte-rounded, so the on-disk rate can only be at
        # or above the encoder's own count, and never by much.
        assert want["bp"] - 1e-9 <= 8 * used / nitem <= want["bp"] + 0.05


def test_dequant_agrees_with_the_iterator():
    """Same answer whether reached through the hook or called directly."""
    out = _decode_all()
    for name in EXPECTED:
        info = MANIFEST["tensors"][name]
        direct = dequant(
            _payload(name), CONTAINERS[info["container"]], tuple(info["shape"])
        )
        assert torch.equal(direct, out[name])


def test_dequant_fuses_leading_axes_for_stacked_moe_tensors():
    """A fused MoE tensor ``[E, out, K]`` decodes as the folded ``[E*out, K]``.

    Real checkpoints store all 512 experts of a layer in one tensor, so this is
    the shape the converter actually emits. Scale blocks run along the last axis
    and rows never interact, so folding is exact -- and if it were not, every
    expert after the first would decode against the wrong scales.
    """
    name = next(iter(EXPECTED))
    info = MANIFEST["tensors"][name]
    rows, cols = info["shape"]
    cont = CONTAINERS[info["container"]]
    flat = dequant(_payload(name), cont, (rows, cols))
    for e in (1, 2, 8):
        if rows % e:
            continue
        stacked = dequant(_payload(name), cont, (e, rows // e, cols))
        assert stacked.shape == (e, rows // e, cols)
        assert torch.equal(stacked.reshape(rows, cols), flat)


def test_dequant_rejects_a_trailing_dim_that_is_not_a_multiple_of_s():
    name = next(iter(EXPECTED))
    info = MANIFEST["tensors"][name]
    with pytest.raises(VaqError, match="not a multiple of S"):
        dequant(
            _payload(name),
            CONTAINERS[info["container"]],
            (info["shape"][0], info["shape"][1] - 1),
        )


def test_payload_requires_all_four_streams():
    name = next(iter(EXPECTED))
    partial = {
        k: v
        for k, v in _streams().items()
        if k.startswith(f"{name}.") and not k.endswith(".vaq_scale")
    }
    with pytest.raises(VaqError, match="missing VAQ streams"):
        VaqPayload.from_checkpoint(name, partial)


def test_payload_rejects_a_truncated_meta_stream():
    with pytest.raises(VaqError, match="vaq_meta is 5 bytes"):
        VaqPayload(
            torch.zeros(4, dtype=torch.uint8),
            torch.zeros(1, dtype=torch.uint8),
            torch.zeros(1, dtype=torch.uint8),
            torch.zeros(3, dtype=torch.uint8),
        )


# ---------------------------------------------------------------------------
# weight-iterator hook
# ---------------------------------------------------------------------------


def test_iterator_decodes_vaq_entries_and_passes_everything_else_through():
    passthrough = {"some.norm.weight": torch.ones(8), "other.bias": torch.zeros(3)}
    out = dict(
        wrap_weights_iterator(_coded_entries() + list(passthrough.items()), DATA)
    )

    for key, value in passthrough.items():
        assert key in out and torch.equal(out[key], value)
    assert set(k for k in out if k in EXPECTED) == set(EXPECTED)
    # The raw streams must not leak into the model's namespace.
    assert not [
        k
        for k in out
        if any(k.endswith(s) for s in STREAM_SUFFIXES) or k.endswith(".source")
    ]


def test_iterator_is_order_independent():
    """One tensor's streams can land in different shards, in any order."""
    entries = _coded_entries()
    forward = dict(wrap_weights_iterator(entries, DATA))
    backward = dict(wrap_weights_iterator(list(reversed(entries)), DATA))
    for name in forward:
        assert torch.equal(forward[name], backward[name])


def test_iterator_fails_closed_on_a_missing_stream():
    entries = [e for e in _coded_entries() if not e[0].endswith(".vaq_scale")]
    with pytest.raises(VaqError, match="incomplete VAQ entries"):
        list(wrap_weights_iterator(entries, DATA))


def test_a_filtered_stream_makes_no_claim_about_the_checkpoint():
    """A caller that filters before touching the tensors is not loading a model.

    The PLE offload worker asks ``get_all_weights`` for the n-gram table and
    nothing else, so that 49 GiB is never read. VAQ used to treat that stream as
    a whole checkpoint and reported all 788 manifest tensors as never supplied,
    which killed the boot in a process that was never meant to see them. Under
    ``complete=False`` neither end-of-stream check applies -- not the missing
    manifest tensors, and not an entry whose sibling streams the filter dropped.
    """
    foreign = [("ple.ngram_embedding.weight", torch.ones(4, 4))]
    assert dict(wrap_weights_iterator(foreign, DATA, complete=False)) == dict(foreign)

    partial = [e for e in _coded_entries() if not e[0].endswith(".vaq_scale")]
    out = dict(wrap_weights_iterator(partial + foreign, DATA, complete=False))
    assert "ple.ngram_embedding.weight" in out
    assert not any(n in out for n in EXPECTED), "a half entry must not be emitted"


def test_an_unfiltered_stream_still_reports_what_it_never_saw():
    """The same content with no filter must still fail.

    Without this, a guard that simply never checked would pass the test above.
    Dropping one whole entry is the shape of a real checkpoint/manifest mismatch,
    and it is exactly what the completeness check exists to catch.
    """
    victim = next(n for n in EXPECTED)
    entries = [e for e in _coded_entries() if not e[0].startswith(f"{victim}.")]
    with pytest.raises(VaqError, match="never supplied"):
        list(wrap_weights_iterator(entries, DATA))
    # ...and the identical stream is acceptable once it is declared partial.
    dict(wrap_weights_iterator(entries, DATA, complete=False))


def test_iterator_fails_closed_on_a_duplicate_stream():
    entries = _coded_entries()
    victim = next(n for n, _ in entries if n.endswith(".vaq_codes"))
    with pytest.raises(VaqError, match="appeared twice"):
        list(wrap_weights_iterator(entries + [(victim, torch.zeros(1))], DATA))


def test_iterator_refuses_a_tensor_shipped_both_dense_and_coded():
    entries = _coded_entries()
    dense = next(n for n, _ in entries if n.endswith(".vaq_codes")).removesuffix(
        ".vaq_codes"
    )
    with pytest.raises(VaqError, match="refusing to guess"):
        list(wrap_weights_iterator(entries + [(dense, torch.zeros(1))], DATA))


def test_iterator_is_a_noop_without_a_sidecar(tmp_path):
    entries = [("a.weight", torch.ones(2)), ("b.weight", torch.zeros(2))]
    assert [n for n, _ in wrap_weights_iterator(entries, tmp_path)] == [
        "a.weight",
        "b.weight",
    ]


def test_iterator_honours_the_requested_dtype():
    """A bf16 model must not be rounded through fp16 on the way in.

    bf16 has fewer mantissa bits than the fp16 levels, so the double rounding
    does cost a little accuracy -- the point of the test is that the loss is
    bounded, which it only is if we rounded once and not twice.
    """
    out = dict(wrap_weights_iterator(_coded_entries(), DATA, out_dtype=torch.bfloat16))
    for name in EXPECTED:
        assert out[name].dtype == torch.bfloat16
        assert _snr(_source(name), out[name]) == pytest.approx(
            EXPECTED[name]["snr_db"], abs=0.35
        ), name


# ---------------------------------------------------------------------------
# config registration
# ---------------------------------------------------------------------------


def test_vaq_is_a_registered_quantization_method():
    assert "vaq" in QUANTIZATION_METHODS
    assert get_quantization_config("vaq") is VaqConfig
    assert VaqConfig.get_name() == "vaq"
    assert VaqConfig.get_config_filenames() == [SIDECAR_NAME]


def test_vaq_config_is_inert_without_the_row_kernels():
    """No kernels means no packed layers, and that has to be the default.

    A wheel built without arch 7.0, or one predating these kernels, must still
    load a VAQ checkpoint exactly as it always did: everything decodes densely
    and every layer keeps its unquantized method. If the claim did not check for
    the kernels, the weights iterator would hand byte blobs to dense loaders.
    """
    monkey = VaqConfig.from_config(_read_json(SIDECAR))
    assert monkey.packed is vaq_module.has_vaq_row_ops()
    if vaq_module.has_vaq_row_ops():
        pytest.skip("this build has the row kernels; see the claiming tests")
    linear = object.__new__(ReplicatedLinear)
    # "Inert" means unquantized, not declined. LinearBase raises when a quant
    # config hands it None, so declining a linear is expressed by handing it
    # UnquantizedLinearMethod -- see the docstring on get_quant_method.
    assert isinstance(
        monkey.get_quant_method(linear, "fixture.attn.in_proj_a"),
        UnquantizedLinearMethod,
    )
    assert monkey.get_quant_method(torch.nn.LayerNorm(4), "norm") is None
    assert monkey.get_quant_method(SimpleNamespace(), "whatever") is None


def test_vaq_config_gates_capability_and_dtype():
    assert VaqConfig.get_min_capability() == 70
    assert set(VaqConfig.get_supported_act_dtypes()) >= {torch.float16, torch.bfloat16}


def test_vaq_config_describes_each_container():
    """`describe_rates` is reached by logging, so it must not touch absent fields.

    It used to read `container.fracs`, which VaqContainer does not carry, and to
    call `rate_identity`, which is a property returning a constant formula. Both
    raised, and nothing exercised it -- the method is only used for log lines.
    """
    config = VaqConfig.from_config(_read_json(SIDECAR))
    described = config.describe_rates()
    assert set(described) == set(config.containers)
    assert described, "fixture sidecar has no containers"
    for name, text in described.items():
        assert isinstance(text, str) and text
        assert str(config.spec_by_container[name]) == text


def test_vaq_config_never_overrides_an_explicit_choice():
    assert (
        VaqConfig.override_quantization_method({"quant_method": "fp8"}, "fp8") is None
    )


def test_vaq_config_rejects_a_broken_sidecar():
    raw = _read_json(SIDECAR)
    raw["format"] = "vaq-v9"
    with pytest.raises(ValueError, match="vaq-v9"):
        VaqConfig.from_config(raw)


# ---------------------------------------------------------------------------
# resident (packed-in-memory) representation
# ---------------------------------------------------------------------------

from vllm.model_executor.layers.vaq_resident import VaqResident  # noqa: E402


def _resident(name: str) -> VaqResident:
    rec = MANIFEST["tensors"][name]
    return VaqResident(
        name, _payload(name), CONTAINERS[rec["container"]], tuple(rec["shape"])
    )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
@pytest.mark.parametrize("split", [1, 2, 3, 7, 17, None])
def test_resident_row_window_is_bit_identical_to_dequant(name, split):
    """The guarantee the later CUDA kernel will be scored against.

    ``VaqResident`` re-derives every bit position independently of ``dequant``,
    which walks the streams once and carries the position forward. Row 0 is the
    only row whose code offset is trivially zero, so a wrong sub-chunks-per-row
    or a wrong index/scale bit stride is invisible unless a window starts partway
    through the tensor. That makes this the test that matters, and it is the same
    class of bug the fused-shape and nspr defects were.
    """
    m = MANIFEST["tensors"][name]["shape"][0]
    ref = dequant(
        _payload(name),
        CONTAINERS[MANIFEST["tensors"][name]["container"]],
        tuple(MANIFEST["tensors"][name]["shape"]),
        out_dtype=torch.float16,
    )
    res = _resident(name)

    if split is None:
        got = res.decode(torch.float16)
        assert torch.equal(got.view(ref.shape), ref), "whole-tensor decode differs"
        return

    outs, r0 = [], 0
    while r0 < m:
        r1 = min(m, r0 + split)
        outs.append(res.decode_rows(r0, r1, torch.float16))
        r0 = r1
    got = torch.cat(outs, dim=0)
    assert got.shape == ref.shape, f"{got.shape} vs {ref.shape}"
    assert torch.equal(got, ref), (
        f"row-window decode differs at split={split}: "
        f"{int((got != ref).sum())} of {ref.numel()} elements"
    )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
@pytest.mark.parametrize("chunk_items", [1, 5, 64, 4096])
def test_resident_chunked_decode_is_bit_identical(name, chunk_items):
    """Internal chunking must not disturb a single bit.

    ``decode_rows`` walks row sub-chunks to bound its temporaries, and each chunk
    re-derives its own code bit position from ``row_bits`` and its own index and
    scale bit offsets. An off-by-one in any of those three is silent corruption,
    and the unbounded path cannot catch it because it never splits. A chunk size
    of 1 row is the harshest case the arithmetic can be given.
    """
    rec = MANIFEST["tensors"][name]
    ref = dequant(
        _payload(name),
        CONTAINERS[rec["container"]],
        tuple(rec["shape"]),
        out_dtype=torch.float16,
    )
    res = _resident(name)
    got = res.decode_rows(0, res.m, torch.float16, chunk_items=chunk_items)
    assert got.shape == ref.shape
    assert torch.equal(got.view(ref.shape), ref)


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_offsets_are_sealed_by_the_code_stream_length(name):
    """A disagreeing index stream must fail loudly, not decode to wrong numbers.

    The code stream is variable-width, so the only way to notice that the derived
    row offsets no longer describe it is that the total they predict fails to land
    within the stream's final padding byte. Without that check a single corrupted
    index byte shifts every later row and yields plausible-looking garbage.
    """
    rec = MANIFEST["tensors"][name]
    cont = CONTAINERS[rec["container"]]
    p = _payload(name)
    spec = cont.spec
    bad = p.index.clone()
    # Every 2-bit index is a legal curve for these specs, so this changes a
    # sub-chunk's width rather than naming a curve outside the spec.
    bad[0] = bad[0] ^ (1 << (spec.idx - 1))
    with pytest.raises(VaqError, match="code stream"):
        VaqResident(
            name, VaqPayload(p.codes, bad, p.scale, p.meta), cont, tuple(rec["shape"])
        )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_actually_beats_dense_in_memory(name):
    """The reason this module exists.

    ``dequant`` reaches the same bits but leaves a full-width tensor resident.
    If a change ever makes the packed form plus its offset table larger than the
    fp16 weight, this representation has stopped earning its keep and the whole
    premise is gone.
    """
    res = _resident(name)
    assert res.resident_bytes() < res.dense_bytes(torch.float16), (
        f"{res.name}: packed {res.resident_bytes()} B is not smaller than "
        f"dense {res.dense_bytes(torch.float16)} B"
    )
    assert res.compression(torch.float16) > 2.0, repr(res)
    # The offset table is derived data; it must not be the thing that eats the
    # saving, since it is the only overhead this representation adds.
    table = int(res.row_bits.numel()) * res.row_bits.element_size()
    assert table < 0.10 * res.resident_bytes(), f"offset table is {table} B"


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_row_offsets_are_monotonic_and_terminate_at_the_total(name):
    res = _resident(name)
    off = res.row_bits
    assert int(off[0]) == 0
    assert int(off[-1]) == res._total_code_bits
    assert bool((off[1:] > off[:-1]).all()), "a row consumed no code bits"
    assert int(off[-1]) <= int(res.codes.numel()) << 3


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_rejects_a_row_window_outside_the_tensor(name):
    res = _resident(name)
    m = res.m
    for r0, r1 in [(-1, 4), (0, m + 1), (m, m - 1)]:
        with pytest.raises(VaqError):
            res.decode_rows(r0, r1)


# ---------------------------------------------------------------------------
# the fused row-range kernel, and the seam that reaches it
# ---------------------------------------------------------------------------

from vllm.model_executor.layers import vaq as vaq_mod  # noqa: E402
from vllm.model_executor.layers import vaq_resident as vres_mod  # noqa: E402
from vllm.model_executor.layers.vaq import has_vaq_row_ops  # noqa: E402

_HAS_ROW_OPS = has_vaq_row_ops()
_HAS_CUDA = torch.cuda.is_available()


def _resident_on(name: str, device: torch.device) -> VaqResident:
    """The fixture resident with its streams on `device`.

    ``VaqResident`` places itself where the payload already is, which is how a
    loader keeps packed bytes on the card without a second copy, so moving it
    means moving the payload before construction.
    """
    p = _payload(name)
    moved = VaqPayload(
        p.codes.to(device),
        p.index.to(device),
        p.scale.to(device),
        p.meta.to(device),
    )
    rec = MANIFEST["tensors"][name]
    return VaqResident(
        name, moved, CONTAINERS[rec["container"]], tuple(rec["shape"])
    )


def test_row_op_support_is_reported_not_assumed():
    """A wheel without arch 7.0 must still import, decode, and say so.

    The fallback is correct but ~50x slower on a V100, so "it works" is not
    enough information for whoever is deciding whether to keep weights packed.
    The predicate and the resolver have to agree, or a caller that trusts the
    predicate gets the slow path and never finds out.
    """
    assert has_vaq_row_ops() is (vaq_mod._resolve_row_ops() is not None)


_NO_IMAGE = "no kernel image is available for execution on the device"


def test_a_whole_tensor_kernel_that_cannot_launch_falls_back(monkeypatch):
    """Registered is not the same as runnable.

    An extension built for one architecture raises at *launch* on another, and
    the shipped `_C` carries sm_70 cubins and nothing else. Every card in this
    box is sm_70, so the branch should never fire in production; it is tested
    anyway because the alternative to catching it is a boot that dies at the
    first decode while a correct reference decoder sits two lines away.
    """
    name = sorted(MANIFEST["tensors"])[0]
    rec = MANIFEST["tensors"][name]
    cont = CONTAINERS[rec["container"]]
    shape = tuple(rec["shape"])
    want = dequant(_payload(name), cont, shape, out_dtype=torch.float16)

    def raiser(*a, **kw):
        raise RuntimeError(_NO_IMAGE)

    monkeypatch.setattr(vaq_mod, "_CUDA_DECODE_RESOLVED", True)
    monkeypatch.setattr(vaq_mod, "_CUDA_DECODE_OP", raiser)
    monkeypatch.setattr(vaq_mod, "_CUDA_DECODE_CHECKED", False)

    got = vaq_mod._cuda_decode(_payload(name), cont, shape, torch.float16)
    assert got is not None, "a launch failure must still return the reference"
    assert torch.equal(got, want)
    assert vaq_mod._CUDA_DECODE_OP is None, (
        "a kernel that could not launch stayed in service"
    )


@pytest.mark.skipif(not _HAS_CUDA, reason="needs a CUDA device")
def test_a_row_kernel_that_cannot_launch_falls_back(monkeypatch):
    """The same bargain on the packed-resident path.

    Asserted against the reference decode rather than just a None, because the
    point of retiring the kernel is that the model still gets correct numbers.
    """
    name = sorted(MANIFEST["tensors"])[0]
    res = _resident_on(name, torch.device("cuda"))
    rows = min(8, res.m)

    def raiser(*a, **kw):
        raise RuntimeError(_NO_IMAGE)

    monkeypatch.setattr(vres_mod, "_resolve_row_ops", lambda: (raiser, raiser))
    monkeypatch.setattr(vres_mod, "_DEVICE_DECODE_CHECKED", False)
    monkeypatch.setattr(vres_mod, "_DEVICE_DECODE_OK", True)

    assert res.decode_rows_on_device(0, rows) is None
    assert vres_mod._DEVICE_DECODE_CHECKED, "the launch was never attempted"
    assert not vres_mod._DEVICE_DECODE_OK, (
        "a kernel that could not launch stayed in service"
    )

    ref = dequant(
        _payload(name),
        CONTAINERS[MANIFEST["tensors"][name]["container"]],
        tuple(MANIFEST["tensors"][name]["shape"]),
        out_dtype=torch.float16,
    ).to("cuda")
    assert torch.equal(res.decode_rows(0, rows, torch.float16), ref[:rows])


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_still_decodes_when_the_kernel_is_absent(name):
    """The degraded path, exercised unconditionally.

    Asserting only when the ops are missing would mean the branch that every
    wheel predating these kernels depends on goes untested the moment they ship.
    So: when they are absent, the device path must decline rather than raise,
    and the torch path must still produce the reference.
    """
    res = _resident(name)
    got = res.decode_rows_on_device(0, min(4, res.m))
    if not _HAS_ROW_OPS:
        assert got is None, "declining must be None, not an exception"
        assert res._pad_len is None, "padding must not be built for a torch decode"
        assert res._scale_tab is None
    ref = dequant(
        _payload(name),
        CONTAINERS[MANIFEST["tensors"][name]["container"]],
        tuple(MANIFEST["tensors"][name]["shape"]),
        out_dtype=torch.float16,
    )
    m = res.m
    assert torch.equal(res.decode_rows(0, m, torch.float16), ref)


@pytest.mark.skipif(not (_HAS_CUDA and _HAS_ROW_OPS), reason="needs the sm70 ops")
@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_resident_device_decode_is_bit_identical(name):
    """The port, scored through the object the server actually uses.

    Scoring the ops directly proves the arithmetic. This proves the seam: that
    ``decode_rows`` reaches the op at all, that the streams it hands over are
    padded, and that the scale table it builds matches what the reference
    computes per element. A dispatch condition that quietly never fires would
    pass an op-level test and cost 50x in production, so the comparison is
    against ``dequant`` itself rather than against the resident's own torch
    path -- if both resident paths fell back to torch this would still pass.
    """
    res = _resident_on(name, torch.device("cuda"))
    # Close the vacuous pass. If the resident's own self-check ever retired the
    # kernel, every decode below silently comes back from torch and matches
    # dequant anyway -- a green run that scored nothing. Only the device path
    # sets _DEVICE_DECODE_CHECKED, so arming it and watching it trip is how we
    # know the kernel actually ran, and _DEVICE_DECODE_OK says it agreed.
    vres_mod._DEVICE_DECODE_CHECKED = False
    vres_mod._DEVICE_DECODE_OK = True
    res.decode_rows(0, min(8, res.m), torch.float16)
    assert vres_mod._DEVICE_DECODE_CHECKED, "the device path never ran"
    assert vres_mod._DEVICE_DECODE_OK, "the resident retired the kernel as unsafe"

    ref = dequant(
        _payload(name),
        CONTAINERS[MANIFEST["tensors"][name]["container"]],
        tuple(MANIFEST["tensors"][name]["shape"]),
        out_dtype=torch.float16,
    ).to("cuda")
    m = res.m
    rows = min(64, m)
    for r0, r1 in [(0, rows), (0, m), (m - 1, m)]:
        got = res.decode_rows(r0, r1, torch.float16)
        assert got.is_cuda, "the device decode came back to the host"
        want = ref[r0:r1]
        assert torch.equal(got, want), (
            f"device decode differs on rows [{r0},{r1}): "
            f"{int((got != want).sum())} of {want.numel()}"
        )


@pytest.mark.skipif(not (_HAS_CUDA and _HAS_ROW_OPS), reason="needs the sm70 ops")
def test_resident_device_path_is_gated_on_dtype_and_chunking():
    """Two requests that must not be answered by the kernel.

    ``chunk_items`` is how a caller bounds the walk, and the kernel has no such
    bound; ``float32`` is wider than the kernel's output, and returning fp16
    cast up would be silently lossy. Both have to fall through. The probe is the
    one-shot self-check flag, which only the device path sets.
    """
    name = sorted(MANIFEST["tensors"])[0]
    res = _resident_on(name, torch.device("cuda"))
    rows = min(8, res.m)

    res.decode_rows(0, rows, torch.float16)
    assert vres_mod._DEVICE_DECODE_CHECKED, "the kernel never ran"

    vres_mod._DEVICE_DECODE_CHECKED = False
    got = res.decode_rows(0, rows, torch.float16, chunk_items=4096)
    assert not vres_mod._DEVICE_DECODE_CHECKED, "chunk_items was ignored"
    assert torch.equal(got, res.decode_rows(0, rows, torch.float16)), (
        "the bounded walk and the kernel returned different values"
    )

    vres_mod._DEVICE_DECODE_CHECKED = False
    wide = res.decode_rows(0, rows, torch.float32)
    assert not vres_mod._DEVICE_DECODE_CHECKED, "a wider dtype used the fp16 kernel"
    assert wide.dtype is torch.float32
    # Not torch.equal(wide, ...float()): the fp32 path returns the unrounded
    # product while the fp16 path rounds it, so the two legitimately differ by
    # the cast. Compare after the same rounding, which is the real claim -- that
    # the two paths agree modulo the dtype the caller asked for.
    assert torch.equal(
        wide.to(torch.float16), res.decode_rows(0, rows, torch.float16)
    ), "the fp32 and fp16 paths disagree beyond the cast"


# ---------------------------------------------------------------------------
# slicing a packed tensor, which is what tensor parallelism has to do
# ---------------------------------------------------------------------------

from vllm.model_executor.layers.vaq_resident import (
    _row_offsets,  # noqa: E402
    slice_packed,  # noqa: E402
)


def _sliced_resident(name: str, r0: int, r1: int) -> VaqResident:
    rec = MANIFEST["tensors"][name]
    spec = CONTAINERS[rec["container"]].spec
    sub = slice_packed(
        _payload(name), spec, rec["shape"][0], rec["shape"][-1], r0, r1
    )
    return VaqResident(
        f"{name}[{r0}:{r1}]",
        sub,
        CONTAINERS[rec["container"]],
        (r1 - r0, rec["shape"][-1]),
    )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
@pytest.mark.parametrize("split", [1, 2, 3, 7, 17, None])
def test_a_packed_slice_decodes_to_the_same_rows(name, split):
    """The requirement behind sharding, stated where it can actually be checked.

    A rank that owns rows ``[r0, r1)`` must decode exactly what it would have
    decoded from the unsharded tensor. If the cut were misaligned by a bit the
    decoded values would still be numbers -- plausible, smooth, and wrong -- and
    nothing downstream could tell. So the comparison is bit-exact, and the
    windows include a single row and a row at the end, because a slice starting
    at bit 0 is the one case that works by accident.
    """
    m = MANIFEST["tensors"][name]["shape"][0]
    full = _resident(name)
    if split is None:
        ranges = [(0, m)]
    else:
        ranges = [(r0, min(m, r0 + split)) for r0 in range(0, m, split)]
    for r0, r1 in ranges:
        sub = _sliced_resident(name, r0, r1)
        got = sub.decode(torch.float16)
        want = full.decode_rows(r0, r1, torch.float16)
        assert got.shape == want.shape, f"{got.shape} vs {want.shape}"
        assert torch.equal(got, want), (
            f"slice [{r0},{r1}) differs: "
            f"{int((got != want).sum())} of {want.numel()}"
        )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
@pytest.mark.parametrize("experts", [2, 4])
def test_a_fused_bank_slices_into_its_experts(name, experts):
    """Cut a packed ``[E, out, in]`` bank into E independent experts.

    This is the operation a packed MoE method performs once per expert at load
    time, and it is the reason expert parallelism is available at all: a rank
    holding 128 of 512 experts keeps exactly those 128 packed banks and never
    sees the rest. The existing slice tests cut at arbitrary row counts; this
    one cuts at *expert* boundaries and at the gate/up halves inside an expert,
    because those are the offsets the loader actually asks for. ``gate_up_proj``
    is ``[512, 1280, 2560]`` with gate and up concatenated along the row axis,
    so the deconcatenation ``FusedMoE.load_weights`` does with ``chunk(2, 1)``
    has to be reproducible as two row ranges -- if it were not, EP would be
    unavailable and the experts would have to be decoded dense.
    """
    rec = MANIFEST["tensors"][name]
    rows, cols = rec["shape"]
    if rows % experts:
        pytest.skip(f"{name} has {rows} rows, not divisible by {experts}")
    cont = CONTAINERS[rec["container"]]
    spec = cont.spec
    per = rows // experts

    bank = VaqResident(name, _payload(name), cont, (experts, per, cols))
    # Folding the leading axes is what makes a bank addressable as rows at all.
    assert (bank.m, bank.k) == (rows, cols)

    payload = _payload(name)
    for e in range(experts):
        whole = slice_packed(payload, spec, rows, cols, e * per, (e + 1) * per)
        got = VaqResident(
            f"{name}[e{e}]", whole, cont, (1, per, cols)
        ).decode(torch.float16)
        want = bank.decode_rows(e * per, (e + 1) * per, torch.float16)
        assert torch.equal(got.reshape(per, cols), want), f"expert {e} differs"

        # And the halves of that expert are independently addressable, which is
        # the gate/up split. Concatenating them must rebuild the expert exactly.
        half = per // 2
        lo = VaqResident(
            f"{name}[e{e}.lo]",
            slice_packed(payload, spec, rows, cols, e * per, e * per + half),
            cont,
            (1, half, cols),
        ).decode(torch.float16)
        hi = VaqResident(
            f"{name}[e{e}.hi]",
            slice_packed(payload, spec, rows, cols, e * per + half, (e + 1) * per),
            cont,
            (1, per - half, cols),
        ).decode(torch.float16)
        assert torch.equal(
            torch.cat([lo.reshape(half, cols), hi.reshape(per - half, cols)], dim=0),
            want,
        ), f"expert {e} does not survive its gate/up split"


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_a_resident_slice_matches_one_that_recomputed_its_offsets(name):
    """``VaqResident.slice`` reuses the parent's row offsets; it must not drift.

    ``slice_packed`` can derive the row offset table itself or take it as an
    argument, and the resident always takes the cached one because deriving it
    costs a full pass over the index stream -- eight seconds on a real expert
    bank, once per expert, which is most of a fourteen-hour load. A cached table
    that disagreed with a fresh one would be a silent corruption of every expert
    in the model, so the two paths are compared bit-for-bit here, on the whole
    tensor and at a cut that is neither the start nor a round number.

    The second half is the reason the method exists at all: the slice must own
    its bytes. A sub-resident that aliased the parent's streams would decode the
    right numbers and pin all 512 experts in memory on every rank.
    """
    rec = MANIFEST["tensors"][name]
    m, k = rec["shape"][0], rec["shape"][-1]
    full = _resident(name)
    for r0, r1 in [(0, m), (m // 3, m // 3 + max(1, m // 5)), (m - 1, m)]:
        fast = full.slice(r0, r1)
        slow = _sliced_resident(name, r0, r1)
        assert fast.m == r1 - r0 and fast.k == k
        for attr in ("codes", "index", "scale", "meta"):
            a, b = getattr(fast, attr), getattr(slow, attr)
            assert torch.equal(a, b), f"[{r0},{r1}) {attr} differs from a recompute"
        assert torch.equal(
            fast.decode(torch.float16), full.decode_rows(r0, r1, torch.float16)
        ), f"[{r0},{r1}) decodes differently from the parent"

    sub = full.slice(m // 4, m // 2)
    assert sub.codes.data_ptr() != full.codes.data_ptr(), "the slice aliased the parent"
    assert sub.codes.numel() < full.codes.numel(), "the slice copied the parent"


def test_slicing_a_resident_does_not_rederive_the_row_offsets(monkeypatch):
    """The cost of cutting a bank is the offset table, so the cut must not rebuild it.

    Measured on the server against a real ``[512,1280,2560]`` bank: slicing 128
    experts took 12.7 s, of which 0.1 s was moving bytes. The rest was
    ``_row_offsets`` walking the index stream once per expert, for a table the
    parent had already derived and which differs only by a constant shift. Across
    98 banks on 4 ranks that is most of a 40-minute boot, and on the device it was
    the transient allocation that tipped a nearly-full card into an OOM.

    Byte-for-byte equality cannot catch this -- a recompute and a rebase agree,
    which is the point of the other test. Only the call count distinguishes them,
    so that is what is asserted here.
    """
    rec = next(iter(MANIFEST["tensors"].values()))
    m = rec["shape"][0]
    name = next(k for k, v in MANIFEST["tensors"].items() if v is rec)
    full = _resident(name)

    calls = {"n": 0}
    real = vres_mod._row_offsets

    def counting(*a, **kw):
        calls["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(vres_mod, "_row_offsets", counting)
    calls["n"] = 0
    for r0, r1 in [(0, 1), (m // 3, m // 3 + max(1, m // 5)), (m - 1, m)]:
        sub = full.slice(r0, r1)
        assert sub.m == r1 - r0
    assert calls["n"] == 0, f"slice re-derived the table {calls['n']} times"

    # And the table it did keep is the parent's, rebased -- not merely equal in
    # value to a fresh derivation, but the shift of the parent's own entries.
    r0, r1 = m // 3, m // 3 + max(1, m // 5)
    sub = full.slice(r0, r1)
    assert int(sub.row_bits[0]) == 0, "a slice's stream must start at bit zero"
    assert torch.equal(
        sub.row_bits, full.row_bits[r0 : r1 + 1] - full.row_bits[r0]
    ), "the slice's offsets are not the parent's rebased"
    assert sub.total_code_bits == int(full.row_bits[r1] - full.row_bits[r0])


def test_a_supplied_row_bits_table_is_checked_before_use():
    """A table is only skipped-over work if it is the right table for this resident.

    Passing one bypasses the derivation, so the cheap structural checks are the
    only thing between a mismatched table and every row after the mismatch
    decoding from the wrong bit.
    """
    name = sorted(MANIFEST["tensors"])[0]
    rec = MANIFEST["tensors"][name]
    m, k = rec["shape"][0], rec["shape"][-1]
    full = _resident(name)
    cont = CONTAINERS[rec["container"]]
    p = _payload(name)

    with pytest.raises(VaqError, match="covers"):
        VaqResident(name, p, cont, (m, k), row_bits=full.row_bits[:-1])
    with pytest.raises(VaqError, match="int64"):
        VaqResident(name, p, cont, (m, k), row_bits=full.row_bits.to(torch.int32))
    # Right length, wrong tensor: the slack test is what has to catch this, and it
    # does, because a table that does not end where the code stream ends cannot
    # leave a slack in [0, 8).
    with pytest.raises(VaqError, match="row offsets"):
        VaqResident(
            name, p, cont, (m, k),
            row_bits=torch.arange(m + 1, dtype=torch.long) * 3,
        )


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_a_packed_slice_costs_its_share_of_the_parent(name):
    """A slice that copied the parent would pass every correctness test above.

    Sharding exists to save VRAM, so the byte count is the claim being made and
    it has to be asserted rather than assumed. Tolerance is one byte per stream:
    the ceiling of a bit count is not additive across a cut.
    """
    rec = MANIFEST["tensors"][name]
    spec = CONTAINERS[rec["container"]].spec
    p = _payload(name)
    m, k = rec["shape"][0], rec["shape"][-1]
    spr = k // spec.N
    bpr = k // spec.S
    r0, r1 = m // 3, m // 3 + max(1, m // 5)
    sub = slice_packed(p, spec, m, k, r0, r1)

    row_bits, _ = _row_offsets(p.index, spec, m, k)
    want_codes = (int(row_bits[r1]) - int(row_bits[r0]) + 7) // 8
    want_index = ((r1 - r0) * spr * spec.idx + 7) // 8
    want_scale = ((r1 - r0) * bpr * spec.Q + 7) // 8
    for label, got, want in [
        ("codes", int(sub.codes.numel()), want_codes),
        ("index", int(sub.index.numel()), want_index),
        ("scale", int(sub.scale.numel()), want_scale),
    ]:
        assert abs(got - want) <= 1, f"{label}: slice is {got} bytes, want {want}"
    if r1 > r0:
        assert sub.codes.numel() < p.codes.numel(), "the slice copied the parent"


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
def test_two_halves_partition_the_code_stream(name):
    """Every bit of the parent belongs to exactly one half.

    A missing bit loses weight data; a duplicated bit means two ranks decode the
    same codes and a sharded sum silently double-counts. Both are invisible to a
    per-rank correctness check, which is why this one is about byte counts.
    """
    rec = MANIFEST["tensors"][name]
    spec = CONTAINERS[rec["container"]].spec
    p = _payload(name)
    m, k = rec["shape"][0], rec["shape"][-1]
    mid = m // 2
    lo = slice_packed(p, spec, m, k, 0, mid)
    hi = slice_packed(p, spec, m, k, mid, m)
    for label, a, b, whole in [
        ("codes", int(lo.codes.numel()), int(hi.codes.numel()),
         int(p.codes.numel())),
        ("index", int(lo.index.numel()), int(hi.index.numel()),
         int(p.index.numel())),
        ("scale", int(lo.scale.numel()), int(hi.scale.numel()),
         int(p.scale.numel())),
    ]:
        assert a + b - 1 <= whole <= a + b + 1, (
            f"{label}: {a} + {b} does not partition {whole}"
        )


def test_slicing_rejects_a_range_outside_the_tensor():
    name = sorted(MANIFEST["tensors"])[0]
    rec = MANIFEST["tensors"][name]
    spec = CONTAINERS[rec["container"]].spec
    p = _payload(name)
    m, k = rec["shape"][0], rec["shape"][-1]
    for r0, r1 in [(-1, 2), (0, m + 1), (m, m - 1)]:
        with pytest.raises(VaqError):
            slice_packed(p, spec, m, k, r0, r1)


# ---------------------------------------------------------------------------
# packed blobs: the four streams as one tensor
# ---------------------------------------------------------------------------


def test_blob_round_trips_all_four_streams():
    for name in sorted(MANIFEST["tensors"]):
        rec = MANIFEST["tensors"][name]
        p = _payload(name)
        blob = pack_blob(name, rec["container"], tuple(rec["shape"]), p)
        assert blob.dtype is torch.uint8 and blob.ndim == 1

        got_name, got_container, got_shape, got = unpack_blob(blob)
        assert (got_name, got_container, got_shape) == (
            name,
            rec["container"],
            tuple(rec["shape"]),
        )
        for stream in ("codes", "index", "scale", "meta"):
            assert torch.equal(getattr(got, stream), getattr(p, stream)), stream


def test_a_blob_survives_the_load_path_unchanged():
    """The claim that makes packing worth anything: it cannot change a number.

    Comparing the decoded blob against the decoded *stream* is the whole
    correctness argument for the container. Anything that drifted here would
    silently move every weight in the model.
    """
    for name in sorted(MANIFEST["tensors"]):
        rec = MANIFEST["tensors"][name]
        shape = tuple(rec["shape"])
        container = CONTAINERS[rec["container"]]
        via_blob = dequant(
            unpack_blob(pack_blob(name, rec["container"], shape, _payload(name)))[3],
            container,
            shape,
        )
        assert torch.equal(via_blob, dequant(_payload(name), container, shape))


def test_blob_is_recognised_and_others_are_not():
    name = sorted(MANIFEST["tensors"])[0]
    rec = MANIFEST["tensors"][name]
    blob = pack_blob(name, rec["container"], tuple(rec["shape"]), _payload(name))
    assert is_vaq_blob(blob)
    assert not is_vaq_blob(torch.zeros(64, dtype=torch.float16))
    assert not is_vaq_blob(torch.zeros(64, dtype=torch.uint8))
    assert not is_vaq_blob(blob.unsqueeze(0))
    assert not is_vaq_blob(torch.zeros(2, dtype=torch.uint8))
    assert not is_vaq_blob(blob.to(torch.int32))


def test_blob_rejects_a_corrupt_header():
    name = sorted(MANIFEST["tensors"])[0]
    rec = MANIFEST["tensors"][name]
    blob = pack_blob(name, rec["container"], tuple(rec["shape"]), _payload(name))
    bad = blob.clone()
    bad[0] = ord("X")
    with pytest.raises(VaqError, match="wrong magic"):
        unpack_blob(bad)

    short = blob[: blob.numel() - 8]
    with pytest.raises(VaqError, match="trailing bytes"):
        unpack_blob(short)

    truncated = blob[:15]
    with pytest.raises(VaqError, match="truncated"):
        unpack_blob(truncated)


def test_packed_tensor_names_separates_the_two_ranks():
    """Both ranks pack, but only rank 2 may claim a *linear*.

    Rank 3 became packable when `VaqFusedMoEMethod` arrived, and the weights
    iterator wants both ranks while the linear claim set must stay rank-2 only --
    an expert bank's owner is `mlp.experts`, which is exactly the shape of owner
    the merged-module rule matches on. Hence the `ranks` argument rather than one
    set for everything.
    """
    tensors = {
        "a.q_proj.weight": {"shape": [512, 2560], "container": "attn"},
        "b.experts.gate_up_proj.weight": {
            "shape": [512, 1280, 2560],
            "container": "expert",
        },
        "c.norm.weight": {"shape": [2560]},
        "d.no_shape": {},
    }
    assert packed_tensor_names(tensors, ranks=(2,)) == {"a.q_proj.weight"}
    assert packed_tensor_names(tensors, ranks=(3,)) == {"b.experts.gate_up_proj.weight"}
    assert packed_tensor_names(tensors) == {
        "a.q_proj.weight",
        "b.experts.gate_up_proj.weight",
    }


def test_packed_tensor_names_leaves_out_a_module_that_cannot_be_quantized():
    """The hyper-connection mixes are built with ``quant_config=None``.

    ``hyperconnection.py`` constructs its linears that way on purpose and stages
    their weights on the CPU, so no quant config is ever consulted for them and
    a blob handed to their loader would die on shape. They have to be decoded at
    load instead, which the iterator already does for anything outside this set.
    """
    tensors = {
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": {
            "shape": [320, 10240],
            "container": "attn",
        },
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": {
            "shape": [320, 10240],
            "container": "attn",
        },
        "language_model.model.layers.3.mlp_hyper_connection.block_inject_weight.weight": {
            "shape": [320, 10240],
            "container": "attn",
        },
        "model.language_model.layers.0.self_attn.q_proj.weight": {
            "shape": [12288, 2560],
            "container": "attn",
        },
    }
    assert packed_tensor_names(tensors) == {
        "model.language_model.layers.0.self_attn.q_proj.weight"
    }


def test_an_unreceivable_tensor_is_decoded_even_when_packing_is_on(monkeypatch):
    """The exclusion has to reach the iterator, not just the claim rule.

    The checkpoint ships the hyper-connection mixes as coded streams and ships
    no dense copy, so "not packed" must mean "decoded here" rather than
    "absent". This aliases a fixture tensor onto a hyper-connection name and
    checks the two names take different paths from the same streams.
    """
    alias = (
        "model.language_model.layers.0.attn_hyper_connection"
        ".input_mix_weight_down.weight"
    )
    info = dict(MANIFEST["tensors"][ATTN])
    extended = dict(MANIFEST["tensors"])
    extended[alias] = info
    monkeypatch.setattr(
        vaq_module,
        "load_vaq_manifest",
        lambda _d: ({**MANIFEST, "tensors": extended}, CONTAINERS),
    )
    monkeypatch.setattr(vaq_module, "_PACKED_REQUESTED", True)

    entries = list(_coded_entries())
    for suffix in STREAM_SUFFIXES:
        entries.append((f"{alias}.{suffix}", _streams()[f"{ATTN}.{suffix}"]))

    pack = packed_tensor_names(extended)
    assert ATTN in pack and alias not in pack

    out = dict(wrap_weights_iterator(entries, DATA))
    assert is_vaq_blob(out[ATTN])
    got = out[alias]
    assert not is_vaq_blob(got)
    assert tuple(got.shape) == tuple(info["shape"])
    assert torch.equal(
        got,
        dequant(_payload(ATTN), CONTAINERS[info["container"]], tuple(info["shape"])),
    )


def test_iterator_packs_rank_two_and_the_numbers_do_not_move(monkeypatch):
    monkeypatch.setattr(vaq_module, "_PACKED_REQUESTED", True)
    out = dict(wrap_weights_iterator(_coded_entries(), DATA))
    for name in EXPECTED:
        assert is_vaq_blob(out[name]), name
        _, container, shape, payload = unpack_blob(out[name])
        assert torch.equal(
            dequant(payload, CONTAINERS[container], shape),
            dequant(_payload(name), CONTAINERS[container], tuple(
                MANIFEST["tensors"][name]["shape"])),
        )


def test_iterator_still_decodes_when_packing_was_not_requested():
    """The default. A stray vaq.json must not change what a loader receives."""
    assert vaq_module.packed_weights_requested() is False
    out = dict(wrap_weights_iterator(_coded_entries(), DATA))
    for name in EXPECTED:
        assert not is_vaq_blob(out[name])
        assert out[name].shape == tuple(MANIFEST["tensors"][name]["shape"])


def test_the_packed_decision_arrives_even_in_a_process_that_never_decided_it():
    """The four TP workers never ran `VaqConfig.__init__`, and must still pack.

    The first real serve died with "claimed as a VAQ weight but the checkpoint
    offered a dense (48, 2560) tensor": the API server logged `490 packed`, the
    workers logged `0 kept packed`. Each worker had attached `VaqLinearMethod`
    and then refused the dense weight its own iterator produced, because the
    flag lived in process memory and a deserialized config does not run
    `__init__`. This is that worker: no global set, decision passed in.
    """
    assert vaq_module.packed_weights_requested() is False
    out = dict(wrap_weights_iterator(_coded_entries(), DATA, packed=True))
    for name in EXPECTED:
        assert is_vaq_blob(out[name]), name


def test_the_passed_flag_beats_the_process_global():
    """A config that says no says no, even in a process that said yes.

    Otherwise the legacy global would still be able to hand a byte blob to a
    dense loader, which is the failure the flag exists to prevent.
    """
    monkey = pytest.MonkeyPatch()
    monkey.setattr(vaq_module, "_PACKED_REQUESTED", True)
    try:
        out = dict(wrap_weights_iterator(_coded_entries(), DATA, packed=False))
    finally:
        monkey.undo()
    for name in EXPECTED:
        assert not is_vaq_blob(out[name])


def test_a_deserialized_config_carries_the_decision_but_not_the_global():
    """Why the loader reads the attribute instead of trusting the global.

    Unpickling does not run `__init__`, so the attribute is the only part of the
    decision that crosses a process boundary. Asserting the global stayed down
    is the point: if a future change made unpickling restore it, passing the
    attribute would look redundant and could be "cleaned up" into this bug.
    """
    monkey = pytest.MonkeyPatch()
    monkey.setattr(vaq_module, "has_vaq_row_ops", lambda: True)
    monkey.setattr(vaq_module, "_PACKED_REQUESTED", False)
    config = VaqConfig.from_config(_read_json(SIDECAR))
    assert config.packed is True, "row ops present, so packing was granted"
    assert vaq_module.packed_weights_requested() is True

    # A fresh worker: nothing in its memory says anything about VAQ.
    monkey.setattr(vaq_module, "_PACKED_REQUESTED", False)
    arrived = pickle.loads(pickle.dumps(config))

    assert arrived.packed is True
    assert vaq_module.packed_weights_requested() is False
    monkey.undo()


def test_the_loader_asks_the_live_config_not_the_model_config():
    """Where the loader reads the decision from, pinned to the one object that has it.

    `model_config.quant_config` looks like the obvious source and is not one:
    this fork keeps the quantization config on `VllmConfig`, so the "obvious"
    version raises AttributeError in the middle of a load instead of answering no.
    """
    import vllm.model_executor.model_loader.default_loader as dl
    from vllm.config import ModelConfig

    assert not hasattr(ModelConfig, "quant_config"), (
        "ModelConfig gained a quant_config; check whether it is the same object"
        " the workers hold before switching the loader back to it"
    )

    monkey = pytest.MonkeyPatch()
    for cfg, want in [
        (None, False),
        (SimpleNamespace(quant_config=None), False),
        (SimpleNamespace(quant_config=SimpleNamespace(packed=False)), False),
        (SimpleNamespace(quant_config=SimpleNamespace(packed=True)), True),
    ]:
        monkey.setattr(dl, "get_current_vllm_config_or_none", lambda cfg=cfg: cfg)
        assert dl.vaq_packed_weights_wanted() is want, cfg
    monkey.undo()


# ---------------------------------------------------------------------------
# claiming: which layers get a VAQ method
# ---------------------------------------------------------------------------


def _claiming_config() -> VaqConfig:
    """A config that will claim, whatever this build happens to contain.

    ``packed`` is normally the answer to "does this build have the kernels", and
    the CPU box running these tests has none. The claiming logic is independent
    of that, so it is set directly rather than faked at a lower level.
    """
    config = VaqConfig.from_config(_read_json(SIDECAR))
    config.packed = True
    return config


def test_config_claims_a_packed_weight_by_its_layer_relative_name():
    config = _claiming_config()
    # The same weight, reached through three different absolute prefixes: the
    # checkpoint's own, the model's remapped one, and MTP's second copy.
    for prefix in [
        "fixture.attn.in_proj_a",
        "model.language_model.layers.11.fixture.attn.in_proj_a",
        "mtp.layers.0.fixture.attn.in_proj_a",
    ]:
        layer = object.__new__(ReplicatedLinear)
        assert isinstance(config.get_quant_method(layer, prefix), VaqLinearMethod), (
            prefix
        )


def test_config_claims_a_merged_module_by_its_owner():
    """A merged module has no checkpoint name; its owner is all there is."""
    config = _claiming_config()
    for cls in (MergedColumnParallelLinear, QKVParallelLinear):
        merged = object.__new__(cls)
        got = config.get_quant_method(
            merged, "model.layers.4.fixture.attn.gate_up_proj"
        )
        assert isinstance(got, VaqLinearMethod), cls.__name__


def test_config_leaves_everything_else_unquantized():
    config = _claiming_config()
    plain = object.__new__(ReplicatedLinear)
    merged = object.__new__(MergedColumnParallelLinear)
    cases = [
        # A sibling of a VAQ weight that is not itself one.
        (plain, "layers.2.fixture.attn.rotary_emb"),
        # Right leaf, wrong module: shape-only matching would claim this, and
        # the router gate really is the same shape as k_proj in this model.
        (plain, "layers.2.mlp.gate"),
        # A merged module whose owner has no packed weights.
        (merged, "layers.2.mlp.experts.gate_up_proj"),
    ]
    for layer, prefix in cases:
        got = config.get_quant_method(layer, prefix)
        assert isinstance(got, UnquantizedLinearMethod), prefix
    for layer in (torch.nn.LayerNorm(4), SimpleNamespace()):
        assert config.get_quant_method(layer, "fixture.attn.in_proj_a") is None


def test_a_declined_linear_still_gets_a_method():
    """``LinearBase`` raises if a quant config hands it nothing at all.

    Declining has to be an explicit unquantized method, or a VAQ checkpoint
    cannot be loaded by a model that has any linear outside the manifest --
    which is every model, since the router gate never is. A non-linear is the
    opposite: it falls back on its own, and handing it a method would claim
    layers this format knows nothing about.
    """
    config = _claiming_config()
    for cls in (
        ReplicatedLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    ):
        layer = object.__new__(cls)
        got = config.get_quant_method(layer, "layers.3.some.where.unpacked")
        assert isinstance(got, UnquantizedLinearMethod), cls.__name__
    assert config.get_quant_method(torch.nn.LayerNorm(4), "fixture.attn") is None


@pytest.mark.parametrize(
    "prefix",
    [
        # The checkpoint's spelling, and the model's, after its own
        # ``hf_to_vllm_mapper`` rewrote the root. Both have to reach the
        # ``hyper_connection_mixer`` entry in the manifest.
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        "language_model.model.hyper_connection_mixer.input_mix_weight_up",
        "language_model.hyper_connection_mixer.input_mix_weight_up",
        "model.hyper_connection_mixer.input_mix_weight_up",
    ],
)
def test_config_recognises_a_weight_outside_any_layer_under_either_root(prefix):
    """Weights above the first layer have no ``layers.N.`` to anchor on.

    Everything else in the manifest is inside a layer, where the layer index
    makes the root prefix irrelevant, so this is the one case where the two
    spellings of the model root have to be reconciled explicitly -- and it
    fails silently, leaving two tensors dense while the iterator still packs
    them.
    """
    config = _claiming_config()
    config._packed_names = config._packed_names | {
        "hyper_connection_mixer.input_mix_weight_up"
    }
    layer = object.__new__(ReplicatedLinear)
    got = config.get_quant_method(layer, prefix)
    assert isinstance(got, VaqLinearMethod), prefix


# ---------------------------------------------------------------------------
# VaqFusedMoEMethod: a fused expert block that stays packed
# ---------------------------------------------------------------------------

from vllm.model_executor.layers.fused_moe import FusedMoE  # noqa: E402
from vllm.model_executor.layers.quantization.vaq_moe import (  # noqa: E402
    VaqFusedMoEMethod,
)
from vllm.model_executor.layers.vaq_resident import (  # noqa: E402
    GEMV_MAX_TOKENS,
)


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors are two names for one buffer.

    This is the predicate the expert loader used to use, and the one a test has to
    reach for to say "these two objects are the same bank" -- the loader itself
    compares ``data_ptr`` and ``numel`` inline now, because a cut bank shares no
    storage with the blob it came from.
    """
    return (a.data_ptr() == b.data_ptr()) and (a.numel() == b.numel())


def _moe_config():
    """The fixture config, told it has a rank-3 bank at ``mlp.experts``.

    The shipped fixture is two rank-2 tensors, so nothing in it can name an
    expert block. Injecting the owner set is enough to exercise the claiming
    rule, which is a set membership test on names and does not care whether the
    bank's bytes exist.
    """
    config = _claiming_config()
    config._moe_owners = {"mlp.experts"}
    return config


def _fake_moe() -> FusedMoE:
    """A FusedMoE that exists only to be identified.

    ``get_quant_method`` reads nothing off a fused block but its class and its
    ``moe_config``, and a real one insists on a process group, a vllm config and
    a router. ``moe_config`` is what the method is handed as ``self.moe``, and the
    method reads the parallel layout out of it at construction -- so it has to be
    a real-shaped stub, not None, even for a test that only checks the class.
    """
    layer = object.__new__(FusedMoE)
    layer.moe_config = _fused_moe_config()
    return layer


@pytest.mark.parametrize(
    "prefix",
    [
        "model.language_model.layers.3.mlp.experts",
        "model.layers.3.mlp.experts",
        "mtp.layers.0.mlp.experts",
    ],
)
def test_config_claims_a_fused_expert_block_by_its_owner(prefix):
    """A ``FusedMoE`` is claimed by its own layer-relative name.

    It has no checkpoint weight name to match -- ``gate_up_proj`` is one of two
    banks behind it -- so the owner of the rank-3 entries is the only handle. The
    three prefixes are the same module seen through the checkpoint's naming, the
    model's remapped naming and MTP's second copy.
    """
    config = _moe_config()
    got = config.get_quant_method(_fake_moe(), prefix)
    assert isinstance(got, VaqFusedMoEMethod), prefix


def test_config_does_not_let_an_expert_bank_claim_a_linear():
    """The rank-3 owner set must not reach the linear branch.

    ``mlp.experts`` is an owner just like ``self_attn``, so a single shared owner
    set would let a merged linear under ``mlp`` be claimed by an expert bank it
    has nothing to do with -- and the resulting load dies much later, with a blob
    in a linear's weight loader.
    """
    config = _moe_config()
    merged = object.__new__(MergedColumnParallelLinear)
    for prefix in ("layers.2.mlp.experts", "layers.2.mlp.experts.gate_up_proj"):
        got = config.get_quant_method(merged, prefix)
        assert not isinstance(got, VaqLinearMethod), prefix
        assert isinstance(got, UnquantizedLinearMethod), prefix
    # And a FusedMoE is not a LinearBase, so the linear names cannot claim it.
    assert config.get_quant_method(_fake_moe(), "fixture.attn.in_proj_a") is None


class _FakeMoELayer(torch.nn.Module):
    """Enough of a FusedMoE to load into and to cut a bank against.

    A real one needs a process group, a vllm config and a router. The method
    reads the expert map, the global expert count, the activation, and the device
    of a registered parameter, and nothing else. It has to be a real
    ``torch.nn.Module`` rather than a bare shell because ``create_weights`` calls
    ``register_parameter``, which refuses to run before ``Module.__init__``.
    """

    def __init__(self, global_ids: list[int], n_total: int | None = None) -> None:
        super().__init__()
        self.global_num_experts = n_total if n_total is not None else (
            max(global_ids) + 1 if global_ids else 0
        )
        self.activation = SimpleNamespace(value="silu")
        self.apply_router_weight_on_input = False
        self.moe_config = SimpleNamespace(
            hidden_dim=2560,
            intermediate_size_per_partition=8,
            is_act_and_mul=True,
        )
        self.expert_map = torch.full((self.global_num_experts,), -1, dtype=torch.int32)
        for local, g in enumerate(global_ids):
            self.expert_map[g] = local

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        return int(self.expert_map[expert_id])


def _fused_moe_config(tp_size: int = 1, ep_size: int = 4,
                intermediate_size_per_partition: int = 8) -> SimpleNamespace:
    """The slice of ``FusedMoEConfig`` that ``VaqFusedMoEMethod`` reads.

    A real one is built by ``FusedMoE.__init__`` from a vllm config and a process
    group. The method only ever touches ``moe_parallel_config`` at construction
    and the shapes at load time, and both are plain dataclasses.
    """
    return SimpleNamespace(
        hidden_dim=2560,
        intermediate_size_per_partition=intermediate_size_per_partition,
        is_act_and_mul=True,
        moe_parallel_config=SimpleNamespace(
            tp_size=tp_size, ep_size=ep_size, use_ep=tp_size == 1,
        ),
    )


def _moe_method(experts: int) -> VaqFusedMoEMethod:
    method = VaqFusedMoEMethod(
        _claiming_config(), _fused_moe_config(), "layers.0.mlp.experts")
    method._num_local_experts = experts
    return method


@pytest.mark.parametrize("name", sorted(MANIFEST["tensors"]))
@pytest.mark.parametrize("experts", [2, 4])
def test_a_fused_moe_bank_is_cut_into_its_local_experts(name, experts):
    """Expert parallelism, checked where it is actually implemented.

    ``_cut_bank_cpu`` is the only place a rank decides which experts it keeps, and
    a mistake here is not a crash -- it is a rank computing with the wrong
    expert's weights while every shape still lines up. So the check is bit-exact
    against the uncut bank, and the expert map deliberately holds a *subset* with
    holes, because that is what an EP rank's map looks like and it is the case
    where an off-by-one in the global-to-local bookkeeping would land an expert's
    rows in its neighbour's slot.
    """
    rec = MANIFEST["tensors"][name]
    rows, cols = rec["shape"]
    if rows % experts:
        pytest.skip(f"{name} has {rows} rows, not divisible by {experts}")
    cont = CONTAINERS[rec["container"]]
    per = rows // experts
    bank = VaqResident(name, _payload(name), cont, (experts, per, cols))

    # Keep experts 0, 2, ... so half the map is -1.
    keep = [e for e in range(experts) if e % 2 == 0]
    layer = _FakeMoELayer(keep, experts)
    method = _moe_method(len(keep))
    blob = pack_blob(name, rec["container"], (experts, per, cols), _payload(name))

    got, shape = method._cut_bank_cpu(layer, blob, "w13")
    assert shape == (per, cols)
    assert len(got) == len(keep)
    for slot, g in enumerate(keep):
        assert torch.equal(
            got[slot].decode(torch.float16), bank.decode_rows(g * per, (g + 1) * per)
        ), f"expert {g} landed in slot {slot} wrongly"
        assert got[slot].resident_bytes() < bank.resident_bytes() // 2, (
            "the rank kept more than its share of the bank"
        )
        # The size report only means anything if the slice owns its bytes. A view
        # would report the same number while pinning the whole bank, which is the
        # difference between a rank holding 15 GiB and holding 62.
        for stream in ("codes", "index", "scale"):
            sub = getattr(got[slot], stream).untyped_storage()
            whole = getattr(bank, stream).untyped_storage()
            assert sub is not whole, f"expert {g}'s {stream} stream is a view"


def test_a_fused_moe_loader_takes_blobs_and_refuses_dense_weights():
    """The interception point, and the failure it has to produce.

    A blob is 1-D, so ``FusedMoE.load_weights`` cannot tell it is a fused bank
    (it tests ``dim() == 3``) and would hand it to the default loader as a
    single-expert weight. Overriding ``param.weight_loader`` is what stops that,
    and the counterpart -- a *dense* tensor arriving at a layer claimed as
    packed -- has to name the layer rather than quietly write zeros.
    """
    config = _claiming_config()
    method = VaqFusedMoEMethod(config, _fused_moe_config(), "layers.0.mlp.experts")
    layer = _FakeMoELayer(list(range(4)))
    method.create_weights(
        layer,
        num_experts=4,
        hidden_size=2560,
        intermediate_size_per_partition=8,
        params_dtype=torch.float16,
        weight_loader=lambda *a, **k: pytest.fail("the default loader ran"),
    )

    name = EXPERT
    rec = MANIFEST["tensors"][name]
    blob = pack_blob(name, rec["container"], (4, 16, 2560), _payload(name))
    w13 = layer.w13_weight
    # gate_up_proj arrives twice, as w1 then w3, with expert_id as the chunk index.
    # Each hand-off goes through the loader's own `unsqueeze(0).unbind()`, which
    # is what the real FusedMoE.load_weights does to a 1-D blob -- passing `blob`
    # twice here is what let this test stay green while every real MoE layer
    # raised. See test_a_fused_moe_layer_tolerates_a_fresh_view_of_the_same_bank.
    for shard, eid in [("w1", 0), ("w3", 1)]:
        assert w13.weight_loader(
            param=w13,
            loaded_weight=blob.unsqueeze(0).unbind()[0],
            weight_name="mlp.experts.w13_weight",
            shard_id=shard,
            expert_id=eid,
            return_success=True,
        )
    w2 = layer.w2_weight
    w2.weight_loader(
        param=w2,
        loaded_weight=blob.unsqueeze(0).unbind()[0],
        weight_name="mlp.experts.w2_weight",
        shard_id="w2",
        expert_id=0,
        return_success=True,
    )
    # The cut already happened, on the host, so what the layer holds is experts --
    # not the blob. `test_the_loader_does_not_keep_the_bank_it_cut` is what proves
    # the blob is gone.
    for key in ("w13", "w2"):
        residents, shape = layer._vaq_banks[key]
        assert shape == (16, 2560)
        assert len(residents) == 4
        assert all(r.shape == (16, 2560) for r in residents)

    with pytest.raises(VaqError, match="layers.0.mlp.experts"):
        w13.weight_loader(
            param=w13,
            loaded_weight=torch.zeros(4, 16, 2560, dtype=torch.float16),
            weight_name="mlp.experts.w13_weight",
            shard_id="w1",
            expert_id=0,
            return_success=True,
        )
    with pytest.raises(VaqError, match="shards w1/w3/w2"):
        w13.weight_loader(
            param=w13,
            loaded_weight=blob,
            weight_name="mlp.experts.w13_weight",
            shard_id="w0",
            expert_id=0,
            return_success=True,
        )


def test_a_fused_moe_layer_tolerates_a_fresh_view_of_the_same_bank():
    """The same bank handed over as two different objects is still one bank.

    The first boot that reached a real MoE layer with packing on died with
    "two different packed banks arrived for w13". Nothing was wrong with the
    checkpoint -- it ships exactly one `gate_up_proj` per layer. The guard was
    asking the wrong question: a blob is 1-D, so `FusedMoE.load_weights` skips
    its `dim() == 3` fused branch and runs `unsqueeze(0).unbind()`, which mints
    a new view per call. Measured on the server: same `data_ptr`, same `numel`,
    `is` False.

    The test that should have caught this passed `blob` twice, because it was
    written from what I believed the loader did rather than from its code. That
    is why this one builds its tensors the way the loader does.
    """
    method, layer = _moe_method_with_loader()
    w13 = layer.w13_weight
    blob = _expert_blob()

    cuts: list[str] = []
    real_cut = method._cut_bank_cpu

    def counting(layer_, blob_, key):
        cuts.append(key)
        return real_cut(layer_, blob_, key)

    method._cut_bank_cpu = counting  # type: ignore[method-assign]

    first = blob.unsqueeze(0).unbind()[0]
    second = blob.unsqueeze(0).unbind()[0]
    assert first is not second, "the loader's own transformation must produce a new view"
    assert _same_storage(first, second)

    for shard, eid in [("w1", 0), ("w3", 1)]:
        assert w13.weight_loader(
            param=w13,
            loaded_weight={"w1": first, "w3": second}[shard],
            weight_name="mlp.experts.w13_weight",
            shard_id=shard,
            expert_id=eid,
            return_success=True,
        )
    # One bank, one cut. The second hand-off is recognised and dropped, which
    # matters more than it did when the cut was deferred: cutting is ~11 s of
    # slicing per bank, and doing it twice per layer per boot is not free.
    assert cuts == ["w13"]
    assert layer._vaq_seen["w13"] == (first.data_ptr(), first.numel())


def test_a_fused_moe_layer_still_refuses_two_real_banks():
    """Relaxing identity to storage must not silence the guard it replaced.

    Two banks over the same key is a checkpoint or claiming fault worth stopping
    for, so the check has to keep firing when the bytes genuinely differ.
    """
    method, layer = _moe_method_with_loader()
    w13 = layer.w13_weight
    blob = _expert_blob()
    w13.weight_loader(
        param=w13,
        loaded_weight=blob,
        weight_name="mlp.experts.w13_weight",
        shard_id="w1",
        expert_id=0,
        return_success=True,
    )
    other = pack_blob(
        EXPERT,
        MANIFEST["tensors"][EXPERT]["container"],
        (4, 16, 2560),
        _payload(EXPERT),
    )
    assert not _same_storage(blob, other)
    with pytest.raises(VaqError, match="two different packed banks"):
        w13.weight_loader(
            param=w13,
            loaded_weight=other,
            weight_name="mlp.experts.w13_weight",
            shard_id="w3",
            expert_id=1,
            return_success=True,
        )


def _expert_blob() -> torch.Tensor:
    rec = MANIFEST["tensors"][EXPERT]
    return pack_blob(EXPERT, rec["container"], (4, 16, 2560), _payload(EXPERT))


def _moe_method_with_loader():
    """A method and layer wired up exactly as `create_weights` wires a real one."""
    method = VaqFusedMoEMethod(
        _claiming_config(), _fused_moe_config(), "layers.0.mlp.experts")
    layer = _FakeMoELayer(list(range(4)))
    method.create_weights(
        layer,
        num_experts=4,
        hidden_size=2560,
        intermediate_size_per_partition=8,
        params_dtype=torch.float16,
    )
    return method, layer


def test_a_fused_moe_layer_refuses_a_half_loaded_block():
    """A block that got one of its two banks must not run."""
    config = _claiming_config()
    method = VaqFusedMoEMethod(config, _fused_moe_config(), "layers.0.mlp.experts")
    layer = _FakeMoELayer(list(range(4)))
    method.create_weights(
        layer,
        num_experts=4,
        hidden_size=2560,
        intermediate_size_per_partition=8,
        params_dtype=torch.float16,
    )
    name = EXPERT
    blob = pack_blob(
        name, MANIFEST["tensors"][name]["container"], (4, 16, 2560), _payload(name)
    )
    w13 = layer.w13_weight
    w13.weight_loader(
        param=w13,
        loaded_weight=blob,
        weight_name="mlp.experts.w13_weight",
        shard_id="w1",
        expert_id=0,
        return_success=True,
    )
    assert set(layer._vaq_banks) == {"w13"}
    with pytest.raises(VaqError, match="w13"):
        method.process_weights_after_loading(layer)


def test_the_loader_does_not_keep_the_bank_it_cut():
    """The whole reason the cut happens in the loader rather than after the load.

    ``process_weights_after_loading`` runs after ``load_weights`` returns, so
    deferring the cut kept every MoE layer's full bank alive at once: 62.19 GiB of
    expert streams per rank, measured off this checkpoint's shard headers, 248 GiB
    across four ranks on a box with 125 GB. The kernel OOM-killed three ranks
    silently and rank 0 reported only the survivor's gloo "Connection reset by
    peer".

    A weakref is the direct check. `del` and a memory measurement would also pass
    if the resident held a view of the blob, which is the regression to guard.
    """
    import weakref

    method, layer = _moe_method_with_loader()
    w13 = layer.w13_weight
    blob = _expert_blob()
    kept = weakref.ref(blob)
    w13.weight_loader(
        param=w13,
        loaded_weight=blob,
        weight_name="mlp.experts.w13_weight",
        shard_id="w1",
        expert_id=0,
        return_success=True,
    )
    assert kept() is not None, "the bank is still live while the loader holds it"
    del blob
    assert kept() is None, (
        "the loader kept the bank it cut from; a rank would hold all 512 experts "
        "instead of the 128 it owns"
    )
    residents, _shape = layer._vaq_banks["w13"]
    assert len(residents) == 4


def test_packed_experts_refuse_tensor_parallelism():
    """A rank must own whole experts, because a packed stream cuts on rows only.

    This is the failure that ended the second serve: the checkpoint's fused bank
    is the full ``[512, 1280, 2560]``, and at TP=4 without expert parallelism the
    layer wants ``(320, 2560)``. That surfaced as a shape mismatch saying the bank
    had to be ``[gate; up]`` along its rows, which was true but useless -- the real
    problem was the launch flags. The guard has to name them, and has to fire in
    ``create_weights`` rather than after every bank has streamed past.
    """
    method = VaqFusedMoEMethod(
        _claiming_config(), _fused_moe_config(tp_size=4, ep_size=1), "experts")
    layer = _FakeMoELayer(list(range(4)))
    with pytest.raises(VaqError, match="enable-expert-parallel"):
        method.create_weights(
            layer,
            num_experts=4,
            hidden_size=2560,
            intermediate_size_per_partition=2,
            params_dtype=torch.float16,
        )


def test_expert_parallelism_is_accepted_without_a_word():
    """The same construction under EP must pass silently.

    Without this, a guard that simply always raised would satisfy the test above.
    EP is the configuration that works, so it has to be exercised, not assumed.
    """
    method, layer = _moe_method_with_loader()
    assert method._tp_size == 1
    assert layer._vaq_banks == {}          # create_weights ran to completion


def _routed_method(keep: list[int], n_experts: int):
    """A cut bank plus the maps `apply` reads, without the shape gate.

    ``process_weights_after_loading`` insists w13 is ``[E, 2I, H]`` and w2 is
    ``[E, H, I]`` with both ``H`` and ``I`` multiples of ``S=64``, and the shipped
    fixture is two rank-2 tensors of width 2560 -- it cannot express such a pair.
    The routing logic does not care what the two banks' shapes mean, so the
    residents are cut by the real code and wired up here.
    """
    rec = MANIFEST["tensors"][EXPERT]
    cont = CONTAINERS[rec["container"]]
    rows, cols = rec["shape"]
    per = rows // n_experts
    layer = _FakeMoELayer(keep, n_experts)
    method = _moe_method(len(keep))
    blob = pack_blob(EXPERT, rec["container"], (n_experts, per, cols), _payload(EXPERT))
    method._w13, shape13 = method._cut_bank_cpu(layer, blob, "w13")
    method._w2, shape2 = method._cut_bank_cpu(layer, blob, "w2")
    method._shape13, method._shape2 = shape13, shape2
    method._build_expert_maps(layer, len(keep), torch.device("cpu"))
    bank = VaqResident(EXPERT, _payload(EXPERT), cont, (n_experts, per, cols))
    return method, layer, bank, per, cols


def test_a_fused_moe_step_decodes_and_renumbers_only_the_routed_experts(monkeypatch):
    """The slot <-> expert pairing, which nothing downstream can detect.

    ``apply`` builds a scratch buffer holding one row-slab per *routed* expert and
    an ``expert_map`` that says which global expert lives in which slot. Get the
    two out of step and every shape still matches, the kernel still runs, and the
    model quietly multiplies each token by a different expert's weights. So the
    check is against the uncut bank, expert by expert, and the map is compared
    entry by entry -- including the -1s, because a missing -1 makes a rank compute
    an expert it does not hold.

    The expert map deliberately has holes and the routing deliberately names
    experts this rank does not have, which is the ordinary case under expert
    parallelism rather than an edge case.
    """
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe

    keep, n_experts = [1, 3], 4
    method, layer, bank, per, cols = _routed_method(keep, n_experts)

    seen = {}

    def fake_impl(*, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                  apply_router_weight_on_input, global_num_experts, expert_map):
        seen.update(
            w1=w1.clone(), w2=w2.clone(), emap=expert_map.clone(),
            g=global_num_experts, act=activation,
            ids=topk_ids.clone(), weights=topk_weights.clone(),
        )
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(fmoe, "fused_experts_impl", fake_impl)

    # Above GEMV_MAX_TOKENS on purpose. At or below it the step is streamed one
    # expert at a time and never reaches the kernel at all, so the test would
    # pass by observing nothing.
    n_tok = GEMV_MAX_TOKENS + 4
    x = torch.zeros(n_tok, cols, dtype=torch.float16)
    topk_ids = torch.tensor([[1, 3, 0], [2, 3, 1]] * (n_tok // 2),
                            dtype=torch.int64)
    topk_weights = torch.rand(n_tok, 3, dtype=torch.float32)
    out = method.apply(
        layer=layer, x=x, topk_weights=topk_weights, topk_ids=topk_ids,
        shared_experts=None, shared_experts_input=None,
    )
    assert out.shape == x.shape

    # Experts 1 and 3 are both routed to; they arrive in ascending local order.
    assert seen["g"] == n_experts
    assert seen["act"] == "silu"
    assert seen["w1"].shape[0] == 2 and seen["w2"].shape[0] == 2
    for slot, g in enumerate(keep):
        want = bank.decode_rows(g * per, (g + 1) * per, torch.float16)
        assert torch.equal(seen["w1"][slot], want), f"slot {slot} is not expert {g}"
        assert torch.equal(seen["w2"][slot], want), f"slot {slot} is not expert {g}"

    got = seen["emap"].tolist()
    assert got == [
        -1 if g not in keep else keep.index(g) for g in range(n_experts)
    ], got
    assert torch.equal(seen["ids"], topk_ids), "the router's ids were rewritten"
    assert torch.equal(seen["weights"], topk_weights)


def test_two_routed_steps_of_different_width_share_one_scratch(monkeypatch):
    """The active set swings; the allocation behind it must not.

    A 2048-token prefill lights up nearly every local expert and a decode step a
    handful, so a scratch sized by the active set is a multi-gigabyte allocation
    that changes size every single step -- against a card whose KV cache was
    sized to the last free byte. The first real boot died exactly there: a 2 MiB
    request failed with 3 GiB sitting in reserved-but-unallocated fragments.
    The view handed to the kernel still tracks the active set; only the buffer
    stops moving.
    """
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe

    keep, n_experts = [1, 3], 4
    method, layer, _bank, _per, cols = _routed_method(keep, n_experts)
    seen = []

    def fake_impl(*, hidden_states, w1, w2, **_kw):
        seen.append(
            (
                w1.untyped_storage().data_ptr(),
                w2.untyped_storage().data_ptr(),
                w1.shape[0],
            )
        )
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(fmoe, "fused_experts_impl", fake_impl)

    def step(ids: torch.Tensor) -> None:
        method.apply(
            layer=layer,
            x=torch.zeros(ids.shape[0], cols, dtype=torch.float16),
            topk_weights=torch.rand(ids.shape[0], ids.shape[1], dtype=torch.float32),
            topk_ids=ids,
            shared_experts=None,
            shared_experts_input=None,
        )

    # Both steps above GEMV_MAX_TOKENS: at or below it the step streams one
    # expert at a time and there is no scratch to reuse, which is a different
    # (and separately tested) property.
    step(torch.tensor([[1, 3]] * (GEMV_MAX_TOKENS + 4), dtype=torch.int64))
    step(torch.tensor([[1]] * (GEMV_MAX_TOKENS + 1), dtype=torch.int64))

    assert seen[0][2] == 2 and seen[1][2] == 1, "the view stopped tracking the routing"
    assert seen[0][:2] == seen[1][:2], (
        "a narrower step reallocated the expert scratch; it must reuse the "
        "process-wide buffer"
    )


# ---------------------------------------------------------------------------
# The streamed decode step: experts applied straight from the packed codes
# ---------------------------------------------------------------------------


class _FakeExpert:
    """A resident-shaped stand-in that resolves to one known dense matrix.

    The routed-expert path asks a resident for exactly two things, ``gemv(act)``
    and ``decode(dtype)``, and whether the codes decode correctly is settled by
    the codec tests above. Substituting a dense matrix is what lets a test use a
    real ``[2I, K]`` / ``[K, I]`` pair at all: the shipped fixture is two rank-2
    tensors of width 2560 and cannot express one, which is why every batched
    test above monkeypatches the kernel rather than multiplying anything.

    ``gemv`` returns None by default because the GEMV is CUDA-only, which is also
    the honest answer on CPU and sends ``_expert_mm`` down its fallback. Pass
    ``gemv_ok`` to have it answer instead -- the branch where the packed kernel
    serves the projection is the one the whole path exists for, and it needs a
    test of its own. It then answers from ``gemv_w``, a *different* matrix, so
    that which of the two was used is visible in the numbers: if both resolved
    to the same weight, discarding the kernel's answer and decoding anyway would
    be indistinguishable from using it, which is the failure worth catching.
    """

    def __init__(self, w: torch.Tensor, gemv_ok: bool = False) -> None:
        self.w = w
        self.gemv_ok = gemv_ok
        self.codes = torch.empty(0)
        self.widths: list[int] = []
        g = torch.Generator()
        g.manual_seed(abs(int(float(w[0, 0]) * 1e6)) % (2 ** 31) + 0x5EED)
        self.gemv_w = torch.randn(w.shape, generator=g) * 0.25

    def gemv(self, act: torch.Tensor) -> torch.Tensor | None:
        self.widths.append(int(act.shape[0]))
        if not self.gemv_ok:
            return None
        # fp16 out, because that is what the real kernel returns; answering in
        # float64 would quietly change the dtype the rest of the step runs in.
        return (act.double() @ self.gemv_w.double().t()).to(torch.float16)

    def decode(self, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return self.w.to(out_dtype)


def _streamed_setup(keep: list[int], n_experts: int, k: int = 16, i: int = 8,
                    seed: int = 0, gemv_ok: bool = False):
    """A cut expert set with a geometry the matmul chain actually closes on."""
    g = torch.Generator().manual_seed(seed)
    layer = _FakeMoELayer(keep, n_experts)
    method = _moe_method(len(keep))
    method._w13 = [
        _FakeExpert(torch.randn(2 * i, k, generator=g) * 0.25, gemv_ok)
        for _ in keep
    ]
    method._w2 = [
        _FakeExpert(torch.randn(k, i, generator=g) * 0.25, gemv_ok)
        for _ in keep
    ]
    method._shape13, method._shape2 = (2 * i, k), (k, i)
    method._build_expert_maps(layer, len(keep), torch.device("cpu"))
    return method, layer


def _silu_and_mul(activation, output: torch.Tensor, input: torch.Tensor):
    """``apply_moe_activation`` in portable torch, for the tests to stand in.

    SILU in production goes to ``torch.ops._C.silu_and_mul``, which a CUDA build
    registers for CUDA only -- so a CPU test cannot reach the real one. The
    substitution is only meaningful while the code under test still calls this
    name, which the tests below assert by counting the calls.
    """
    half = int(input.shape[1]) // 2
    gate, up = input[:, :half].float(), input[:, half:].float()
    output.copy_((torch.nn.functional.silu(gate) * up).to(output.dtype))
    return output


def _expert_reference(method, keep, x, topk_weights, topk_ids, on_input: bool,
                      w13_up=None, weight: str = "w"):
    """What the routed experts compute, written out in float64.

    Deliberately a transcription of the definition rather than of
    ``_apply_streamed``: gate is the *first* half of w13 and the router weight
    rides on the input side only when the layer says so, and a test that copied
    the implementation would agree with it no matter which was wrong.

    ``weight`` names the attribute to read, which is how the GEMV test asks
    about the kernel's weights rather than the decoded ones.
    """
    silu = torch.nn.functional.silu
    x64 = x.double()
    n, k = x64.shape
    topk = int(topk_ids.shape[1])
    i = int(getattr(method._w2[0], weight).shape[1])
    acc = torch.zeros(n, k, dtype=torch.float64)
    for t in range(n):
        for j in range(topk):
            gexp = int(topk_ids[t, j])
            if gexp not in keep:
                continue  # expert_map says -1; the pair contributes nothing
            e = keep.index(gexp)
            wt = float(topk_weights[t, j])
            rows = x64[t] * wt if on_input else x64[t]
            gate = rows @ getattr(method._w13[e], weight).double().t()
            if w13_up is None:
                pre = gate
            else:
                pre = torch.cat(
                    [gate, rows @ getattr(w13_up[e], weight).double().t()], dim=0
                )
            mid = silu(pre[:i]) * pre[i:]
            y = mid @ getattr(method._w2[e], weight).double().t()
            acc[t] += y if on_input else y * wt
    return acc


def _stream(method, layer, x, topk_weights, topk_ids, monkeypatch, calls):
    import vllm.model_executor.layers.fused_moe.activation as fact

    def counting(activation, output, input):
        calls.append(activation)
        return _silu_and_mul(activation, output, input)

    monkeypatch.setattr(fact, "apply_moe_activation", counting)
    return method.apply(
        layer=layer, x=x, topk_weights=topk_weights, topk_ids=topk_ids,
        shared_experts=None, shared_experts_input=None,
    )


def _assert_close(got: torch.Tensor, want: torch.Tensor, note: str) -> None:
    diff = float((got.double() - want).abs().max())
    scale = float(want.abs().max()) or 1.0
    assert diff <= 2e-2 * scale, (
        f"{note}: max |diff| {diff:.4e} against |ref|max {scale:.4e}"
    )


def test_a_streamed_moe_step_matches_the_dense_expert_math(monkeypatch):
    """The streamed step computes what the experts actually mean.

    Nothing downstream can see a streamed step going wrong. The output is the
    right shape and finite whether the gate landed in the first half or the
    second, whether the router weight was applied once or twice, and whether a
    pair this rank does not own contributed its expert's output or nothing. So
    the check is against the definition, on a routing that includes an expert
    the map sends to -1.
    """
    keep, n_experts = [1, 3], 4
    method, layer = _streamed_setup(keep, n_experts)
    calls: list = []

    x = torch.randn(3, 16, dtype=torch.float16)
    ids = torch.tensor([[1, 0], [3, 1], [0, 3]], dtype=torch.int64)
    weights = torch.rand(3, 2, dtype=torch.float32)

    out = _stream(method, layer, x, weights, ids, monkeypatch, calls)

    assert out.shape == x.shape
    assert calls, "the step never reached apply_moe_activation, so it ran no activation"
    _assert_close(
        out, _expert_reference(method, keep, x, weights, ids, False),
        "streamed step disagrees with the experts",
    )


def test_a_streamed_moe_step_uses_the_packed_gemv_when_the_kernel_answers(
    monkeypatch,
):
    """The branch the whole path exists for, which CPU cannot reach on its own.

    ``_expert_mm`` prefers ``res.gemv(act)`` and only falls back to decoding. On
    a CPU box the GEMV always declines, so every other test here exercises the
    fallback and none of them would notice a ``_expert_mm`` that threw the
    kernel's answer away and decoded anyway -- same result, permanently slower,
    and invisible until someone compared tokens/s against a prediction. So this
    answers the call and requires the step to still be right.
    """
    keep, n_experts = [1, 3], 4
    method, layer = _streamed_setup(keep, n_experts, gemv_ok=True)
    calls: list = []

    x = torch.randn(3, 16, dtype=torch.float16)
    ids = torch.tensor([[1, 0], [3, 1], [0, 3]], dtype=torch.int64)
    weights = torch.rand(3, 2, dtype=torch.float32)

    out = _stream(method, layer, x, weights, ids, monkeypatch, calls)

    asked = [w for e in method._w13 + method._w2 for w in e.widths]
    assert asked, "the streamed step never called gemv at all"
    gemv_ref = _expert_reference(
        method, keep, x, weights, ids, False, weight="gemv_w"
    )
    dense_ref = _expert_reference(method, keep, x, weights, ids, False)
    assert float((gemv_ref - dense_ref).abs().max()) > 1e-3, (
        "the kernel's weights and the decoded ones agree, so this test could "
        "not tell which path produced the output"
    )
    _assert_close(
        out, gemv_ref, "the packed GEMV result was not what the step used"
    )


def test_a_streamed_moe_step_applies_the_router_weight_where_the_kernel_does(
    monkeypatch,
):
    """One side or the other, never both, and never neither.

    ``fused_experts_impl`` passes ``apply_router_weight_on_input`` to the first
    expert kernel and its negation to the second, so the weight is applied
    exactly once either way. Because the activation between them is not linear,
    the two placements are genuinely different numbers -- a step that applied
    the weight on both sides would be off by a factor of the weight per expert,
    and would still look like a plausible output.
    """
    keep, n_experts = [1, 3], 4
    x = torch.randn(3, 16, dtype=torch.float16)
    ids = torch.tensor([[1, 0], [3, 1], [0, 3]], dtype=torch.int64)
    weights = torch.rand(3, 2, dtype=torch.float32)

    got = {}
    for on_input in (False, True):
        method, layer = _streamed_setup(keep, n_experts)
        layer.apply_router_weight_on_input = on_input
        calls: list = []
        got[on_input] = (
            _stream(method, layer, x, weights, ids, monkeypatch, calls),
            _expert_reference(method, keep, x, weights, ids, on_input),
        )

    for on_input, (out, want) in got.items():
        _assert_close(
            out, want,
            f"router weight on input={on_input} disagrees with the experts",
        )
    assert float((got[False][0].double() - got[True][0].double()).abs().max()) > 1e-3, (
        "both placements produced the same output, so the flag is being ignored"
    )


def test_a_precut_streamed_step_still_puts_gate_before_up(monkeypatch):
    """The one error no dimension can reveal.

    A precut checkpoint stores gate and up as separate weights, so the streamed
    path concatenates the two projections itself. Both halves are the same
    width, so swapping them changes no shape anywhere and only the numbers
    notice. The two halves are drawn independently here for exactly that reason.
    """
    keep, n_experts = [1, 3], 4
    method, layer = _streamed_setup(keep, n_experts)
    g = torch.Generator().manual_seed(7)
    i, k = 8, 16
    gate = [_FakeExpert(torch.randn(i, k, generator=g) * 0.25) for _ in keep]
    up = [_FakeExpert(torch.randn(i, k, generator=g) * 0.25) for _ in keep]
    method._w13, method._w13_up = gate, up
    method._shape13 = (2 * i, k)

    x = torch.randn(3, k, dtype=torch.float16)
    ids = torch.tensor([[1, 0], [3, 1], [0, 3]], dtype=torch.int64)
    weights = torch.rand(3, 2, dtype=torch.float32)
    calls: list = []

    out = _stream(method, layer, x, weights, ids, monkeypatch, calls)
    _assert_close(
        out,
        _expert_reference(method, keep, x, weights, ids, False, w13_up=up),
        "precut gate/up disagrees with gate-then-up",
    )


def test_a_streamed_step_keeps_every_expert_within_the_gemv_widths(monkeypatch):
    """Top-k can pile every pair onto one expert, and the GEMV has a ceiling.

    The gate that chooses this path bounds the *token* count, but a GEMV is
    sized by the rows one expert receives, and eight tokens at top-10 is eighty
    rows on a kernel that implements up to eight. The path therefore chunks an
    expert's rows; this routes every pair to the same expert and requires both
    that no call exceeded the ceiling and that the answer is still right.
    """
    keep, n_experts = [1, 3], 4
    method, layer = _streamed_setup(keep, n_experts)
    n_tok = GEMV_MAX_TOKENS
    x = torch.randn(n_tok, 16, dtype=torch.float16)
    ids = torch.full((n_tok, 2), 1, dtype=torch.int64)  # 2*n_tok rows, one expert
    weights = torch.rand(n_tok, 2, dtype=torch.float32)

    out = _stream(method, layer, x, weights, ids, monkeypatch, [])

    widths = method._w13[0].widths + method._w2[0].widths
    assert widths, "the expert was never asked for a GEMV"
    assert max(widths) <= GEMV_MAX_TOKENS, (
        f"an expert received {max(widths)} rows; the GEMV implements "
        f"{GEMV_MAX_TOKENS} at most"
    )
    _assert_close(
        out, _expert_reference(method, keep, x, weights, ids, False),
        "chunking an expert's rows changed the answer",
    )


def test_a_decode_sized_step_streams_and_a_prefill_sized_step_does_not(
    monkeypatch,
):
    """Where the two paths hand over, which is a decision, not an accident.

    Streaming one expert at a time is the right shape when a handful of tokens
    each visit ten experts, and the wrong one at prefill widths, where a decoded
    weight would serve thousands of tokens. The boundary is the widest GEMV, so
    a step at it must never reach the kernel and a step just past it must.
    """
    import vllm.model_executor.layers.fused_moe.activation as fact
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe

    keep, n_experts = [1, 3], 4
    reached: list[int] = []

    def fake_impl(*, hidden_states, **_kw):
        reached.append(int(hidden_states.shape[0]))
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(fmoe, "fused_experts_impl", fake_impl)
    monkeypatch.setattr(fact, "apply_moe_activation", _silu_and_mul)

    for n_tok, expect_kernel in (
        (GEMV_MAX_TOKENS, False),
        (GEMV_MAX_TOKENS + 1, True),
    ):
        method, layer = _streamed_setup(keep, n_experts)
        method.apply(
            layer=layer,
            x=torch.randn(n_tok, 16, dtype=torch.float16),
            topk_weights=torch.rand(n_tok, 2, dtype=torch.float32),
            topk_ids=torch.tensor([[1, 3]] * n_tok, dtype=torch.int64),
            shared_experts=None,
            shared_experts_input=None,
        )
        assert bool(reached) == expect_kernel, (
            f"a {n_tok}-token step {'skipped' if not expect_kernel else 'reached'} "
            f"the fused kernel"
        )
        reached.clear()


def test_the_streaming_ceiling_can_be_moved_from_the_environment(monkeypatch):
    """Both routed paths are defensible; only the card knows which wins.

    The switch exists so one serve window can measure them against each other
    without a rebuild, which makes it load-bearing: a typo in it has to fall
    back to the default rather than silently disable the feature or raise
    inside the first forward, four minutes into the only window of the day.
    """
    import vllm.model_executor.layers.fused_moe.activation as fact
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe
    from vllm.model_executor.layers.quantization import vaq_moe

    monkeypatch.setattr(fmoe, "fused_experts_impl", lambda **_kw: None)
    monkeypatch.setattr(fact, "apply_moe_activation", _silu_and_mul)

    def reaches_kernel(n_tok: int) -> bool:
        reached: list[int] = []

        def fake_impl(*, hidden_states, **_kw):
            reached.append(int(hidden_states.shape[0]))
            return torch.zeros_like(hidden_states)

        monkeypatch.setattr(fmoe, "fused_experts_impl", fake_impl)
        method, layer = _streamed_setup([1, 3], 4)
        method.apply(
            layer=layer,
            x=torch.randn(n_tok, 16, dtype=torch.float16),
            topk_weights=torch.rand(n_tok, 2, dtype=torch.float32),
            topk_ids=torch.tensor([[1, 3]] * n_tok, dtype=torch.int64),
            shared_experts=None,
            shared_experts_input=None,
        )
        return bool(reached)

    monkeypatch.delenv("VAQ_MOE_MAX_STREAM_TOKENS", raising=False)
    assert not reaches_kernel(1), "the default stopped streaming a decode step"

    monkeypatch.setenv("VAQ_MOE_MAX_STREAM_TOKENS", "0")
    assert reaches_kernel(1), "VAQ_MOE_MAX_STREAM_TOKENS=0 did not disable streaming"

    monkeypatch.setenv("VAQ_MOE_MAX_STREAM_TOKENS", "not-a-number")
    assert not reaches_kernel(1), "a malformed value did not fall back to the default"
    assert vaq_moe._stream_ceiling() == GEMV_MAX_TOKENS



def test_the_routed_expert_path_refuses_weights_on_the_wrong_device():
    """A resident left on the wrong device does not crash -- it just crawls.

    The experts are cut onto whatever device the placeholder parameter happened
    to have after the loader moved it, which is the compute device only because
    the loader moved it. If that ever stops holding, every expert decodes
    somewhere else at roughly a hundredth of the speed of computing at all, and
    the model is merely unusable rather than wrong. That is worth refusing over
    running, and the meta device stands in for a second card here.
    """
    method, layer, _bank, _per, cols = _routed_method([1, 3], 4)
    for res in method._w13 + method._w2:
        res.codes = res.codes.to("meta")

    with pytest.raises(VaqError, match="live on"):
        method.apply(
            layer=layer,
            x=torch.zeros(2, cols, dtype=torch.float16),
            topk_weights=torch.rand(2, 3, dtype=torch.float32),
            topk_ids=torch.tensor([[1, 3, 0], [2, 3, 1]], dtype=torch.int64),
            shared_experts=None,
            shared_experts_input=None,
        )


def test_the_routed_expert_path_refuses_to_run_inside_a_cuda_graph(monkeypatch):
    """Which experts to decode depends on this step's tokens, so the count is
    read back to the host and the scratch is sized by it. A capture cannot
    survive either, and what torch reports instead is a corrupt graph or a wrong
    answer -- not anything pointing here. The refusal has to be the loud one.
    """
    method, layer, _bank, _per, cols = _routed_method([1, 3], 4)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.vaq_moe._stream_is_capturing",
        lambda _x: True,
    )
    with pytest.raises(VaqError, match="CUDA graph"):
        method.apply(
            layer=layer,
            x=torch.zeros(2, cols, dtype=torch.float16),
            topk_weights=torch.rand(2, 3, dtype=torch.float32),
            topk_ids=torch.tensor([[1, 3, 0], [2, 3, 1]], dtype=torch.int64),
            shared_experts=None,
            shared_experts_input=None,
        )


def test_a_fused_moe_step_that_routes_here_nowhere_computes_nothing(monkeypatch):
    """A step whose experts are all on another rank must not decode at all.

    Under expert parallelism this is the common case for a small batch, and the
    alternative -- an empty scratch buffer reaching the kernel -- is a crash or a
    silent zero depending on the backend.
    """
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe

    method, layer, _bank, _per, cols = _routed_method([1, 3], 4)

    def boom(**kwargs):
        raise AssertionError("the kernel ran for a step with no local experts")

    monkeypatch.setattr(fmoe, "fused_experts_impl", boom)
    x = torch.ones(2, cols, dtype=torch.float16)
    out = method.apply(
        layer=layer,
        x=x,
        topk_weights=torch.rand(2, 2, dtype=torch.float32),
        topk_ids=torch.tensor([[0, 2], [2, 0]], dtype=torch.int64),
        shared_experts=None,
        shared_experts_input=None,
    )
    assert torch.equal(out, torch.zeros_like(x))


# ---------------------------------------------------------------------------
# VaqLinearMethod: a layer that computes from the codes
# ---------------------------------------------------------------------------


class _FakeLinear(ColumnParallelLinear):
    """Enough of a ColumnParallelLinear for the method to talk to.

    A real one needs a process group. The method only reads ``tp_size`` and
    ``tp_rank`` off the layer and asks which of the parallel classes it is, so a
    subclass that skips ``__init__`` exercises the same code. It has to subclass
    the real thing: ``_row_shard`` decides by class, because ``tp_size`` is set on
    every linear and a plain module carrying one says nothing about how it
    partitions.
    """

    def __init__(self, tp_size: int = 1, tp_rank: int = 0) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.tp_rank = tp_rank


class _FakeRowLinear(RowParallelLinear):
    """The same, but the method must now treat it as row-parallel.

    Subclassing ``RowParallelLinear`` without constructing one keeps the
    ``isinstance`` answer true while skipping the process group a real one
    insists on.
    """

    def __init__(self, tp_size: int = 1, tp_rank: int = 0) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.tp_rank = tp_rank


def _fake_qkv(
    tp_size: int,
    tp_rank: int,
    total_num_heads: int,
    total_num_kv_heads: int,
    head_size: int,
) -> QKVParallelLinear:
    """A ``QKVParallelLinear`` with the head geometry ``__init__`` would have set.

    Derives ``num_kv_heads``, ``num_kv_head_replicas`` and
    ``output_partition_sizes`` from the head counts and the world size the way
    the real constructor does, rather than being handed them. It is those
    quantities that decide whether a rank's KV rows are a division or a whole
    replicated head, and a fixture that asserted them by hand would only be
    testing my reading of ``linear.py``.
    """
    layer = object.__new__(QKVParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_size = tp_size
    layer.tp_rank = tp_rank
    layer.head_size = head_size
    layer.v_head_size = head_size
    if tp_size >= total_num_kv_heads:
        layer.num_kv_heads = 1
        layer.num_kv_head_replicas = tp_size // total_num_kv_heads
    else:
        layer.num_kv_heads = total_num_kv_heads // tp_size
        layer.num_kv_head_replicas = 1
    num_heads = total_num_heads // tp_size
    layer.output_partition_sizes = [
        num_heads * head_size,
        layer.num_kv_heads * head_size,
        layer.num_kv_heads * layer.v_head_size,
    ]
    return layer


def _fake_replicated(tp_size: int, tp_rank: int) -> ReplicatedLinear:
    layer = object.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_size = tp_size
    layer.tp_rank = tp_rank
    return layer


def _load_packed(
    names: list[str],
    shard_ids: list,
    layer: torch.nn.Module | None = None,
) -> tuple[VaqLinearMethod, torch.nn.Module]:
    config = _claiming_config()
    method = VaqLinearMethod(config, ATTN_LAYER)
    layer = layer if layer is not None else _FakeLinear()
    method.create_weights(
        layer,
        input_size_per_partition=2560,
        output_partition_sizes=[sum(MANIFEST["tensors"][n]["shape"][0] for n in names)],
        input_size=2560,
        output_size=0,
        params_dtype=torch.float16,
        weight_loader=lambda *a, **kw: pytest.fail("the VAQ loader should run"),
    )
    for name, shard_id in zip(names, shard_ids):
        rec = MANIFEST["tensors"][name]
        blob = pack_blob(name, rec["container"], tuple(rec["shape"]), _payload(name))
        layer.weight.weight_loader(layer.weight, blob, shard_id)
    method.process_weights_after_loading(layer)
    return method, layer


def _dense_weight(name: str) -> torch.Tensor:
    rec = MANIFEST["tensors"][name]
    return dequant(_payload(name), CONTAINERS[rec["container"]], tuple(rec["shape"]))


@pytest.mark.parametrize("tokens", [1, 3, 8, 33])
def test_packed_layer_computes_what_the_dense_weight_would(tokens):
    method, layer = _load_packed([ATTN], [None])
    x = torch.randn(tokens, 2560, dtype=torch.float16)
    got = method.apply(layer, x)
    assert got.shape == (tokens, 48)
    assert got.dtype is torch.float16
    assert torch.equal(got, x @ _dense_weight(ATTN).t())


def test_packed_layer_concatenates_merged_shards_in_order():
    """Shard ids arrive out of order; the output must not follow that order.

    The two blobs are handed over as shard 1 then shard 0, so a loader that
    simply kept insertion order would swap the two halves of the output -- and
    every test that checks a single shard would still pass.

    Compared with a tolerance rather than bit-for-bit, unlike the single-shard
    tests. ``apply`` multiplies each shard on its own; the reference multiplies
    once against the concatenated weight. Same arithmetic per column, but a
    different N, and an fp16 GEMM picks its blocking from N -- so the last bit
    is not stable. Measured on this torch: 10 of 40 seeds disagree, worst by
    2.4e-04. A swapped shard is off by 3.37, so this still cannot miss the bug
    it is here for.
    """
    method, layer = _load_packed([ATTN, EXPERT], [1, 0])
    x = torch.randn(2, 2560, dtype=torch.float16)
    got = method.apply(layer, x)
    want = x @ torch.cat(
        [_dense_weight(EXPERT).t(), _dense_weight(ATTN).t()], dim=1
    )
    assert got.shape == (2, 48 + 64)
    assert torch.allclose(got, want, rtol=1e-3, atol=1e-4)


def test_packed_layer_is_contiguous_across_ranks():
    """Sharding the packed weight must equal sharding the dense one.

    This is the whole reason tensor parallelism is worth doing: if the ranks'
    outputs did not tile the unsharded output, the all-reduce would be summing
    four copies of the same rows.
    """
    x = torch.randn(2, 2560, dtype=torch.float16)
    halves = []
    for rank in (0, 1):
        method, layer = _load_packed(
            [EXPERT], [None], _FakeLinear(tp_size=2, tp_rank=rank)
        )
        halves.append(method.apply(layer, x))
    got = torch.cat(halves, dim=-1)
    want = x @ _dense_weight(EXPERT).t()
    assert got.shape == want.shape
    assert torch.equal(got, want)


def test_row_parallel_layer_holds_only_its_own_column_slice():
    """A row-parallel weight cannot be sliced packed, so check the dense cut.

    The method decodes and narrows here, which is the one place it deliberately
    gives up packing. Giving it up is fine; giving it up in the wrong place is
    not, and nothing else would notice.
    """
    w = _dense_weight(EXPERT)
    x = torch.randn(2, 2560, dtype=torch.float16)
    for rank in (0, 1):
        method, layer = _load_packed(
            [EXPERT], [None], _FakeRowLinear(tp_size=2, tp_rank=rank)
        )
        (weight,) = layer._vaq_weights
        assert weight.resident is None, "a column slice has to be dense"
        cols = w[:, rank * 1280 : (rank + 1) * 1280]
        assert torch.equal(weight.dense, cols)
        act = x[:, rank * 1280 : (rank + 1) * 1280]
        assert torch.equal(method.apply(layer, act), act @ cols.t())


def test_packed_layer_refuses_a_dense_weight():
    """A claim that went wrong has to say so, not quietly load nothing."""
    config = _claiming_config()
    method = VaqLinearMethod(config, "fixture.attn.in_proj_a")
    layer = _FakeLinear()
    method.create_weights(
        layer,
        input_size_per_partition=2560,
        output_partition_sizes=[48],
        input_size=2560,
        output_size=48,
        params_dtype=torch.float16,
    )
    with pytest.raises(VaqError, match="dense"):
        layer.weight.weight_loader(layer.weight, torch.zeros(48, 2560), None)


def test_packed_layer_refuses_to_run_unloaded():
    config = _claiming_config()
    method = VaqLinearMethod(config, "fixture.attn.in_proj_a")
    layer = _FakeLinear()
    method.create_weights(
        layer,
        input_size_per_partition=2560,
        output_partition_sizes=[48],
        input_size=2560,
        output_size=48,
        params_dtype=torch.float16,
    )
    with pytest.raises(VaqError, match="no packed weight"):
        method.process_weights_after_loading(layer)


def test_packing_keeps_the_weight_smaller_than_the_weight():
    """Not vacuous: if the resident were secretly dense, apply() would still
    pass every test above and the format would be saving nothing."""
    method, layer = _load_packed([EXPERT], [None])
    (weight,) = layer._vaq_weights
    assert weight.resident is not None and weight.dense is None
    assert weight.resident.resident_bytes() < weight.resident.dense_bytes()
    assert layer.weight.numel() == 0


# ---------------------------------------------------------------------------
# precut checkpoints: each expert stored as its own weight, not in a fused bank
# ---------------------------------------------------------------------------

from vllm.model_executor.model_loader.ep_weight_filter import (  # noqa: E402
    should_skip_weight,
)

PRECUT_BANKS = ("gate_proj", "up_proj", "down_proj")


def _precut_config() -> VaqConfig:
    """The fixture sidecar written the way a precut checkpoint looks.

    Three per-expert rank-2 entries per expert under ``fixture.mlp.experts``,
    which is the naming ``FusedMoE.make_expert_params_mapping`` matches. The seal
    is recomputed because ``from_config`` verifies it -- a config built from a
    manifest with a stale seal would test the seal, not the claiming rule.
    """
    doc = _read_json(SIDECAR)
    rec = doc["tensors"][EXPERT]
    for g in range(2):
        for bank in PRECUT_BANKS:
            doc["tensors"][f"fixture.mlp.experts.{g}.{bank}.weight"] = dict(rec)
    doc.pop("sha256", None)
    doc["sha256"] = json_sha(doc)
    config = VaqConfig.from_config(doc)
    config.packed = True
    return config


def test_a_precut_manifest_claims_the_expert_block_not_its_experts():
    """Per-expert names belong to the ``FusedMoE``, and to no linear.

    Their owner is ``fixture.mlp.experts.0``, which is not a module that ever
    gets constructed, so matching them the way rank-2 names are normally matched
    claims nothing while leaving the block at ``fixture.mlp.experts`` unclaimed.
    The result is not an error -- it is a model whose experts kept their
    initial weights, which still produces fluent text.
    """
    config = _precut_config()
    assert "fixture.mlp.experts" in config._moe_owners
    # They must leave the linear claim set entirely, or a merged linear under
    # `mlp` could be claimed by an expert's weight name.
    assert not [n for n in config._packed_names if ".experts." in n]
    assert "fixture.mlp.experts.0" not in config._packed_owners

    got = config.get_quant_method(
        _fake_moe(), "model.language_model.layers.7.fixture.mlp.experts"
    )
    assert isinstance(got, VaqFusedMoEMethod)
    merged = object.__new__(MergedColumnParallelLinear)
    assert isinstance(
        config.get_quant_method(merged, "layers.7.fixture.mlp.experts.0"),
        UnquantizedLinearMethod,
    )
    # The fused layout still claims from the same build, so an unconverted
    # checkpoint keeps loading.
    assert "fixture.expert" in config._packed_owners


@pytest.mark.parametrize(
    "name, skip",
    [
        # A non-local expert's weight, and each of its four streams.
        ("mlp.experts.1.gate_proj.weight", True),
        ("mlp.experts.1.gate_proj.vaq_codes", True),
        ("mlp.experts.1.gate_proj.vaq_index", True),
        ("mlp.experts.1.down_proj.vaq_scale", True),
        ("mlp.experts.1.down_proj.vaq_meta", True),
        # Local, so kept.
        ("mlp.experts.0.gate_proj.vaq_codes", False),
        ("mlp.experts.2.down_proj.vaq_scale", False),
        # Not an expert weight at all.
        ("mlp.gate.vaq_codes", False),
        ("shared_expert.gate_proj.vaq_codes", False),
        # The rule the streams are an exception to, still intact: a non-weight
        # tensor of a non-local expert is not skipped, because some backends
        # read activation scales from every expert.
        ("mlp.experts.1.gate_proj.weight_scale", False),
    ],
)
def test_the_ep_weight_filter_skips_a_non_local_experts_vaq_streams(name, skip):
    """Without this, a precut checkpoint buys nothing.

    The filter is what stops a rank reading all 512 experts' bytes off disk to
    keep a quarter of them, and it refuses to skip anything not named
    ``.weight``. VAQ's weight bytes are four streams that are not named
    ``.weight``, so the filter passed over every one of them.
    """
    assert should_skip_weight(name, {0, 2}) is skip


def _precut_layer(keep: list[int], n_total: int, n_local: int, half: int):
    layer = _FakeMoELayer(keep, n_total)
    method = _moe_method(n_local)
    method.create_weights(
        layer,
        num_experts=n_local,
        hidden_size=2560,
        intermediate_size_per_partition=half,
        params_dtype=torch.float16,
        weight_loader=lambda *a, **k: pytest.fail("the default loader ran"),
    )
    return method, layer


def _half_blobs(rec, n_experts, per, half, cols):
    """Every expert's gate and up half, as blobs, plus the uncut bank."""
    cont = CONTAINERS[rec["container"]]
    whole = VaqResident(EXPERT, _payload(EXPERT), cont, (n_experts, per, cols))
    blobs = {}
    for g in range(n_experts):
        for shard, part in (("w1", 0), ("w3", 1)):
            r0 = g * per + part * half
            sub = whole.slice(r0, r0 + half)
            blobs[(g, shard)] = pack_blob(
                f"fixture.mlp.experts.{g}.gate_proj.weight",
                rec["container"],
                (half, cols),
                sub.payload,
            )
    return whole, blobs


def test_per_expert_weights_reach_the_same_residents_a_fused_bank_would():
    """The precut load, checked against the fused load it replaces.

    Two mistakes here are invisible to any shape check. ``expert_id`` on a
    per-expert arrival is the *global* id, so a loader that forgot to translate
    it would file expert 5's weights in local slot 5. And gate and up arrive as
    ``w1`` and ``w3`` carrying *different* bytes, where a fused bank arrives as
    ``w1`` and ``w3`` carrying the same bytes -- so the duplicate guard that
    makes the fused case work drops every ``up_proj`` in the model unless it is
    keyed per expert. The expert map deliberately has holes, because that is what
    an EP rank's map looks like.
    """
    rec = MANIFEST["tensors"][EXPERT]
    rows, cols = rec["shape"]
    n_experts, per, half = 4, rows // 4, rows // 8
    keep = [0, 2]
    _method, layer = _precut_layer(keep, n_experts, len(keep), half)
    whole, blobs = _half_blobs(rec, n_experts, per, half, cols)

    for g in range(n_experts):
        for shard in ("w1", "w3"):
            assert layer.w13_weight.weight_loader(
                param=layer.w13_weight,
                loaded_weight=blobs[(g, shard)].unsqueeze(0).unbind()[0],
                weight_name="mlp.experts.w13_weight",
                shard_id=shard,
                expert_id=g,
                return_success=True,
            )

    # Expert 1 is not this rank's, so it is absent; the other three are here,
    # both halves each, filed by *local* id.
    assert set(layer._vaq_experts) == {
        ("gate", 0), ("up", 0), ("gate", 1), ("up", 1)
    }
    for slot, g in enumerate(keep):
        assert torch.equal(
            layer._vaq_experts[("gate", slot)].decode(torch.float16),
            whole.decode_rows(g * per, g * per + half),
        ), f"expert {g}'s gate half landed in slot {slot} wrongly"
        assert torch.equal(
            layer._vaq_experts[("up", slot)].decode(torch.float16),
            whole.decode_rows(g * per + half, (g + 1) * per),
        ), f"expert {g}'s up half landed in slot {slot} wrongly"

    # The same blob arriving again is the loader's unbind handing over the same
    # bytes, and changes nothing.
    assert layer.w13_weight.weight_loader(
        param=layer.w13_weight,
        loaded_weight=blobs[(0, "w3")].unsqueeze(0).unbind()[0],
        weight_name="mlp.experts.w13_weight",
        shard_id="w3",
        expert_id=0,
        return_success=True,
    )
    assert len(layer._vaq_experts) == 4
    # Different bytes for one expert id means the mapping and the checkpoint
    # disagree about who owns what, which is not something to load through.
    with pytest.raises(VaqError, match="two different packed weights"):
        layer.w13_weight.weight_loader(
            param=layer.w13_weight,
            loaded_weight=blobs[(2, "w1")].unsqueeze(0).unbind()[0],
            weight_name="mlp.experts.w13_weight",
            shard_id="w1",
            expert_id=0,
            return_success=True,
        )


def test_a_precut_step_reassembles_gate_and_up_into_one_w1(monkeypatch):
    """``apply`` puts the two halves back where the kernel reads them.

    The checkpoint splits gate from up because that is what the expert mapping
    can name and what the EP filter can skip; ``fused_experts_impl`` wants one
    ``[2I, K]`` w1 per expert. The join is the new code, and putting the halves
    the wrong way round is a SwiGLU applied to the wrong half of the expert --
    which changes every number without changing any shape.
    """
    from vllm.model_executor.layers.fused_moe import fused_moe as fmoe

    rec = MANIFEST["tensors"][EXPERT]
    rows, cols = rec["shape"]
    n_experts, per, half = 4, rows // 4, rows // 8
    keep = [1, 3]
    method, layer = _precut_layer(keep, n_experts, len(keep), half)
    whole, blobs = _half_blobs(rec, n_experts, per, half, cols)
    for g in range(n_experts):
        for shard in ("w1", "w3"):
            layer.w13_weight.weight_loader(
                param=layer.w13_weight,
                loaded_weight=blobs[(g, shard)].unsqueeze(0).unbind()[0],
                weight_name="mlp.experts.w13_weight",
                shard_id=shard,
                expert_id=g,
                return_success=True,
            )

    method._w13 = [layer._vaq_experts[("gate", i)] for i in range(len(keep))]
    method._w13_up = [layer._vaq_experts[("up", i)] for i in range(len(keep))]
    # w2 is not what this test is about; the gate residents stand in for it so
    # the scratch it fills is the size the decode actually produces.
    method._w2 = method._w13
    method._shape13, method._shape2 = (per, cols), (half, cols)
    method._build_expert_maps(layer, len(keep), torch.device("cpu"))

    seen = {}

    def fake_impl(*, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                  apply_router_weight_on_input, global_num_experts, expert_map):
        seen["w1"] = w1.clone()
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(fmoe, "fused_experts_impl", fake_impl)
    # Above GEMV_MAX_TOKENS: a smaller step is streamed one expert at a time and
    # never assembles the [gate; up] slab this test is about.
    n_tok = GEMV_MAX_TOKENS + 4
    x = torch.zeros(n_tok, cols, dtype=torch.float16)
    method.apply(
        layer,
        x,
        topk_weights=torch.ones(n_tok, 1, dtype=torch.float32),
        topk_ids=torch.tensor([[1], [3]] * (n_tok // 2), dtype=torch.int64),
        shared_experts=None,
        shared_experts_input=None,
    )

    w1 = seen["w1"]
    assert w1.shape == (len(keep), per, cols)
    for slot, g in enumerate(keep):
        assert torch.equal(
            w1[slot], whole.decode_rows(g * per, (g + 1) * per, torch.float16)
        ), f"slot {slot} is not expert {g}'s [gate; up]"



# --------------------------------------------------------------------------------------
# Device footprint reported to layers built before the weights load
# --------------------------------------------------------------------------------------


def _parallel_config(tp: int, expert_parallel: bool = True) -> VllmConfig:
    """A config claiming ``tp`` ranks, on a machine that has none.

    ``ParallelConfig`` refuses a world size larger than the visible GPU count, so
    the ranks are set after construction -- which is also how the number reaches
    a worker, where the check has already run against that worker's own card.
    """
    cfg = VllmConfig()
    par = cfg.parallel_config
    par.tensor_parallel_size = tp
    par.enable_expert_parallel = expert_parallel
    return cfg


#: The sidecar's records as written. ``MANIFEST`` is the same tensors under the
#: layer-relative names a quant config is asked about, and these tests follow
#: the bytes, not the naming.
RECORDS = _read_json(SIDECAR)["tensors"]


class _SilentConfig(QuantizationConfig):
    """A format that leaves the card's own measurement alone."""

    @classmethod
    def get_name(cls):
        return "silent"

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.float16]

    @classmethod
    def get_min_capability(cls):
        return 70

    @classmethod
    def get_config_filenames(cls):
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        return None


def test_a_format_with_nothing_to_report_reports_zero():
    """The hook is opt-in, and the default must be inert.

    Every format but VAQ loads a resident the size of its checkpoint, so the
    layer that measures the card is not being lied to and must see exactly what
    it saw before the hook existed.
    """
    assert _SilentConfig().pending_device_weight_bytes() == 0


def test_the_reported_footprint_is_the_size_a_real_resident_actually_has():
    """The manifest record has to predict the device bytes, not approximate them.

    The estimate is a floor under another allocation, so it is checked against
    the thing itself: a resident built from the fixture's real streams, at its
    own ``resident_bytes()``. If ``bits`` ever stops covering the index and
    scale streams, or the row-offset table changes width, this is where it
    shows -- not in a boot that dies forty minutes in.
    """
    config = _claiming_config()
    for name in (ATTN, EXPERT):
        rec = RECORDS[name]
        got = config._resident_bytes_from_record(rec, list(rec["shape"]))
        assert got == _resident(name).resident_bytes(), name


@pytest.mark.parametrize("tp", [1, 4])
def test_the_footprint_is_the_sum_of_the_residents_a_rank_will_hold(tp):
    """Experts divide by the expert-parallel size; nothing else does.

    A rank holds a subset of the experts in full, which is the one division the
    manifest supports. Linear weights are charged whole even though tensor
    parallelism will shrink most of them, because whether a given weight
    shrinks is a property of the module that receives it and no layer exists
    yet to ask.
    """
    config = _precut_config()
    with set_current_vllm_config(_parallel_config(tp)):
        total = config.pending_device_weight_bytes()

    rec = RECORDS[EXPERT]
    per_expert = config._resident_bytes_from_record(rec, list(rec["shape"]))
    attn = RECORDS[ATTN]
    expected = config._resident_bytes_from_record(attn, list(attn["shape"]))
    # The fixture's own expert entry is named ``fixture.expert.gate_proj``, which
    # is not an expert-block name, so it is charged whole like a linear.
    expected += per_expert
    expected += len(PRECUT_BANKS) * 2 * (per_expert // tp)
    assert total == expected


def test_the_footprint_charges_a_decoded_tensor_what_it_becomes():
    """A weight whose layer declines it is fp16 on the card, streams or no streams.

    The hyper-connection weights of a real checkpoint are exactly this case:
    listed in the manifest, packed by nobody, and 2.2x the size of their own
    streams once they are decoded.
    """
    config = _precut_config()
    config.packed = False
    with set_current_vllm_config(_parallel_config(1)):
        total = config.pending_device_weight_bytes()

    def dense(name):
        return math.prod([int(d) for d in RECORDS[name]["shape"]]) * 2

    # The six injected per-expert copies are the expert record again.
    assert total == dense(ATTN) + 7 * dense(EXPERT)


def test_the_footprint_is_cached_and_survives_a_worker_round_trip():
    """A TP worker gets the config by unpickling, which skips ``__init__``.

    The cached number rides in ``__dict__`` like ``packed`` does, so a worker
    does not re-read 76k manifest records per layer that asks.
    """
    config = _precut_config()
    with set_current_vllm_config(_parallel_config(4)):
        first = config.pending_device_weight_bytes()
        assert config.pending_device_weight_bytes() == first

    revived = pickle.loads(pickle.dumps(config))
    revived.packed = True
    with set_current_vllm_config(_parallel_config(4)):
        assert revived.pending_device_weight_bytes() == first


# --------------------------------------------------------------------------------------
# Which rows of a checkpoint tensor a rank owns
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rank, kv_band",
    [
        (0, (0, 256)),
        (1, (0, 256)),
        (2, (256, 512)),
        (3, (256, 512)),
    ],
)
def test_a_replicated_kv_head_is_taken_whole(rank, kv_band):
    """Four ranks, two KV heads: a rank owns one whole head, not a quarter of one.

    This is the geometry of Qwen3.8-Flash-Next at tp=4 -- 24 query heads, 2 KV
    heads of 256 -- and getting it wrong is not a size error the loader notices.
    ``QKVParallelLinear`` allocates ``num_kv_heads * head_size`` per rank and
    narrows the checkpoint by ``tp_rank // num_kv_head_replicas``, so dividing the
    rows by ``tp`` instead hands the attention a 128-row fragment of a head, and
    the first forward dies in ``qkv.split`` with 3328 columns where it wanted
    3584.
    """
    layer = _fake_qkv(
        tp_size=4, tp_rank=rank, total_num_heads=48, total_num_kv_heads=2, head_size=256
    )
    assert _row_shard(layer, 512, "k") == kv_band
    assert _row_shard(layer, 512, "v") == kv_band
    # The query shard has enough heads to divide, and the gate doubles it.
    assert _row_shard(layer, 12288, "q") == (rank * 3072, (rank + 1) * 3072)


def test_kv_rows_divide_normally_once_heads_are_not_the_bottleneck():
    """The replicated branch is the exception, not the new rule."""
    layer = _fake_qkv(
        tp_size=2, tp_rank=1, total_num_heads=48, total_num_kv_heads=2, head_size=256
    )
    assert layer.num_kv_head_replicas == 1
    assert _row_shard(layer, 512, "k") == (256, 512)
    assert _row_shard(layer, 12288, "q") == (6144, 12288)


def test_a_replicated_linear_keeps_every_row():
    """``tp_size`` is set on every linear, so it cannot decide who splits.

    ``LinearBase`` gives ``ReplicatedLinear`` a ``tp_size`` of the world size
    while the layer holds the whole weight, so a rule of "column-parallel unless
    row-parallel" cuts a replicated weight to a fraction of its rows and the
    layer silently multiplies a partial matrix.
    """
    assert _row_shard(_fake_replicated(4, 2), 640) == (0, 640)
    assert _row_shard(_FakeRowLinear(4, 2), 640) == (0, 640)
    assert _row_shard(_FakeLinear(4, 2), 640) == (320, 480)


def test_a_merged_qkv_concatenates_to_the_width_the_attention_expects():
    """The end of the chain: three shards, one output, and the width is the sum.

    ``VaqLinearMethod`` keeps merged shards apart and concatenates their outputs,
    so a shard narrowed to the wrong row count shows up as a short tensor at the
    first ``split`` rather than as an error anywhere near the cause. The fixture
    is the real relationship in miniature: 12 query heads over 4 ranks, 2 KV
    heads of 4 rows, so rank 2 shares KV head 1 with rank 3.
    """
    method, layer = _load_packed(
        [ATTN, ATTN, ATTN],
        ["q", "k", "v"],
        _fake_qkv(
            tp_size=4, tp_rank=2, total_num_heads=12, total_num_kv_heads=2, head_size=4
        ),
    )
    assert layer.output_partition_sizes == [12, 4, 4]
    assert [w.n for w in layer._vaq_weights] == [12, 4, 4]
    out = method.apply(layer, torch.zeros(3, 2560, dtype=torch.float16))
    assert out.shape == (3, 20)


def _stunted_qkv() -> QKVParallelLinear:
    """A QKV layer that asks for a whole KV head while VAQ divides it anyway."""
    layer = _fake_qkv(
        tp_size=4, tp_rank=2, total_num_heads=12, total_num_kv_heads=2, head_size=4
    )
    layer.output_partition_sizes = [12, 12, 12]
    return layer


def test_a_layer_that_wanted_more_rows_than_vaq_loaded_says_so():
    """The mismatch is fatal, so it should name itself at load, not at forward.

    This is the guard that would have caught the bug above: the layer publishes
    the rows it allocated, and handing it a quarter of a replicated KV head
    against that is caught here instead of 48 layers deep in a first forward.
    """
    with pytest.raises(VaqError, match="a shard holds 4 output rows but the layer holds 12"):
        _load_packed([ATTN, ATTN, ATTN], ["q", "k", "v"], _stunted_qkv())


def test_a_wrong_partition_whose_totals_agree_still_fails():
    """Comparing per shard is the whole point; comparing totals saw nothing.

    The fault this replaces checked ``sum(weights) == sum(declared)``, and a rank
    handed the wrong *rows* of a merged tensor holds the right *number* of them.
    Here two shards of 12 and 8 rows against a layer holding 8 and 12 agree
    exactly in total and disagree exactly per shard -- the shape of the
    ``in_proj_qkv`` fault, with the numbers made small.
    """
    layer = _FakeLinear(1, 0)
    layer.output_partition_sizes = [8, 12]
    weights = [
        VaqWeight("a", None, torch.zeros(12, 4)),
        VaqWeight("b", None, torch.zeros(8, 4)),
    ]
    assert sum(int(w.n) for w in weights) == sum(layer.output_partition_sizes)
    with pytest.raises(VaqError, match="a shard holds 12 output rows but the layer holds 8"):
        _check_partition_sizes("fixture.attn", layer, weights)

    _check_partition_sizes(
        "fixture.attn",
        layer,
        [
            VaqWeight("a", None, torch.zeros(8, 4)),
            VaqWeight("b", None, torch.zeros(12, 4)),
        ],
    )


def _fake_merged(output_sizes: list[int], tp_size: int, tp_rank: int):
    """A ``MergedColumnParallelLinear`` with the slots ``__init__`` would set."""
    layer = object.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_size = tp_size
    layer.tp_rank = tp_rank
    layer.output_sizes = list(output_sizes)
    return layer


def test_a_tensor_spanning_merged_slots_is_split_at_the_slot_boundaries():
    """One checkpoint tensor, several merged blocks: each block divides alone.

    The real Qwen3.8-Flash-Next geometry, from ``config.json``: ``key_dim`` 2048,
    ``value_dim`` 6144, and ``in_proj_qkv`` covering the first three slots with
    10240 rows. ``_merged_blocks`` reports the slot boundaries; ``_build_rows``
    then shards each block on its own, so rank 0 ends up owning global rows
    ``[0:512] + [2048:2560] + [4096:5632]``. A single contiguous ``10240/4`` band
    was the bug: right row count, wrong rows, on every rank.
    """
    sizes = [2048, 2048, 6144, 6144]
    layer = _fake_merged(sizes, 4, 0)
    blocks = _merged_blocks(layer, "in_proj_qkv", (0, 1, 2), 10240)
    assert blocks == [(0, 2048), (1, 2048), (2, 6144)]

    # Compose the blocks the way _build does: slice at the boundaries, then shard.
    bands, off = [], 0
    for idx, rows in blocks:
        r0, r1 = _row_shard(layer, rows, idx)
        bands.append((off + r0, off + r1))
        off += rows
    assert bands == [(0, 512), (2048, 2560), (4096, 5632)]
    assert sum(hi - lo for lo, hi in bands) == 10240 // 4

    # A tensor that is one whole block needs no split, and _row_shard is right.
    assert _merged_blocks(layer, "in_proj_z", (3,), 6144) is None
    assert _row_shard(layer, 6144, 3) == (0, 1536)
    ba = _fake_merged([48, 48], 4, 0)
    assert _merged_blocks(ba, "in_proj_ba", (0, 1), 96) == [(0, 48), (1, 48)]


def test_an_unrepresentable_multi_slot_tensor_refuses_instead_of_guessing():
    """Falling through to a contiguous band would reproduce the fault silently."""
    layer = _fake_merged([2048, 2048, 6144, 6144], 4, 0)
    with pytest.raises(VaqError, match="do not cover slots"):
        _merged_blocks(layer, "in_proj_qkv", (0, 1, 2), 8192)
    with pytest.raises(VaqError, match="not contiguous"):
        _merged_blocks(layer, "in_proj_qkv", (0, 2), 4096)
    with pytest.raises(VaqError, match="out of range"):
        _merged_blocks(layer, "in_proj_qkv", (0, 4), 2048)
    plain = _FakeLinear(4, 0)
    with pytest.raises(VaqError, match="publishes no output_sizes"):
        _merged_blocks(plain, "in_proj_qkv", (0, 1), 1024)


# -- the kernels' over-read padding must not be a second copy of the weight ---


def _storage_bytes(tensors) -> int:
    """Bytes the allocator gave up for these tensors, counted per storage.

    Not ``numel``: two views over one allocation cost one allocation, and what
    matters for whether a card still has room is what it handed over.
    """
    seen = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in tensors
    }
    return sum(seen.values())


def _retained(res: VaqResident) -> int:
    """Every byte the resident can still reach, whatever it calls it.

    Walks the slots rather than naming tensors, because the whole point is to
    catch a resident quietly holding something it did not report. A measure that
    listed ``codes``/``index``/``scale`` by hand was blind to the bug below: the
    duplicate lived in a private cache, and the numbers looked unchanged.
    """
    found: list[torch.Tensor] = []
    for cls in type(res).__mro__:
        for slot in getattr(cls, "__slots__", ()):
            value = getattr(res, slot, None)
            if isinstance(value, torch.Tensor):
                found.append(value)
            elif isinstance(value, (tuple, list)):
                found.extend(v for v in value if isinstance(v, torch.Tensor))
    return _storage_bytes(found)


@pytest.mark.parametrize("name", [ATTN, EXPERT])
def test_padding_the_streams_costs_the_padding_not_the_weight(name):
    """The first device decode used to double the resident.

    The streams are padded because the kernels read in aligned runs and over-read
    up to a block past the end. That pad used to be cached *beside* the originals
    -- 48 bytes, which reads like nothing until you notice the cache is a fresh
    allocation of the whole stream plus the pad. A routed-expert bank is cut into
    128 residents per tensor per layer and each decodes on the first step that
    routes to it, so the doubling lands ~384 times per layer, during serving,
    after the memory profile has been taken and the KV cache sized against
    whatever was left. It is what tipped a card over at a 2 MiB request.
    """
    res = _resident(name)
    before = _retained(res)
    streams = _storage_bytes((res.codes, res.index, res.scale))
    reported = res.resident_bytes()
    unpadded = [t.numel() for t in (res.codes, res.index, res.scale)]

    padded = res._device_streams()
    grown = _retained(res) - before
    assert grown <= 3 * STREAM_PAD, (
        f"padding the streams cost {grown / 1024:.1f} KiB on top of "
        f"{before / 1024:.1f} KiB retained, of which the streams themselves "
        f"are {streams / 1024:.1f} KiB. The pad is {3 * STREAM_PAD} B; "
        "everything above that is a second copy of the weight."
    )
    assert [t.numel() for t in padded] == [n + STREAM_PAD for n in unpadded]
    assert res.resident_bytes() == reported, "the size report must not move"

    again = res._device_streams()
    assert [t.data_ptr() for t in again] == [t.data_ptr() for t in padded], (
        "the second decode must reuse the padded streams, not rebuild them"
    )


@pytest.mark.parametrize("name", [ATTN, EXPERT])
def test_a_padded_resident_still_slices_and_decodes_exactly_as_before(name):
    """Everything that reasons about the payload has to see through the pad.

    ``payload`` is what ``slice`` cuts a new resident out of, and a code stream
    running 16 bytes long would fail the new resident's own slack test for
    reasons that have nothing to do with the checkpoint. The decoders pass
    explicit item counts so they were never at risk; the length-reasoning code
    was, and this is the test that keeps it that way.
    """
    res = _resident(name)
    rows = max(1, res.m // 3)
    plain = res.slice(0, rows).decode(torch.float16)
    plain_bytes = res.slice(0, rows).resident_bytes()
    unpadded = [t.numel() for t in (res.codes, res.index, res.scale)]

    res._device_streams()
    assert (
        res.payload.codes.numel(),
        res.payload.index.numel(),
        res.payload.scale.numel(),
    ) == tuple(unpadded), "payload must still be the exact streams, not padded ones"

    assert torch.equal(res.decode_rows(0, rows, torch.float16), plain)
    after = res.slice(0, rows)
    assert torch.equal(after.decode(torch.float16), plain)
    assert after.resident_bytes() == plain_bytes