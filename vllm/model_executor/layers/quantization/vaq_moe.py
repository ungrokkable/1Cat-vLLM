# SPDX-License-Identifier: Apache-6.0
"""VAQ (Variable Adaptive Quantization) fused-expert support.

A VAQ expert bank is one rank-3 tensor -- ``[512, 1280, 2560]`` for a Qwen-style
``gate_up_proj`` -- holding every expert's weight as four packed bit streams. It
is 95% of a real checkpoint's bytes, which is the entire reason this method
exists: the rank-2 path in :mod:`.vaq` cannot express it, and decoding it densely
costs 236 GB of host memory and 3.1 GB of VRAM per layer.

Three decisions here are load-bearing.

**The bank is cut per expert, once, at load.** :meth:`VaqResident.slice` returns
a real resident for one expert's rows, so a rank keeps the experts it owns and
forgets the rest. Cutting at load rather than per forward is what makes the
forward cheap; cutting per expert rather than keeping the bank is what makes
expert parallelism possible at all. Concatenating packed streams into one buffer
is not an option -- the scale stream is ``Q`` bits per block of ``S`` items, so
neighbours' scale bits straddle the join.

**Nothing dense survives the load.** ``w13_weight`` and ``w2_weight`` are
zero-element placeholders and the real weights live on the method.
``process_weights_after_loading`` runs once for the whole model, so a method that
materialised its weights there would hold all 49 MoE layers dense simultaneously
-- which is the memory the format exists to save.

**Only the experts a step actually routes to are decoded.** ``apply`` reads the
active set out of ``topk_ids``, decodes those experts into scratch sized by the
active set, and hands the ordinary Triton path a renumbered ``expert_map``. The
two emulation methods this could have been copied from
(``nvfp4_emulation_moe``, ``ocp_mx_emulation_moe``) dequantize the *whole* bank
every forward, which for VAQ is 3.1 GB per layer per step: the right shape, the
wrong strategy.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.vaq import (
    SIDECAR_NAME,
    VaqError,
    is_vaq_blob,
    read_blob_header,
    unpack_blob,
)
from vllm.model_executor.layers.vaq_resident import (
    GEMV_MAX_TOKENS,
    VaqResident,
)
from vllm.model_executor.utils import set_weight_attrs

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.vaq import VaqConfig


def _resolve_device(d: torch.device) -> torch.device:
    """``cuda`` and ``cuda:0`` are the same card; ``!=`` reports otherwise."""
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return d


def _stream_is_capturing(x: torch.Tensor) -> bool:
    """Whether this tensor's stream is mid CUDA-graph capture.

    Gated on the tensor being on the device, because torch asserts CUDA is
    available rather than answering "no", and the CPU tests and any CPU-side
    decode have to be able to ask.
    """
    return bool(x.is_cuda and torch.cuda.is_current_stream_capturing())

logger = logging.getLogger(__name__)

# Which bank a shard id belongs to. ``w1`` and ``w3`` are halves of one tensor.
_GATE_UP_SHARDS = frozenset({"w1", "w3"})
_DOWN_SHARDS = frozenset({"w2"})

# A precut checkpoint stores the two halves as separate weights, so the shard id
# is what distinguishes them -- the rewritten ``weight_name`` the loader is
# handed is the same ``w13_weight`` for both.
_SHARD_BANK = {"w1": "gate", "w3": "up", "w2": "down"}

# Device memory, reported from inside the load.
#
# A boot died at layer 44/49 with 30.96 GiB allocated by PyTorch on a card whose
# VAQ weight floor measures 18.23 GiB. Nothing in the server's own log explains
# the other 12.7 GiB: vLLM prints device memory during memory *profiling*, which
# runs after weights, and the boot never got there. So the load reports it, and
# reports who holds it, because guessing produced four plausible theories and no
# answer.
#
# The inventory walks ``gc.get_objects()`` rather than the model, because
# ``process_weights_after_loading`` is handed a layer and cannot see the rest of
# the module tree. Shapes are the identification -- a ``[N, M]`` table is
# unmistakable even without a name.
_MEM_THRESHOLDS_GIB = (16.0, 20.0, 24.0, 28.0)
_MEM_INVENTORIED: set[int] = set()
_MEM_INVENTORY_BYTES = 64 * 2**20
_VAQ_DEVICE_BYTES: dict[int | None, int] = {}
_FIRST_LAYER_SEEN: set[int | None] = set()


def _mem_note(device: torch.device) -> str:
    """A one-line device memory reading, for appending to a load log line."""
    if device.type != "cuda":
        return ""
    alloc = torch.cuda.memory_allocated(device) / 2**30
    resv = torch.cuda.memory_reserved(device) / 2**30
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    return f" | card {alloc:.2f} GiB alloc, {resv:.2f} reserved, {peak:.2f} peak"


def _mem_inventory(device: torch.device, why: str, min_bytes: int = _MEM_INVENTORY_BYTES) -> None:
    """Name every large tensor on ``device``, largest first.

    Log-only, and deliberately blunt: it walks the garbage collector rather than
    a tracker, so it cannot miss an allocation made by code that never heard of
    VAQ. That is the point -- the missing memory is expected to belong to
    something else in the process.
    """
    if device.type != "cuda":
        return
    import gc

    agg: dict[tuple, list] = {}
    for obj in gc.get_objects():
        try:
            if not torch.is_tensor(obj) or not obj.is_cuda:
                continue
            if obj.device != device:
                continue
            nbytes = obj.numel() * obj.element_size()
        except Exception:
            continue
        if nbytes < min_bytes:
            continue
        row = agg.setdefault((tuple(obj.shape), str(obj.dtype)), [0, 0])
        row[0] += 1
        row[1] += nbytes

    alloc = torch.cuda.memory_allocated(device) / 2**30
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])[:16]
    named = sum(r[1][1] for r in rows) / 2**30
    logger.warning(
        "VAQ MEM %s: %.2f GiB allocated on %s; %d tensors >= %d MiB, %.2f GiB of it",
        why,
        alloc,
        device,
        sum(r[1][0] for r in rows),
        min_bytes // 2**20,
        named,
    )
    for (shape, dtype), (count, nbytes) in rows:
        logger.warning(
            "VAQ MEM   %8.3f GiB  %d x %s %s",
            nbytes / 2**30,
            count,
            "x".join(map(str, shape)),
            dtype,
        )
    logger.warning(
        "VAQ MEM   %.3f GiB is in tensors smaller than %d MiB or not reachable "
        "from the collector",
        alloc - named,
        min_bytes // 2**20,
    )


def _mem_check(device: torch.device, where: str) -> None:
    """Inventory once per threshold, so a growing card gets caught in the act."""
    if device.type != "cuda":
        return
    alloc = torch.cuda.memory_allocated(device) / 2**30
    for i, limit in enumerate(_MEM_THRESHOLDS_GIB):
        if alloc >= limit and i not in _MEM_INVENTORIED:
            _MEM_INVENTORIED.add(i)
            _mem_inventory(device, f"{where} crossed {limit:.0f} GiB")


# One expert scratch buffer for the whole process, not one per layer.
#
# The routed path has to hand the ordinary fused kernel dense weights, so the
# experts a step routed to are decoded into scratch first. A fresh
# ``torch.empty`` per call is the worst citizen on the card: its size changes
# every step with the size of the active set, it reaches ~1.3 GiB at a
# 2048-token prefill, and it recurs 49 times per forward. Reallocating that
# against a card whose KV cache was sized to the last free byte is how a 2 MiB
# request fails while 3 GiB sits in reserved-but-unallocated fragments.
#
# A grow-only buffer fixes the size, and sharing it across layers is what keeps
# the cost at 1.3 GiB rather than 49 of them. That sharing is sound because the
# MoE layers run one after another on the same stream: only one is ever writing
# the buffer, and stream order means the next layer cannot overwrite what this
# layer's kernel is still reading. It is allocated on the first routed forward,
# which is inside the memory-profiling run, so the peak the KV cache is sized
# against already includes it.
_SCRATCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _stream_ceiling() -> int:
    """Widest step that streams, or 0 to turn streaming off.

    ``VAQ_MOE_MAX_STREAM_TOKENS``. The two routed paths make different bets --
    one reads the packed codes once per expert per step, the other decodes once
    and reuses the weight across the batch -- and which wins is a property of
    the card, the width, and the routing, none of which are settled by reading
    the code. A serve window is the only place that question gets answered, and
    it is short and expensive, so the switch has to be an environment variable
    rather than an edit and a rebuild.

    Anything above ``GEMV_MAX_TOKENS`` is still correct: an expert's rows are
    chunked before the GEMV sees them, so a wider step just falls back to a
    decoded matmul per expert rather than computing wrongly.
    """
    raw = os.environ.get("VAQ_MOE_MAX_STREAM_TOKENS", "")
    if not raw:
        return GEMV_MAX_TOKENS
    try:
        n = int(raw)
    except ValueError:
        logger.warning(
            "VAQ: VAQ_MOE_MAX_STREAM_TOKENS=%r is not an integer; streaming "
            "steps of at most %d tokens", raw, GEMV_MAX_TOKENS,
        )
        return GEMV_MAX_TOKENS
    return max(0, n)


def _expert_scratch(
    device: torch.device,
    dtype: torch.dtype,
    slots: int,
    shape13: tuple[int, int],
    shape2: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The process-wide ``[gate; up]`` and ``down`` scratch, grown if too small."""
    n13, k13 = shape13
    n2, k2 = shape2
    buf = _SCRATCH.get(device)
    if (
        buf is None
        or buf[0].shape[1:] != (n13, k13)
        or buf[1].shape[1:] != (n2, k2)
        or buf[0].dtype != dtype
        or buf[0].shape[0] < slots
    ):
        if buf is not None:
            logger.info(
                "VAQ: growing the expert scratch from %d to %d slots of %s",
                buf[0].shape[0],
                slots,
                (n13, k13),
            )
        buf = (
            torch.empty((slots, n13, k13), device=device, dtype=dtype),
            torch.empty((slots, n2, k2), device=device, dtype=dtype),
        )
        _SCRATCH[device] = buf
    return buf


def _expert_mm(
    res: VaqResident,
    act: torch.Tensor,
    tally: dict[str, int] | None = None,
) -> torch.Tensor:
    """``act @ W.T`` for one expert, from the codes where the kernel allows.

    The GEMV is the point of the streaming path: it reads the packed bytes and
    never forms the weight, so an expert costs its packed size in memory
    traffic rather than its dense size written and then read back.

    When the kernel is absent or retired, decoding this one expert and doing an
    ordinary matmul is still the right answer *here*. The alternative is the
    batched path, which materialises every routed expert at once -- 1.3 GiB on a
    card that had no room for it. One expert at a time costs a 6 MiB tile.

    ``tally``, if given, counts which of the two happened. A streamed step that
    never reaches the GEMV still avoids the scratch buffer but reads every weight
    in full, so it is a different machine from the one that was designed, and
    nothing in the output would say so.
    """
    if act.dtype == torch.float16:
        got = res.gemv(act)
        if got is not None:
            if tally is not None:
                tally["gemv"] += 1
            return got
    if tally is not None:
        tally["dense"] += 1
    return act.to(torch.float16) @ res.decode(torch.float16).t()


_STREAM_REPORTED = False


def _report_stream_step(
    prefix: str, n_tokens: int, n_experts: int, tally: dict[str, int]
) -> None:
    """Say once what a streamed step actually used, then stop saying it.

    Whether the packed GEMV ran is the whole difference between this path and
    the one it replaced, and it is invisible from the outside: if the kernel is
    missing, retired after disagreeing once, or built for a different arch, the
    step still streams, still avoids the scratch, and still decodes every weight
    in full -- a slower version of the old path that looks identical in the
    output. Forty-nine layers per step is far too often to say so, and once is
    enough to read out of a serve log.
    """
    global _STREAM_REPORTED
    if _STREAM_REPORTED:
        return
    _STREAM_REPORTED = True
    total = tally["gemv"] + tally["dense"]
    if tally["gemv"]:
        logger.info(
            "VAQ: %s streamed a %d-token step over %d expert(s); the packed GEMV "
            "served %d of %d projections", prefix, n_tokens, n_experts,
            tally["gemv"], total,
        )
    else:
        logger.warning(
            "VAQ: %s streamed a %d-token step over %d expert(s) but the packed "
            "GEMV served none of the %d projections -- every weight is being "
            "decoded before the multiply. The scratch buffer is still avoided, "
            "but none of the bandwidth saving is happening; check that the sm70 "
            "row ops built and were not retired.",
            prefix, n_tokens, n_experts, total,
        )


class VaqFusedMoEMethod(FusedMoEMethodBase):
    """A ``FusedMoE`` whose expert banks stay compressed in VRAM."""

    def __init__(self, config: "VaqConfig", moe: FusedMoEConfig, prefix: str) -> None:
        super().__init__(moe)
        self.quant_config = config
        self.prefix = prefix
        # Indexed by *local* expert id; filled by process_weights_after_loading.
        self._w13: list[VaqResident] = []
        self._w2: list[VaqResident] = []
        # A precut checkpoint stores gate and up as two separate weights, so the
        # w13 half of an expert is two residents rather than one. None whenever
        # the checkpoint shipped a fused rank-3 bank, which is the common case.
        self._w13_up: list[VaqResident] | None = None
        self._local_to_global: torch.Tensor | None = None
        self._global_to_local: torch.Tensor | None = None
        self._shape13: tuple[int, int] = (0, 0)
        self._shape2: tuple[int, int] = (0, 0)
        self._num_local_experts = 0
        # Read once, here, because the parallel config is a plain dataclass that
        # survives into the worker, unlike anything derived at load time.
        self._tp_size = int(moe.moe_parallel_config.tp_size)

    def _refuse_tensor_parallel(self) -> None:
        """Fail here if the experts are split along a dimension we cannot cut.

        Plain tensor parallelism shards the intermediate dimension. That hits the
        two banks differently, and only one of them is actually a problem:

        * ``w13`` is ``[2I, H]`` with K=H, so sharding I removes ROWS. That is the
          slice :func:`slice_packed` already does, no format change needed.
        * ``w2`` is ``[H, I]`` with K=I, so sharding I removes COLUMNS -- it
          shortens the reduction axis. :func:`slice_packed` cannot do that today.

        The reason is an alignment property of the shipped spec, not of VAQ. The
        code and index streams slice cleanly, because the sub-chunk N=4 divides the
        TP=4 shard of 160. The scale stream does not: the expert container ships
        S=64, and 160/64 is 2.5, so a shard would need half a scale code. S=32
        divides 160 (and 640) and costs about 1.8% of the 4.3182 b/p rate; S=16
        matches NVFP4's group size and costs about 5.4%.

        So this is a checkpoint-format choice plus unimplemented k-slicing, not a
        limit of the format. Decoding ``w2`` instead would cost 512x2560x160 fp16
        = 419 MB per layer, ~20 GiB per rank across the 49 MoE layers on a 32 GB
        card, which is why that is not the fallback either.
        """
        if self._tp_size <= 1:
            return
        pc = self.moe.moe_parallel_config
        raise VaqError(
            f"{self.prefix}: packed experts with tensor parallelism across "
            f"{self._tp_size} ranks would shard w2's reduction axis, and "
            f"slice_packed can only cut rows. Launch with "
            f"--enable-expert-parallel, which makes each rank own a subset of "
            f"the experts in full (tp_size 1, ep_size {pc.ep_size})."
        )

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Register the two banks as empty placeholders with our own loader.

        The names have to be ``w13_weight`` and ``w2_weight``: that is what
        ``FusedMoE``'s expert mapping resolves ``experts.gate_up_proj`` and
        ``experts.down_proj`` to, and that mapping runs before any quant code sees
        a tensor. The shapes do not, because nothing reads them -- see the module
        docstring for why the real weights cannot live in a parameter.
        """
        # Before registering anything: a wrong parallel layout is worth saying so
        # about, and saying it here costs nothing rather than after 95 GiB streams.
        self._refuse_tensor_parallel()

        self._num_local_experts = int(num_experts)
        layer._vaq_out_dtype = params_dtype
        # key -> (cpu residents, shape). Cut on arrival, not at
        # process_weights_after_loading: see _make_weight_loader.
        layer._vaq_banks: dict[str, tuple[list[VaqResident], tuple[int, int]]] = {}
        # Per-expert arrivals, from a precut checkpoint: (bank, local expert id)
        # -> resident, where bank is "gate", "up" or "down". A fused bank fills
        # `_vaq_banks` instead and this stays empty.
        layer._vaq_experts: dict[tuple[str, int], VaqResident] = {}
        # Identity of the blobs already taken, keyed by the stream they arrived on.
        # The cut result shares nothing with its source, so the raw blob cannot be
        # recognised again once the cut has replaced it.
        layer._vaq_seen: dict[Any, tuple[int, int]] = {}

        keep = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}
        for pname in ("w13_weight", "w2_weight"):
            param = torch.nn.Parameter(
                torch.empty(0, dtype=torch.uint8), requires_grad=False
            )
            layer.register_parameter(pname, param)
            set_weight_attrs(param, keep)
            # Setting the attribute rather than registering a v2 loader, because
            # `FusedMoE.load_weights` reads `getattr(param, "weight_loader",
            # self.weight_loader)` -- a parameter attribute wins outright.
            param.weight_loader = self._make_weight_loader(layer)  # type: ignore[attr-defined]

    def _make_weight_loader(self, layer: torch.nn.Module) -> Any:
        """Take a bank off the stream instead of writing into a parameter.

        ``FusedMoE.load_weights`` identifies a fused bank by ``dim() == 3``, which
        a packed blob is not -- a blob is deliberately 1-D so the ordinary weight
        loader can carry it. Left with the default loader a blob would be
        ``unsqueeze(0)``d and consumed as expert 0 of a one-expert model, silently
        leaving 511 experts uninitialised.

        The gate/up mapping calls this twice with the *same bytes*, once as shard
        ``w1`` and once as shard ``w3`` -- though not the same tensor object, since
        a blob is 1-D and the loader's ``unbind()`` mints a fresh view per call
        (measured on the server: same ``data_ptr``, same ``numel``, ``is`` False).
        Comparing object identity made the duplicate guard fire on every real MoE
        layer, on the first boot that ever reached one with packing on; pointer
        plus length is the right question, because two banks that genuinely differ
        cannot share both. That split would run along the bank's row
        axis, which is the axis VAQ slices exactly, so the stored bank already
        *is* the ``[gate; up]`` layout the kernel wants: the second call is
        redundant rather than something to reconcile, and ``expert_id`` -- which
        the loader repurposes as the ``chunk(2, dim=1)`` index -- is ignored.
        """

        def weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str = "",
            shard_id: Any = None,
            expert_id: int = 0,
            return_success: bool = False,
        ) -> Any:
            del param
            if not is_vaq_blob(loaded_weight):
                raise VaqError(
                    f"{self.prefix}: claimed as a packed VAQ expert block but the "
                    f"checkpoint offered a dense {tuple(loaded_weight.shape)} "
                    f"tensor for {weight_name!r} (shard {shard_id!r}). The claim is "
                    f"made on this layer's layer-relative name matching the owner "
                    f"of an expert entry in {SIDECAR_NAME}; either that is matching "
                    f"something it should not, or the checkpoint is not packed."
                )
            if shard_id in _GATE_UP_SHARDS:
                key = "w13"
            elif shard_id in _DOWN_SHARDS:
                key = "w2"
            else:
                raise VaqError(
                    f"{self.prefix}: VAQ expert banks arrive as shards w1/w3/w2, "
                    f"not {shard_id!r}"
                )
            # The blob says which layout it is, so both checkpoint shapes load
            # from one build: rank 3 is a fused bank, rank 2 is one expert's
            # weight, which is what a precut checkpoint stores. The header only,
            # because reading the blob proper would copy the streams just to
            # count them.
            rank = len(read_blob_header(loaded_weight)["shape"])
            if rank == 2:
                return self._take_expert(
                    layer, loaded_weight, key, shard_id, expert_id, return_success
                )
            if rank != 3:
                raise VaqError(
                    f"{self.prefix}: a VAQ expert weight arrived packed at rank "
                    f"{rank}. Only 3 (a fused bank) and 2 (one expert) mean "
                    f"anything here."
                )
            seen = layer._vaq_seen.get(key)
            here = (loaded_weight.data_ptr(), loaded_weight.numel())
            if seen is not None:
                if seen != here:
                    raise VaqError(
                        f"{self.prefix}: two different packed banks arrived for "
                        f"{key}; a fused expert block is one tensor"
                    )
                return True if return_success else None
            layer._vaq_seen[key] = here
            # Cut now, while this is the only bank in the process.
            #
            # `process_weights_after_loading` runs after `load_weights` returns
            # (base_loader.py:64 then :80), so deferring the cut means every MoE
            # layer's *whole* bank is held at once: 62.19 GiB of expert streams
            # per rank, measured off this checkpoint's shard headers, 248 GiB
            # across four ranks on a box with 125 GB. The kernel OOM-killed three
            # ranks silently and rank 0 reported the survivor's view -- a gloo
            # "Connection reset by peer" mid-load, with no traceback from anyone.
            #
            # Cutting on arrival holds one bank at a time instead of all 49, and
            # keeps only the 128 experts this rank owns: ~17 GiB per rank rather
            # than 62. `VaqResident.slice` copies rather than aliases, which is
            # what makes the release real rather than nominal.
            layer._vaq_banks[key] = self._cut_bank_cpu(layer, loaded_weight, key)
            return True if return_success else None

        return weight_loader

    def _take_expert(
        self,
        layer: torch.nn.Module,
        blob: torch.Tensor,
        key: str,
        shard_id: str,
        expert_id: int,
        return_success: bool,
    ) -> Any:
        """Take one expert's packed weight off the stream.

        A precut checkpoint stores each expert separately, so there is nothing to
        cut -- the blob is already the resident. What has to be right is which
        expert it is and which half of ``w13`` it belongs to.

        ``expert_id`` here is the *global* id: ``FusedMoE.load_weights`` reads it
        out of the checkpoint name, and the mapping is built over all
        ``num_experts`` entries regardless of how they are later distributed.
        Translating it through the layer's expert map is what lets a rank ignore
        the three quarters of the file it was not given -- and with
        ``--enable-ep-weight-filter`` those streams are never read from disk at
        all, which is the entire reason the precut layout exists.
        """
        bank = _SHARD_BANK[shard_id]
        seen_key = (bank, expert_id)
        here = (blob.data_ptr(), blob.numel())
        if seen_key in layer._vaq_seen:
            # The fused path can legitimately see the same bytes twice; here a
            # repeat is the same expert arriving again, and a *different* blob
            # for one expert id means the mapping and the checkpoint disagree.
            if layer._vaq_seen[seen_key] != here:
                raise VaqError(
                    f"{self.prefix}: two different packed weights arrived for "
                    f"expert {expert_id} ({bank}). A precut checkpoint names each "
                    f"expert's weight once."
                )
            return True if return_success else None

        local = layer._map_global_expert_id_to_local_expert_id(expert_id)
        if local < 0:
            # Not this rank's expert. Recorded so a genuine duplicate is still
            # recognised, but nothing is kept.
            layer._vaq_seen[seen_key] = here
            return True if return_success else None

        name, container_name, shape, payload = unpack_blob(blob)
        container = self.quant_config.containers.get(container_name)
        if container is None:
            raise VaqError(
                f"{name}: blob names container {container_name!r}, which "
                f"{SIDECAR_NAME} does not define"
            )
        rows, cols = (int(d) for d in shape)
        layer._vaq_seen[seen_key] = here
        layer._vaq_experts[(bank, local)] = VaqResident(
            f"{self.prefix}[{bank}.e{expert_id}]",
            payload,
            container,
            (rows, cols),
        )
        return True if return_success else None

    # ------------------------------------------------------------------
    # post-load
    # ------------------------------------------------------------------

    def _expected_shapes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The ``[rows, cols]`` each bank must have, per this layer's sharding."""
        hidden = self.moe.hidden_dim
        inter = self.moe.intermediate_size_per_partition
        want13 = (2 * inter if self.moe.is_act_and_mul else inter, hidden)
        want2 = (hidden, inter)
        return want13, want2

    def _cut_bank_cpu(
        self,
        layer: torch.nn.Module,
        blob: torch.Tensor,
        key: str,
    ) -> tuple[list[VaqResident], tuple[int, int]]:
        """Slice a packed bank into one *host* resident per expert this rank owns.

        The parent resident exists to derive the row offset table once. Slicing
        without it re-derives over all ``experts * rows`` rows per expert, which on
        a real bank is 7.6 s x 128 experts x 49 layers -- most of a fourteen-hour
        load, for the same table every time.

        The residents stay on the CPU here. The device is not this function's
        business -- the loader moves parameters after ``load_weights`` returns, and
        the only reason to wait for it would be to hold every bank in the model in
        host RAM until then, which is what killed the boot.
        """
        name, container_name, shape, payload = unpack_blob(blob)
        container = self.quant_config.containers.get(container_name)
        if container is None:
            raise VaqError(
                f"{name}: blob names container {container_name!r}, which "
                f"{SIDECAR_NAME} does not define"
            )
        if len(shape) != 3:
            raise VaqError(
                f"{name}: an expert bank is rank 3 [experts, rows, cols], got "
                f"{'x'.join(map(str, shape))}"
            )
        n_experts, rows_per, cols = (int(d) for d in shape)

        bank = VaqResident(f"{self.prefix}[{key}]", payload, container, shape)
        out: list[VaqResident | None] = [None] * self._num_local_experts
        for g in range(n_experts):
            local = layer._map_global_expert_id_to_local_expert_id(g)
            if local < 0:
                continue
            sub = bank.slice(g * rows_per, (g + 1) * rows_per)
            out[local] = VaqResident(
                f"{self.prefix}[{key}.e{g}]",
                sub.payload,
                container,
                (rows_per, cols),
            )

        missing = [i for i, r in enumerate(out) if r is None]
        if missing:
            raise VaqError(
                f"{self.prefix}: {len(missing)} of {self._num_local_experts} local "
                f"experts got no rows from {name}, which has {n_experts} experts; "
                f"the expert map and the checkpoint disagree about the layout"
            )
        return [r for r in out if r is not None], (rows_per, cols)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        experts = getattr(layer, "_vaq_experts", None)
        banks = getattr(layer, "_vaq_banks", None)
        if experts and banks:
            raise VaqError(
                f"{self.prefix}: both fused banks {sorted(banks)} and "
                f"{len(experts)} per-expert weights reached this layer. A "
                f"checkpoint is one layout or the other; mixing them would leave "
                f"it undefined which set the forward should read."
            )
        if experts:
            self._post_load_per_expert(layer, experts)
        else:
            self._post_load_fused(layer, banks)

    @staticmethod
    def _to_device(
        residents: list[VaqResident], device: torch.device
    ) -> list[VaqResident]:
        """Move host residents to the card, carrying the offset table with them.

        ``total_code_bits`` has to be passed explicitly: reading it back off a
        device-resident table costs a host sync per resident, which over 12,544
        residents is most of a boot.
        """
        return [
            VaqResident(
                r.name,
                r.payload.to(device),
                r.container,
                r.shape,
                row_bits=r.row_bits.to(device),
                total_code_bits=r.total_code_bits,
            )
            for r in residents
        ]

    def _post_load_fused(self, layer: torch.nn.Module, banks: Any) -> None:
        if not banks or set(banks) != {"w13", "w2"}:
            raise VaqError(
                f"{self.prefix}: claimed as a packed VAQ expert block but "
                f"{sorted(banks or {})} reached it. Either the model renamed the "
                f"banks away from the manifest, or {SIDECAR_NAME} lists a bank "
                f"this build of the model does not create."
            )
        device = layer.w13_weight.device
        # The cut already happened, on the host, as each bank arrived. All that is
        # left is to put the bytes where the kernel will read them.
        (cpu13, shape13), (cpu2, shape2) = banks["w13"], banks["w2"]
        want13, want2 = self._expected_shapes()
        if shape13 != want13 or shape2 != want2:
            raise VaqError(
                f"{self.prefix}: the checkpoint's banks are "
                f"{'x'.join(map(str, (len(cpu13), *shape13)))} and "
                f"{'x'.join(map(str, (len(cpu2), *shape2)))}, but this layer "
                f"expects {'x'.join(map(str, (len(cpu13), *want13)))} and "
                f"{'x'.join(map(str, (len(cpu2), *want2)))}. A fused gate/up "
                f"bank has to be [gate; up] along its row axis."
            )
        # The most informative single reading of the whole boot: what the card
        # already holds before any expert byte is added to it. If the weight
        # floor is 18.23 GiB and the allocator ended at 30.96, this is where the
        # difference either shows up or does not.
        if device.index not in _FIRST_LAYER_SEEN:
            _FIRST_LAYER_SEEN.add(device.index)
            _mem_inventory(device, f"{self.prefix}: first MoE layer, before any expert")

        try:
            self._w13 = self._to_device(cpu13, device)
            self._w2 = self._to_device(cpu2, device)
        except torch.cuda.OutOfMemoryError:
            # The traceback says where it ran out, which is never where the
            # memory went. Name the holders before the process dies.
            _mem_inventory(device, f"{self.prefix}: device OOM building residents")
            raise
        self._finish(layer, device, shape13, shape2)

    def _post_load_per_expert(self, layer: torch.nn.Module, experts: Any) -> None:
        """Assemble per-expert weights into the two banks the forward wants.

        The checkpoint split gate from up because that is what ``FusedMoE``'s
        expert mapping can name, and so the EP weight filter can skip a non-local
        expert's bytes before reading them. The forward wants them back together,
        because ``fused_experts_impl`` takes one ``[2*I, K]`` w1 per expert.
        """
        device = layer.w13_weight.device
        n = self._num_local_experts
        want13, want2 = self._expected_shapes()
        half = (want13[0] // 2, want13[1]) if self.moe.is_act_and_mul else want13

        def gather(bank: str, want: tuple[int, int]) -> list[VaqResident]:
            have = [experts.get((bank, i)) for i in range(n)]
            missing = [i for i, r in enumerate(have) if r is None]
            if missing:
                raise VaqError(
                    f"{self.prefix}: {len(missing)} of {n} local experts have no "
                    f"packed {bank!r} weight. Either the checkpoint is not precut "
                    f"all the way through, or the expert map and the checkpoint "
                    f"disagree about which experts are here."
                )
            wrong = [i for i, r in enumerate(have) if r is not None and r.shape != want]
            if wrong:
                raise VaqError(
                    f"{self.prefix}: {len(wrong)} local experts shipped {bank!r} "
                    f"as {'x'.join(map(str, have[wrong[0]].shape))} where this "
                    f"layer needs {'x'.join(map(str, want))}."
                )
            return self._to_device([r for r in have if r is not None], device)

        if device.index not in _FIRST_LAYER_SEEN:
            _FIRST_LAYER_SEEN.add(device.index)
            _mem_inventory(device, f"{self.prefix}: first MoE layer, before any expert")

        try:
            gate = gather("gate", half)
            up = gather("up", half) if self.moe.is_act_and_mul else None
            down = gather("down", want2)
        except torch.cuda.OutOfMemoryError:
            _mem_inventory(device, f"{self.prefix}: device OOM building residents")
            raise
        self._w13, self._w13_up, self._w2 = gate, up, down
        self._finish(layer, device, want13, want2)

    def _finish(
        self,
        layer: torch.nn.Module,
        device: torch.device,
        shape13: tuple[int, int],
        shape2: tuple[int, int],
    ) -> None:
        """Report the layer and let go of everything the host was holding."""
        self._shape13, self._shape2 = shape13, shape2
        self._build_expert_maps(layer, len(self._w13), device)

        # Drop the host copies. Nothing reads them again, and holding them would
        # double the per-layer footprint for the rest of the run.
        layer._vaq_banks = {}
        layer._vaq_experts = {}
        layer._vaq_seen = {}

        mine = sum(r.resident_bytes() for r in self._w13 + self._w2)
        if self._w13_up is not None:
            mine += sum(r.resident_bytes() for r in self._w13_up)
        _VAQ_DEVICE_BYTES[device.index] = _VAQ_DEVICE_BYTES.get(device.index, 0) + mine
        logger.info(
            "VAQ %s: %d experts packed, %.2f GiB resident "
            "(%dx%s / %dx%s)%s",
            self.prefix,
            len(self._w13),
            mine / 2**30,
            len(self._w13),
            "x".join(map(str, shape13)),
            len(self._w2),
            "x".join(map(str, shape2)),
            _mem_note(device)
            + f", {(_VAQ_DEVICE_BYTES.get(device.index, 0)) / 2**30:.2f} GiB of it VAQ",
        )
        _mem_check(device, self.prefix)

    def _build_expert_maps(
        self, layer: torch.nn.Module, n_local: int, device: torch.device
    ) -> None:
        """Invert ``layer.expert_map`` so the forward can renumber experts.

        ``expert_map`` is global -> local with -1 where the expert is not on this
        rank. ``apply`` needs the other direction, to place an active expert in a
        scratch slot, and reading the map once here keeps the forward free of any
        scan over 512 entries.
        """
        emap = getattr(layer, "expert_map", None)
        if emap is None:
            self._global_to_local = None
            self._local_to_global = torch.arange(
                n_local, dtype=torch.int64, device=device
            )
            return
        g2l = emap.to(device=device, dtype=torch.int64)
        l2g = torch.full((n_local,), -1, dtype=torch.int64, device=device)
        present = g2l >= 0
        l2g[g2l[present]] = torch.nonzero(present, as_tuple=False).flatten()
        if bool((l2g < 0).any()):
            raise VaqError(
                f"{self.prefix}: the expert map leaves "
                f"{int((l2g < 0).sum())} of {n_local} local experts with no global "
                f"expert behind them"
            )
        self._global_to_local = g2l
        self._local_to_global = l2g

    # ------------------------------------------------------------------
    # compute
    # ------------------------------------------------------------------

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        # Nothing downstream can consume a VAQ weight scale, and a config claiming
        # unquantised fp16 would invite a backend to read the empty placeholder
        # parameters and compute zeros.
        return None

    def maybe_make_prepare_finalize(self, routing_tables: Any = None) -> None:
        # Returning a prepare/finalize would have the layer replace this method
        # with FusedMoEModularMethod, which knows nothing about packed banks.
        return None

    def _apply_streamed(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        local: torch.Tensor,
    ) -> torch.Tensor:
        """Apply each routed expert straight from the packed codes.

        The batched path decodes every expert this step touched into one dense
        buffer and hands it to ``fused_experts_impl``. That is the right shape
        for a prefill, where one decoded weight serves thousands of tokens, and
        the wrong shape for a decode step, where a handful of tokens each visit
        ten experts and the buffer is sized by the experts touched rather than
        by the work done. This walks the experts one at a time instead, so
        nothing wider than a single ``[1280, 2560]`` tile ever exists and the
        1.3 GiB scratch is never touched.

        It mirrors ``fused_experts_impl`` term for term rather than merely
        agreeing with it: the same ``apply_moe_activation``, so the gated
        multiply is the same kernel and in the same order; the router weights
        applied on the same side of the expert; the top-k reduction accumulated
        in fp32. That matters because a gate/up swap would change no dimension
        anywhere -- both halves are the same width -- so only a comparison
        against the path being replaced would ever notice.
        """
        from vllm.model_executor.layers.fused_moe.activation import (
            MoEActivation,
            apply_moe_activation,
        )

        n_tokens = int(x.shape[0])
        topk = int(topk_ids.shape[1])
        # Parsed the same way ``fused_experts_impl`` parses the string ``apply``
        # hands it, so both paths agree on which activation ran. The gate split
        # follows the activation rather than a layer flag, as the kernel's own
        # ``adjust_N_for_activation`` does.
        activation = MoEActivation.from_str(layer.activation.value)

        flat_ids = local.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        xs = x.repeat_interleave(topk, dim=0)
        if layer.apply_router_weight_on_input:
            xs = xs * flat_w.unsqueeze(1).to(xs.dtype)

        # Pairs this rank does not own stay zero, which is what the batched path
        # does by mapping them to -1 and zeroing its output cache.
        out = torch.zeros(
            (n_tokens * topk, x.shape[1]), dtype=x.dtype, device=x.device
        )
        tally = {"gemv": 0, "dense": 0}
        experts = torch.unique(flat_ids[flat_ids >= 0])
        for expert in experts.tolist():
            sel = torch.nonzero(flat_ids == expert, as_tuple=True)[0]
            # An expert's row count, not the token count, is what the GEMV is
            # sized by, and top-k can pile every pair onto one expert -- eight
            # tokens at top-10 is eighty rows on a kernel that implements up to
            # eight. Chunking keeps every call inside the implemented widths;
            # the concatenation only happens in that piled-up case.
            for lo in range(0, int(sel.numel()), GEMV_MAX_TOKENS):
                part = sel[lo: lo + GEMV_MAX_TOKENS]
                rows = xs[part]
                pre = _expert_mm(self._w13[expert], rows, tally)
                if self._w13_up is not None:
                    pre = torch.cat(
                        [pre, _expert_mm(self._w13_up[expert], rows, tally)], dim=1
                    )
                n_mid = pre.shape[1] // 2 if activation.is_gated else pre.shape[1]
                mid = torch.empty(
                    (pre.shape[0], n_mid), dtype=pre.dtype, device=pre.device
                )
                apply_moe_activation(activation, mid, pre)
                y = _expert_mm(self._w2[expert], mid, tally)
                if not layer.apply_router_weight_on_input:
                    y = y * flat_w[part].unsqueeze(1).to(y.dtype)
                out.index_copy_(0, part, y)

        _report_stream_step(self.prefix, n_tokens, int(experts.numel()), tally)
        return out.view(n_tokens, topk, -1).float().sum(dim=1).to(x.dtype)

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Decode the routed experts into scratch and run the ordinary kernel.

        The *view* handed down is sized by the active set rather than the local
        one, and the ``expert_map`` handed to ``fused_experts_impl`` is rebuilt to
        match: global id -> scratch slot, -1 everywhere else. That kernel takes
        its expert count from ``w1.size(0)`` and drops every (token, expert) pair
        the map sends to -1, so a rank neither decodes nor computes for experts it
        was not routed to. At ``--max-num-seqs 1`` with four speculative tokens
        that is a handful of experts out of 128, which is the whole difference
        between this and dequantizing the bank.

        The buffer behind the view is the process-wide one and does not change
        size, so the step-to-step swing in how many experts fired costs a shorter
        copy, not a different allocation.
        """
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

        if not self._w13:
            raise VaqError(
                f"{self.prefix}: forward before the expert banks were cut"
            )
        del shared_experts, shared_experts_input

        # Which experts to decode is a property of the tokens in this step, so
        # the count is only knowable on the host and the scratch is a different
        # size every call. Both are fatal inside a capture, and the failure
        # torch reports for them is a corrupt graph or a silent wrong answer
        # rather than something anyone would trace back to here. Saying so now
        # costs nothing and turns a week of debugging into one line.
        dev = _resolve_device(self._w13[0].codes.device)
        if dev != _resolve_device(x.device):
            raise VaqError(
                f"{self.prefix}: the packed experts live on {dev} but the forward "
                f"is running on {x.device}. Nothing would crash -- every expert "
                f"would simply decode on the wrong device, at roughly a hundredth "
                f"of the speed of computing at all. The experts are cut onto "
                f"whatever device the placeholder parameter had after the loader "
                f"moved it, so this means the layer was never moved."
            )

        if _stream_is_capturing(x):
            raise VaqError(
                f"{self.prefix}: the VAQ routed-expert path cannot run inside a "
                f"CUDA graph. Which experts to touch is a property of the tokens "
                f"in this step, so the set is read back to the host and either "
                f"the scratch is sized by it or the number of per-expert kernels "
                f"varies. Run with --enforce-eager (or a cudagraph_mode that "
                f"leaves the MoE region eager)."
            )

        ids = topk_ids.reshape(-1).to(torch.int64)
        local = ids if self._global_to_local is None else self._global_to_local[ids]
        active = torch.unique(local[local >= 0])
        n = int(active.numel())
        if n == 0:
            return torch.zeros_like(x)

        # A decode step visits a handful of experts with a handful of tokens
        # each; a prefill visits all of them with thousands. Only the first is
        # better off one expert at a time -- see _apply_streamed. The bound is
        # on the token count rather than on the experts touched, because that is
        # what guarantees every per-expert GEMV stays within the widths the
        # kernel actually implements.
        if int(x.shape[0]) <= _stream_ceiling():
            return self._apply_streamed(
                layer, x, topk_weights, topk_ids, local
            )

        buf1, buf2 = _expert_scratch(
            x.device, x.dtype, len(self._w13), self._shape13, self._shape2
        )
        w1, w2 = buf1[:n], buf2[:n]
        for slot, expert in enumerate(active.tolist()):
            gate = self._w13[expert].decode(x.dtype)
            if self._w13_up is None:
                w1[slot].copy_(gate)
            else:
                # A precut checkpoint stores gate and up apart, so the [gate; up]
                # layout the kernel wants is assembled here rather than at load --
                # concatenating the two packed streams is not available, since a
                # neighbour's scale bits would straddle the join.
                w1[slot, : gate.shape[0]].copy_(gate)
                w1[slot, gate.shape[0]:].copy_(self._w13_up[expert].decode(x.dtype))
            w2[slot].copy_(self._w2[expert].decode(x.dtype))

        g = int(layer.global_num_experts)
        emap = torch.full((g,), -1, dtype=torch.int32, device=x.device)
        emap[self._local_to_global[active]] = torch.arange(
            n, dtype=torch.int32, device=x.device
        )

        return fused_experts_impl(
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation.value,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=g,
            expert_map=emap,
        )
