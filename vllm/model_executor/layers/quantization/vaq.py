# SPDX-License-Identifier: Apache-6.0
"""VAQ (Variable Adaptive Quantization) checkpoint support.

VAQ is a *container* format rather than a compute format.  A VAQ checkpoint
stores each weight as four byte streams (codes / index / scale / meta) plus a
``vaq.json`` sidecar describing the entropy container that produced them.

There are two ways to serve such a checkpoint, and this config picks between
them per tensor:

* **Packed.**  A rank-2 (ordinary matrix) weight is handed to its layer still
  compressed, as one blob, and :class:`VaqLinearMethod` keeps it that way: the
  streams are the resident weight, and dense values only ever exist inside a
  bounded scratch buffer.  This is what VAQ is for -- it is the difference
  between holding 2.9 GB of attention weights and holding 12 GB of them.
  Rank-3 expert banks are packed too, and :mod:`.vaq_moe` cuts them per expert.
* **Decoded at load.**  Any weight whose layer declines it is expanded back to
  fp16 while it streams off disk, so the model is constructed exactly as an
  unquantized one and every existing kernel path is used unchanged.

Packing is opt-in and only this config can opt in, because only it knows a layer
will be there to receive the result: :func:`request_packed_weights` is what keeps
the weights iterator and :meth:`get_quant_method` from disagreeing, and either
disagreement -- a blob with no taker, or a taker with no blob -- is a load that
dies halfway through.
"""

from __future__ import annotations

import logging
import math
import re
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vaq import (
    FORMAT_TAG,
    SIDECAR_NAME,
    VaqContainer,
    VaqError,
    VaqSpec,
    _receivable,
    has_vaq_row_ops,
    is_vaq_blob,
    packed_tensor_names,
    request_packed_weights,
    unpack_blob,
    validate_sidecar,
)
from vllm.model_executor.layers.vaq_resident import (
    GEMV_MAX_TOKENS,
    VaqResident,
    slice_packed,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods

logger = logging.getLogger(__name__)

# Rows decoded at a time when a large-M batch has to fall back to
# decode-then-GEMM. Bounds the scratch to one tile instead of the whole weight.
DENSE_TILE_ROWS = 512

# ``model.language_model.layers.7.self_attn.q_proj.weight`` and
# ``model.layers.7.self_attn.q_proj.weight`` name the same weight, and MTP's
# ``mtp.layers.0....`` is the same module shape again. Everything a layer can
# recognise about itself is what comes after the layer index, so that is the
# only part worth comparing.
_LAYER_SCOPE = re.compile(r"^.*\blayers\.\d+\.")

# Weights outside any layer -- the top-level hyper-connection mixer -- have no
# layer index to anchor on, so the model root is all that separates the two
# spellings of the same weight. The checkpoint says ``model.language_model.``,
# the model's own ``hf_to_vllm_mapper`` rewrites that to
# ``language_model.model.``, and the prefix a layer is actually constructed
# with is the rewritten one. Either spelling has to compare equal to the other,
# and neither is the interesting part of the name.
_MODEL_ROOT = re.compile(r"^(?:model\.|language_model\.)+")


def _layer_relative(name: str) -> str:
    """``layers.<N>.`` and everything before it, removed."""
    return _LAYER_SCOPE.sub("", name, count=1)


def _weight_rel(name: str) -> str:
    """A checkpoint weight name, layer-relative and without the ``.weight``."""
    rel = _layer_relative(name)
    rel = _MODEL_ROOT.sub("", rel, count=1)
    return rel[: -len(".weight")] if rel.endswith(".weight") else rel


def _owner(name: str) -> str:
    """The module a weight belongs to, relative to its layer.

    ``self_attn.q_proj.weight`` -> ``self_attn``.  Claiming a *merged* module by
    its owner rather than by its own name is what makes it recognisable at all:
    ``qkv_proj`` is assembled from ``q_proj``/``k_proj``/``v_proj`` by the
    model's own mapper, which runs before any quant code sees a tensor, and no
    quant config is going to reproduce that table for every model family.
    """
    return _weight_rel(name).rpartition(".")[0]


# A precut checkpoint stores each expert on its own, as
# ``<block>.experts.<id>.<bank>``. Those entries are rank 2 like any matrix
# weight, but they belong to a ``FusedMoE`` and not to a linear: their owner is
# ``mlp.experts.7``, which is not a module that ever exists. Recognising them is
# what lets the block at ``mlp.experts`` be claimed at all -- without it a precut
# checkpoint claims nothing and the model comes up with randomly initialised
# experts, which produce plausible text.
_EXPERT_NAME = re.compile(r"^(?P<owner>.*\.experts)\.\d+\.[^.]+$")


def _expert_bank_owner(name: str) -> str | None:
    """``mlp.experts.7.gate_proj`` -> ``mlp.experts``; anything else -> ``None``."""
    m = _EXPERT_NAME.match(_weight_rel(name))
    return m.group("owner") if m else None


def _shard_order(shard_id: Any) -> int:
    """Where a checkpoint tensor sits in its merged module's output.

    Shard ids arrive as ``None``, an ``int``, a ``str`` (``"q"``/``"k"``/``"v"``)
    or a ``tuple`` (``in_proj_qkv`` fills three adjacent slots at once), so they
    cannot simply be sorted. The tuple's first element is its position, which is
    all the ordering here needs.
    """
    if shard_id is None:
        return 0
    if isinstance(shard_id, str):
        return {"q": 0, "k": 1, "v": 2}[shard_id]
    if isinstance(shard_id, tuple):
        return int(shard_id[0])
    return int(shard_id)


class VaqWeight:
    """One resident weight of a layer: packed, or dense where packing cannot cut.

    Row-parallel layers get the dense form. A VAQ row is a variable-length bit
    record, so rows slice cleanly and columns do not: ``o_proj`` is sharded along
    ``k``, which would mean re-cutting every row of the code stream individually.
    Decoding once and narrowing is cheaper to be right about, and the result is
    still only ``1/tp`` of the dense weight.
    """

    __slots__ = ("name", "resident", "dense")

    def __init__(
        self,
        name: str,
        resident: VaqResident | None,
        dense: torch.Tensor | None,
    ) -> None:
        self.name = name
        self.resident = resident
        self.dense = dense

    @property
    def k(self) -> int:
        return self.resident.k if self.resident is not None else self.dense.shape[1]

    @property
    def n(self) -> int:
        return self.resident.m if self.resident is not None else self.dense.shape[0]

    def __repr__(self) -> str:
        if self.resident is not None:
            return (
                f"VaqWeight({self.name} packed "
                f"{self.resident.bits_per_param():.3f} b/p)"
            )
        return f"VaqWeight({self.name} dense {tuple(self.dense.shape)})"



class VaqConfig(QuantizationConfig):
    """Checkpoint-level description of a VAQ model.

    The sidecar is authoritative: it carries the spec, the fitted curves and
    thresholds, and a self-hash that is verified before anything is decoded.
    Nothing here is configurable by the user -- the whole point of shipping the
    container in the checkpoint is that the decoder cannot drift from the
    encoder.
    """

    def __init__(
        self,
        *,
        format_tag: str,
        spec_by_container: dict[str, VaqSpec],
        containers: dict[str, VaqContainer],
        tensors: dict[str, dict[str, Any]],
        raw: dict[str, Any],
    ) -> None:
        super().__init__()
        self.format_tag = format_tag
        self.spec_by_container = spec_by_container
        self.containers = containers
        self.tensors = tensors
        self.raw = raw

        # Which weights can be claimed by name, and which modules hold packed
        # weights that no name can reach (the merged ones). Both come from the
        # manifest alone, before any layer exists.
        #
        # Only rank-2 names may claim a *linear*. A rank-3 bank is named
        # `<owner>.gate_up_proj`, so its owner -- `mlp.experts` -- would
        # otherwise join the merged-module claim set, where any merged linear
        # under `mlp` could meet it.
        packed = packed_tensor_names(tensors, ranks=(2,))
        # Per-expert entries (a precut checkpoint) belong to the FusedMoE, not
        # to any linear, so they leave the linear claim set entirely.
        expert_names = {n for n in packed if _expert_bank_owner(n) is not None}
        linear_names = packed - expert_names
        self._packed_names = {_weight_rel(n) for n in linear_names}
        self._packed_owners = {_owner(n) for n in linear_names}
        self._moe_owners = {
            _owner(n) for n in packed_tensor_names(tensors, ranks=(3,))
        }
        self._moe_owners |= {_expert_bank_owner(n) for n in expert_names}
        self.packed = request_packed_weights(bool(packed or self._moe_owners))
        # `self.packed` is the copy that matters. The global above only ever
        # covers the process that got here; a TP worker receives this object by
        # deserialization, which does not run __init__, and reads the attribute
        # instead. The loader passes it to the weights iterator explicitly.
        if (packed or self._moe_owners) and not self.packed:
            logger.info(
                "VAQ: this build has no sm70 row kernels, so every tensor decodes "
                "densely at load; the packed path is unavailable"
            )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "vaq"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        # The checkpoint is dtype-agnostic: levels are fitted to be fp16-exact
        # and the decoder rounds the fp32 product to whatever the model holds,
        # so a bf16 model does not detour through fp16.
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return [SIDECAR_NAME]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> VaqConfig:
        raw, containers = validate_sidecar(config, origin=SIDECAR_NAME)
        spec_by_container = {name: c.spec for name, c in containers.items()}
        return cls(
            format_tag=str(raw["format"]),
            spec_by_container=spec_by_container,
            containers=containers,
            tensors=dict(raw.get("tensors") or {}),
            raw=raw,
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> QuantizationMethods | None:
        # Never claim a checkpoint implicitly.  A VAQ checkpoint is identified
        # by its sidecar, and vLLM only reaches this hook when config.json has
        # a quantization_config block, which the converter deliberately does
        # not write.  Requiring an explicit ``--quantization vaq`` keeps a
        # stray vaq.json from silently changing how an fp16 model loads.
        return None

    # ------------------------------------------------------------------
    # Per-layer dispatch
    # ------------------------------------------------------------------

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        """Give a packed weight's owner :class:`VaqLinearMethod`, or a fused
        expert block :class:`VaqFusedMoEMethod`, and nobody else.

        The test is the layer's own layer-relative name where one exists, and its
        *owner* only for merged modules, because a merged module has no
        checkpoint name to look up: ``qkv_proj`` is built from
        ``q_proj``/``k_proj``/``v_proj`` by the model's mapper, which runs before
        any quant config sees a tensor. Both forms survive the
        ``model.language_model.`` -> ``model.`` prefix change and MTP's second
        copy of the same layer shape without being special-cased.

        Name matching first matters more than it looks: falling back to the owner
        for everything would also claim a plain linear that merely happens to be
        a sibling of a VAQ weight, and shape-only matching is worse still -- this
        checkpoint's router gate is 512x2560, exactly its ``k_proj``.

        A ``FusedMoE`` is matched by its own layer-relative name against the
        owners of the expert banks -- the rank-3 fused ones and, in a precut
        checkpoint, the per-expert rank-2 ones -- which is ``mlp.experts`` for a
        Qwen-style block. It is tested before the linear branch because ``FusedMoE``
        is not a ``LinearBase``, and the two claim sets are disjoint.

        An unclaimed *linear* still has to be given a method: :class:`LinearBase`
        raises rather than defaulting when a quant config declines it, so
        declining has to be an explicit unquantized method, and no linear is ever
        handed ``None``. ``FusedMoE`` and every other layer type do fall back on
        their own, so ``None`` is right for them -- returning a method for a
        non-linear would claim layers this format has nothing to say about.
        """
        if not self.packed:
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None
        rel = _weight_rel(prefix)
        if self._moe_owners and rel in self._moe_owners:
            from vllm.model_executor.layers.fused_moe import FusedMoE
            from vllm.model_executor.layers.quantization.vaq_moe import (
                VaqFusedMoEMethod,
            )

            if isinstance(layer, FusedMoE):
                return VaqFusedMoEMethod(self, layer.moe_config, prefix)
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None
        if not isinstance(layer, LinearBase):
            return None
        if rel in self._packed_names:
            return VaqLinearMethod(self, prefix)
        if isinstance(layer, (MergedColumnParallelLinear, QKVParallelLinear)):
            owner = rel.rpartition(".")[0]
            if owner in self._packed_owners:
                return VaqLinearMethod(self, prefix)
        return UnquantizedLinearMethod()

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def maybe_update_config(self, model: str, hf_config: Any = None) -> None:
        if self.format_tag != FORMAT_TAG:
            raise ValueError(
                f"{SIDECAR_NAME}: unsupported VAQ format {self.format_tag!r}; "
                f"this build understands {FORMAT_TAG!r}."
            )
        tensors = self.tensors
        if tensors:
            n_pack = len(packed_tensor_names(tensors))
            logger.info(
                "VAQ checkpoint: %d tensors across %d containers (%s); %d packed, "
                "%d decoded at load (row kernels: %s)",
                len(tensors),
                len(self.containers),
                ", ".join(
                    f"{name} {spec}" for name, spec in self.spec_by_container.items()
                ),
                n_pack if self.packed else 0,
                len(tensors) - (n_pack if self.packed else 0),
                "yes" if has_vaq_row_ops() else "absent",
            )

    def describe_rates(self) -> dict[str, str]:
        """Human-readable spec per container, for logs and tests.

        The b/p identity itself is a constant formula on :class:`VaqSpec` and is
        identical for every container, so repeating it per container says
        nothing; the spec string carries the parts that differ.
        """
        return {name: str(spec) for name, spec in self.spec_by_container.items()}

    def assert_kv_cache_unsupported(self, kv_cache_dtype: str) -> None:
        if is_quantized_kv_cache(kv_cache_dtype):
            raise NotImplementedError(
                "VAQ does not quantize the KV cache; use --kv-cache-dtype auto."
            )

    # ------------------------------------------------------------------
    # Device footprint
    # ------------------------------------------------------------------

    #: A packed resident is the three bit streams (whose exact bit count the
    #: sidecar records as ``bits``), the ``vaq_meta`` stream that
    #: :class:`~vllm.model_executor.layers.vaq.VaqPayload` fixes at five bytes,
    #: and the int64 row-offset table beside them -- one entry per row plus a
    #: final end offset, so that a row's width is a subtraction.
    _RESIDENT_META_BYTES = 5
    _ROW_OFFSET_BYTES = 8

    def _resident_bytes_from_record(
        self, info: dict[str, Any], shape: list[int]
    ) -> int:
        """Device bytes a packed resident occupies, from its manifest record.

        ``bits`` is exact -- it was checked against the shard headers of every
        entry of a real checkpoint with no disagreement, and against a built
        :class:`~vllm.model_executor.layers.vaq_resident.VaqResident` in the
        test below -- but a record without one is not a reason to give up:
        ``bp`` times the parameter count reproduces it to the bit, and a record
        with neither is charged the dense fp16 size, which is the safe
        direction for a memory floor.
        """
        params = math.prod(shape)
        bits = info.get("bits")
        if bits is None:
            bp = info.get("bp")
            if bp is None:
                return params * 2
            bits = params * float(bp)
        return (
            math.ceil(float(bits) / 8)
            + self._RESIDENT_META_BYTES
            + self._ROW_OFFSET_BYTES * (shape[0] + 1)
        )

    def pending_device_weight_bytes(self) -> int:
        """Device bytes this checkpoint's weights will hold that no layer holds yet.

        The Qwen4Exp n-gram table chooses how to split itself between device and
        pinned host memory while layer 0 is still loading, by measuring a card
        that has almost nothing on it. On this model that measurement was short
        by the whole MoE stack: 15.6 GiB of experts per rank arrived after the
        table had already claimed 11.9 GiB of a 28.6 GiB budget, and the boot
        died at layer 34.

        The manifest answers the question without waiting for the layers. Every
        entry carries its shape and its exact packed bit count, so the resident
        size follows from it. Two adjustments make it a per-rank number:

        * Expert banks -- a rank-3 fused bank, or a per-expert rank-2 entry in a
          precut checkpoint -- are divided by the expert-parallel size, because
          each rank holds a subset of the experts in full.
        * Everything else is charged at full size. A linear's weight shrinks by
          the tensor-parallel size only if the layer splits it, and whether it
          does is a property of the module, not of the manifest: ``o_proj`` is
          row-parallel and holds the dense form at ``1/tp``, ``q_proj`` is
          column-parallel and holds a packed row band, and a router gate is
          replicated whole. The manifest cannot tell them apart, and a floor
          that is too high only makes another allocation cautious.

        Tensors that decode at load are charged their dense fp16 size, which is
        what they become.
        """
        cached = getattr(self, "_pending_bytes", None)
        if cached is not None:
            return cached
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is None or not self.tensors:
            return 0
        par = cfg.parallel_config
        # Mirrors FusedMoEParallelConfig.make: expert parallelism flattens
        # tensor, data and prefill-context parallelism into one expert group.
        flat_tp = (
            int(par.tensor_parallel_size)
            * int(par.data_parallel_size)
            * int(par.prefill_context_parallel_size)
        )
        ep = flat_tp if (par.enable_expert_parallel and flat_tp > 1) else 1

        total = 0
        for name, info in self.tensors.items():
            if not isinstance(info, dict):
                continue
            shape = [int(d) for d in info.get("shape") or ()]
            if not shape:
                continue
            rank = len(shape)
            if self.packed and rank in (2, 3) and _receivable(name):
                nbytes = self._resident_bytes_from_record(info, shape)
            else:
                nbytes = math.prod(shape) * 2
            if rank == 3 or _expert_bank_owner(name) is not None:
                nbytes //= ep
            total += nbytes

        logger.info(
            "VAQ: %.2f GiB of this checkpoint's weights will sit in device "
            "memory per rank (ep_size %d); layers built before the weights "
            "load use this so they do not claim memory that is already spoken "
            "for",
            total / 2**30,
            ep,
        )
        self._pending_bytes = total
        return total


class VaqLinearMethod(LinearMethodBase):
    """A linear layer whose weight stays compressed in VRAM.

    The whole design turns on one constraint: ``process_weights_after_loading``
    runs once for the *entire model*, after every weight has been read.  So a
    layer cannot allocate the dense weight and shrink it later -- all 48 layers
    would be dense simultaneously, which is the memory the format exists to
    save.  The parameter created here is therefore a zero-element placeholder,
    the real weight arrives as a blob stashed on the layer, and the only dense
    tensor that ever exists is one tile inside :meth:`apply`.

    Merged modules keep a *list* of residents rather than one concatenated
    weight.  Concatenating packed streams is not a byte-level append: the scale
    stream is ``Q`` bits per block of ``S`` items, so a tensor whose row is not a
    whole number of blocks (``input_mix_weight_up``, 320 columns at ``S=64``)
    leaves its neighbours' scale bits straddling the join.  Keeping the shards
    apart needs no new primitive, costs one extra kernel launch per merged
    layer, and makes tensor-parallel sharding a per-shard row slice.
    """

    def __init__(self, config: VaqConfig, prefix: str) -> None:
        self.quant_config = config
        self.prefix = prefix

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = torch.nn.Parameter(
            torch.empty(0, dtype=torch.uint8), requires_grad=False
        )
        layer.register_parameter("weight", weight)

        layer._vaq_out_dtype = params_dtype
        layer._vaq_weights: tuple[VaqWeight, ...] = ()
        layer._vaq_blobs: dict[Any, torch.Tensor] | None = {}

        # Replacing the layer's own loader, rather than registering this method
        # as v2-capable, is the only interception point that covers every shape
        # a shard id can take. The v1 path narrows ``param.data`` and asserts on
        # the shape before any parameter override could run, and
        # ReplicatedLinear has no v2 loader at all.
        extra_weight_attrs.pop("weight_loader", None)
        set_weight_attrs(weight, extra_weight_attrs)
        weight.weight_loader = self._make_weight_loader(layer)

    def _make_weight_loader(self, layer: torch.nn.Module) -> Any:
        """Take blobs off the stream. Anything else is a claim that went wrong.

        There is no dense fallback here on purpose. The placeholder parameter has
        no shape to fill, so quietly delegating would either corrupt a merged
        layer's offsets or leave a layer with no weight at all; naming the layer
        and stopping is worth more than either.
        """

        def weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: Any = None,
        ) -> None:
            if is_vaq_blob(loaded_weight):
                if layer._vaq_blobs is None:
                    raise VaqError(
                        f"{self.prefix}: a dense weight arrived after a packed one; "
                        f"a merged module cannot hold both"
                    )
                layer._vaq_blobs[loaded_shard_id] = loaded_weight
                return
            raise VaqError(
                f"{self.prefix}: claimed as a VAQ weight but the checkpoint offered "
                f"a dense {tuple(loaded_weight.shape)} tensor for shard "
                f"{loaded_shard_id!r}. The claim is made on the layer's "
                f"layer-relative name, or on its owner if it is a merged module; "
                f"one of those is matching something it should not."
            )

        return weight_loader

    # ------------------------------------------------------------------
    # post-load
    # ------------------------------------------------------------------

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        blobs = layer._vaq_blobs
        layer._vaq_blobs = None
        if not blobs:
            raise VaqError(
                f"{self.prefix}: claimed as a VAQ layer but no packed weight ever "
                f"reached it. Either the model renamed it away from the manifest, "
                f"or the checkpoint's {SIDECAR_NAME} lists a weight this build of "
                f"the model does not create."
            )

        device = layer.weight.device
        pairs: list[tuple[int, VaqWeight]] = []
        for sid in blobs:
            pairs.extend(self._build(layer, blobs[sid], sid, device))
        # Ordered by merged slot, not by the order blobs arrived. A tensor that
        # fills several slots expands into one weight per slot, and the layer
        # concatenates this rank's shards in slot order -- [q, k, v, z] here -- so
        # the order is part of the answer and cannot be left to dict iteration.
        pairs.sort(key=lambda p: p[0])
        weights = [w for _, w in pairs]
        layer._vaq_weights = tuple(weights)

        _check_partition_sizes(self.prefix, layer, weights)

        packed = sum(w.resident.resident_bytes() for w in weights if w.resident is not None)
        dense = sum(
            w.dense.numel() * w.dense.element_size()
            for w in weights
            if w.dense is not None
        )
        logger.debug(
            "VAQ %s: %d weight(s), %d packed bytes, %d dense bytes",
            self.prefix,
            len(weights),
            packed,
            dense,
        )

    def _build(
        self, layer: torch.nn.Module, blob: torch.Tensor, shard_id: Any, device: Any
    ) -> list[tuple[int, VaqWeight]]:
        name, container_name, shape, payload = unpack_blob(blob)
        container = self.quant_config.containers.get(container_name)
        if container is None:
            raise VaqError(
                f"{name}: blob names container {container_name!r}, which "
                f"{SIDECAR_NAME} does not define"
            )
        if len(shape) != 2:
            raise VaqError(f"{name}: a linear weight is rank 2, got rank {len(shape)}")
        m, k = shape

        blocks = _merged_blocks(layer, name, shard_id, m)
        if blocks is None:
            w = self._build_rows(layer, name, container, payload, m, k, shard_id, device)
            return [(_shard_order(shard_id), w)]

        out: list[tuple[int, VaqWeight]] = []
        off = 0
        for idx, rows in blocks:
            sub = (
                payload
                if (off, rows) == (0, m)
                else slice_packed(payload, container.spec, m, k, off, off + rows)
            )
            out.append(
                (idx, self._build_rows(
                    layer, f"{name}#b{idx}", container, sub, rows, k, idx, device))
            )
            off += rows
        return out

    def _build_rows(
        self,
        layer: torch.nn.Module,
        name: str,
        container: Any,
        payload: torch.Tensor,
        m: int,
        k: int,
        shard_id: Any,
        device: Any,
    ) -> VaqWeight:
        """One output block's rows, sharded the way the layer shards them."""
        r0, r1 = _row_shard(layer, m, shard_id)
        k0, k1 = _col_shard(layer, k)
        label = f"{self.prefix}[{name}]"

        if (k0, k1) != (0, k):
            # Row-parallel: the column slice has to be taken dense. See VaqWeight.
            whole = VaqResident(label, payload.to(device), container, (m, k))
            dense = whole.decode_rows(r0, r1, torch.float16)[:, k0:k1].contiguous()
            return VaqWeight(label, None, dense)

        if (r0, r1) != (0, m):
            payload = slice_packed(payload, container.spec, m, k, r0, r1)
        resident = VaqResident(
            label, payload.to(device), container, (r1 - r0, k)
        )
        return VaqWeight(label, resident, None)

    # ------------------------------------------------------------------
    # compute
    # ------------------------------------------------------------------

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weights: tuple[VaqWeight, ...] = layer._vaq_weights
        if not weights:
            raise VaqError(
                f"{self.prefix}: applied before process_weights_after_loading ran"
            )

        out_dtype = layer._vaq_out_dtype
        leading = x.shape[:-1]
        act = x.reshape(-1, weights[0].k)
        if not act.is_contiguous():
            act = act.contiguous()

        parts = [_apply_weight(w, act, out_dtype) for w in weights]
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if bias is not None:
            out = out + bias
        if len(leading) != 1:
            out = out.view(*leading, out.shape[-1])
        return out


def _merged_blocks(
    layer: torch.nn.Module, name: str, shard_id: Any, m: int
) -> list[tuple[int, int]] | None:
    """Per-block row counts when one checkpoint tensor fills several merged slots.

    A ``MergedColumnParallelLinear`` divides *each* of its output blocks by
    ``tp_size`` on its own (``linear.py:743``), so a rank owns a union of disjoint
    bands. :func:`_row_shard` returns one contiguous band, which is the right
    answer exactly when the checkpoint tensor is one whole block -- and the wrong
    answer when it is not.

    This is not hypothetical. ``qwen4_exp/nvidia/model.py:419`` builds the gated
    delta net with ``gqa_interleaved_layout=False``, so ``in_proj_qkvz`` gets four
    independent output sizes ``[key_dim, key_dim, value_dim, value_dim]`` =
    ``[2048, 2048, 6144, 6144]``, while the checkpoint's ``in_proj_qkv`` is a
    single 10240-row tensor spanning the first three. At tp=4 the layer wants rows
    ``[0:512] + [2048:2560] + [4096:5632]``; a contiguous ``10240/4`` band hands
    rank 0 rows ``[0:2560]`` -- all of q and the first half of k. Every rank gets
    the right *number* of rows and the wrong *rows*, which is why a check that
    compares totals cannot see it and a coherent model cannot be blamed on shapes.

    Returns None when the tensor is one block, which is the common case and the
    one ``_row_shard`` already answers correctly. Raises rather than returning None
    for a multi-block tensor it cannot express: falling through would reproduce the
    bug silently, and a wrong number is worse than a refused boot.
    """
    if not isinstance(shard_id, tuple) or len(shard_id) < 2:
        return None
    sizes = getattr(layer, "output_sizes", None)
    if not sizes:
        raise VaqError(
            f"{name}: checkpoint tensor fills merged slots {list(shard_id)} of a "
            f"{type(layer).__name__}, which publishes no output_sizes. VAQ cannot "
            f"shard a multi-slot tensor without knowing the slot boundaries."
        )
    if not isinstance(layer, ColumnParallelLinear):
        raise VaqError(
            f"{name}: multi-slot tensor on a {type(layer).__name__}; VAQ splits "
            f"merged blocks along the output dim only"
        )
    tp = int(getattr(layer, "tp_size", 1))
    idx = [int(i) for i in shard_id]
    if any(i < 0 or i >= len(sizes) for i in idx):
        raise VaqError(
            f"{name}: slots {idx} out of range for output_sizes {list(sizes)}"
        )
    if idx != list(range(idx[0], idx[0] + len(idx))):
        raise VaqError(
            f"{name}: slots {idx} are not contiguous, so no ordering of per-block "
            f"weights reproduces the layer's concatenation"
        )
    rows = [int(sizes[i]) for i in idx]
    if sum(rows) != m:
        raise VaqError(
            f"{name}: {m} rows do not cover slots {idx} of output_sizes "
            f"{list(sizes)}, which sum to {sum(rows)}"
        )
    if tp > 1 and any(r % tp for r in rows):
        raise VaqError(
            f"{name}: block sizes {rows} do not split across {tp} ranks by whole "
            f"rows; VAQ shards each merged block independently"
        )
    return list(zip(idx, rows))


def _row_shard(layer: torch.nn.Module, m: int, shard_id: Any = None) -> tuple[int, int]:
    """Rows of a checkpoint tensor this rank owns.

    Only a column-parallel module splits the output dim, so only one gets a band.
    ``tp_size`` cannot be the test: :class:`LinearBase` sets it on every linear,
    ``ReplicatedLinear`` included, so a replicated weight would otherwise be cut
    to ``1/tp`` of its rows while the layer still expects all of them.

    A ``QKVParallelLinear`` with fewer KV heads than ranks *replicates* them: a
    rank owns one whole head and ``num_kv_head_replicas`` ranks share it. Dividing
    those rows by ``tp`` instead hands the layer a fragment of a head, which is
    not merely the wrong size -- it is a different head per rank.
    """
    if not isinstance(layer, ColumnParallelLinear):
        return 0, m
    tp = int(getattr(layer, "tp_size", 1))
    if tp <= 1:
        return 0, m
    rank = int(getattr(layer, "tp_rank", 0))
    if isinstance(layer, QKVParallelLinear) and shard_id in ("k", "v"):
        per = int(layer.num_kv_heads) * int(
            layer.head_size if shard_id == "k" else layer.v_head_size
        )
        rank //= int(getattr(layer, "num_kv_head_replicas", 1))
        return rank * per, (rank + 1) * per
    per = m // tp
    if m % tp:
        raise VaqError(
            f"{m} packed rows do not split across {tp} ranks; VAQ shards a "
            f"column-parallel weight by whole rows"
        )
    return rank * per, (rank + 1) * per


def _col_shard(layer: torch.nn.Module, k: int) -> tuple[int, int]:
    """The reduction columns this rank owns: everything, unless row-parallel."""
    if not isinstance(layer, RowParallelLinear):
        return 0, k
    tp = int(getattr(layer, "tp_size", 1))
    if tp <= 1:
        return 0, k
    if k % tp:
        raise VaqError(
            f"{k} packed columns do not split across {tp} ranks"
        )
    rank = int(getattr(layer, "tp_rank", 0))
    per = k // tp
    return rank * per, (rank + 1) * per


def _check_partition_sizes(
    prefix: str, layer: torch.nn.Module, weights: list[VaqWeight]
) -> None:
    """Insist the rows we took are the rows the layer allocated room for.

    Every parallel linear publishes how many output rows this rank holds, so a
    sharding rule that disagrees with the layer is detectable here rather than at
    the first forward, where it surfaces as a ``split_with_sizes`` complaint from
    whichever module happens to consume the output. Only checked when the shard
    counts line up: a merged layer that claims some of its shards would otherwise
    trip this for the wrong reason.
    """
    declared = getattr(layer, "output_partition_sizes", None)
    if declared is None or len(declared) != len(weights):
        return
    # Per shard, not in total. Totals are the reason this check existed for eleven
    # windows without ever firing on the fault it was written to catch: a rank
    # handed the wrong 2560 rows of a merged tensor still has 2560 rows, and the
    # sum agrees with the layer exactly. Only the per-block comparison can tell a
    # correct partition from a differently-shaped wrong one.
    for w, d in zip(weights, declared):
        if int(w.n) != int(d):
            want = sum(int(n) for n in declared)
            got = sum(int(x.n) for x in weights)
            raise VaqError(
                f"{prefix}: a shard holds {w.n} output rows but the layer holds "
                f"{d} there ({list(declared)} per shard, {got} total against the "
                f"layer's {want}, {int(layer.tp_size)} ranks). VAQ is sharding "
                f"this weight differently than the layer does."
            )


def _apply_weight(w: VaqWeight, act: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``act @ W.T`` for one resident weight.

    Below ``GEMV_MAX_TOKENS`` the fused kernel reads the codes directly, which is
    the entire payoff: no dense weight is ever written. Above it the weight is
    decoded once and used once, in row tiles so the scratch stays one tile, and
    that is simply the honest cost of not having a fused GEMM yet -- a prefill
    pays roughly the decode traffic for the weight instead of the dense traffic.
    """
    if w.resident is not None and act.dtype == torch.float16:
        if act.shape[0] <= GEMV_MAX_TOKENS:
            got = w.resident.gemv(act)
            if got is not None:
                return got.to(out_dtype)
        return _decode_and_mm(w.resident, act, out_dtype)
    return act.to(w.dense.dtype) @ w.dense.t()


def _decode_and_mm(
    resident: VaqResident, act: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    m_tokens, _ = act.shape
    out = torch.empty(
        (m_tokens, resident.m), dtype=out_dtype, device=act.device
    )
    for a in range(0, resident.m, DENSE_TILE_ROWS):
        b = min(a + DENSE_TILE_ROWS, resident.m)
        tile = resident.decode_rows(a, b, out_dtype)
        out[:, a:b] = act.to(out_dtype) @ tile.t()
    return out
