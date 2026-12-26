# SPDX-License-Identifier: Apache-6.0
"""VAQ (Variable Adaptive Quantization) checkpoint support.

VAQ is a *container* format rather than a compute format.  A VAQ checkpoint
stores each weight as four byte streams (codes / index / scale / meta) plus a
``vaq.json`` sidecar describing the entropy container that produced them.  The
weights are decoded back to fp16 while they stream off disk, so the model is
constructed exactly as an unquantized fp16 model and every existing kernel
path is used unchanged.

That means this config is deliberately inert: :meth:`VaqConfig.get_quant_method`
returns ``None`` for every layer type, and the real work happens in
:func:`vllm.model_executor.layers.vaq.wrap_weights_iterator`, which the default
loader installs when it sees a ``vaq.json`` next to the shards.

Keeping the config around is still worth it -- it is what makes
``--quantization vaq`` a valid choice, what rejects pre-SM70 GPUs up front, and
what fails fast on a corrupt or mismatched sidecar instead of mid-load.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vaq import (
    FORMAT_TAG,
    SIDECAR_NAME,
    VaqContainer,
    VaqSpec,
    validate_sidecar,
)
from vllm.utils.torch_utils import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods

logger = logging.getLogger(__name__)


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
        """VAQ has no per-layer method -- weights are decoded during loading.

        Returning ``None`` makes every layer fall back to its unquantized
        method, which is exactly right: by the time ``load_weights`` runs, the
        tensors it receives are already fp16.
        """
        return None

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
            logger.info(
                "VAQ checkpoint: %d tensors across %d containers (%s)",
                len(tensors),
                len(self.containers),
                ", ".join(
                    f"{name} {spec}" for name, spec in self.spec_by_container.items()
                ),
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
