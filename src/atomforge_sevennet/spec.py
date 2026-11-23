from typing import Annotated, Literal

from atomforge_core.model.spec import ModelSpec, Variant
from pydantic import Field, model_validator

from atomforge_sevennet.definitions import model_kind

SevenNetPretrainedModel = Literal[
    "7net-omni",
    "7net-mf-ompa",
    "7net-omat",
    "7net-l3i5",
    "7net-0",
]

SevenNetModal = Literal[
    "mpa",
    "omat24",
    "matpes_pbe",
    "matpes_r2scan",
    "mp_r2scan",
    "oc20",
    "oc22",
    "odac23",
    "omol25_low",
    "omol25_high",
    "spice",
    "qcml",
    "pet_mad",
]

_MULTI_MODAL_MODELS = frozenset({"7net-omni", "7net-mf-ompa"})
_MF_OMPA_MODALS = frozenset({"mpa", "omat24"})


class SevenNet(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["sevennet"] = model_kind
    model: Annotated[SevenNetPretrainedModel, Variant] = Field(
        default="7net-0",
        description="SevenNet pretrained model keyword.",
    )
    modal: Annotated[SevenNetModal | None, Variant] = Field(
        default=None,
        description="SevenNet task/fidelity for multi-modal pretrained models.",
    )

    @model_validator(mode="after")
    def validate_modal(self):
        if self.model in _MULTI_MODAL_MODELS and self.modal is None:
            raise ValueError(f"{self.model} requires a modal value")

        if self.model == "7net-mf-ompa" and self.modal not in _MF_OMPA_MODALS:
            raise ValueError("7net-mf-ompa modal must be 'mpa' or 'omat24'")

        if self.model not in _MULTI_MODAL_MODELS and self.modal is not None:
            raise ValueError(f"{self.model} does not accept a modal value")

        return self
