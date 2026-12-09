from typing import Annotated, Literal

from atomforge_core.model.spec import ModelSpec, Variant
from pydantic import Field, model_validator

from atomforge_sevennet.definitions import CHECKPOINTS, model_kind

SevenNetPretrainedModel = Literal[
    "7net-omni",
    "7net-omni-i8",
    "7net-omni-i12",
    "7net-mf-ompa",
    "7net-mf-0",
    "7net-omat",
    "7net-l3i5",
    "7net-0",
    "7net-0_22may2024",
]

# Every modal of the multi-modal models, as sevenn names them.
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
    "PBE",
    "R2SCAN",
]


class SevenNet(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["sevennet"] = model_kind
    model: Annotated[SevenNetPretrainedModel, Variant] = Field(
        default="7net-0",
        description="SevenNet pretrained model, by sevenn's name.",
    )
    modal: Annotated[SevenNetModal | None, Variant] = Field(
        default=None,
        description=(
            "The modal (fidelity) of a multi-modal model, which sets the "
            "level of theory; required for those models and refused by the "
            "others."
        ),
    )

    @model_validator(mode="after")
    def validate_modal(self):
        modals = CHECKPOINTS[self.model].modals
        if modals and self.modal is None:
            raise ValueError(
                f"{self.model} requires a modal, one of: {', '.join(modals)}"
            )
        if modals and self.modal not in modals:
            raise ValueError(
                f"{self.model} has no modal {self.modal!r}; it has: {', '.join(modals)}"
            )
        if not modals and self.modal is not None:
            raise ValueError(f"{self.model} does not accept a modal value")
        return self
