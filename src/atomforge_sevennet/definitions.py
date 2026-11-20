from atomforge_core.model.metadata import ModelMetadata, Reference
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "sevennet"

SevenNetSupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

SevenNetResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

SevenNetMetadata = ModelMetadata(
    id=model_kind,
    name="SevenNet",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/MDIL-SNU/SevenNet",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://sevennet.readthedocs.io/en/latest/",
            kind="docs",
        ),
        Reference(
            label="Paper",
            url="https://doi.org/10.1021/acs.jctc.4c00190",
            kind="paper",
        ),
    ),
)
