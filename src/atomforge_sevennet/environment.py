from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

requirements = ("ase", "sevenn", "torch")

SevenNetEnvironmentFactory = environment_factory_from_callable(
    lambda spec: EnvironmentSpec(
        name=spec.kind,
        python=">=3.12",
        requirements=requirements,
    ),
    DependencySummary(base_requirements=requirements, python=">=3.12"),
)
