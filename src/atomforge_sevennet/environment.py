from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

tested_requirements = ("sevenn==0.13.0", "torch==2.14.0", "ase==3.29.0")
latest_requirements = ("sevenn>=0.13.0", "torch>=2.14.0", "ase>=3.29.0")
# The latest profile stops below 3.15: sevenn needs matscipy, whose wheels
# (1.3.1) stop at CPython 3.14, and its sdist needs a C compiler.
TESTED_PYTHON = "==3.12.*"
LATEST_PYTHON = ">=3.12,<3.15"
environment_profiles = {
    "tested": EnvironmentSpec(
        name="sevennet", python=TESTED_PYTHON, requirements=tested_requirements
    ),
    "latest": EnvironmentSpec(
        name="sevennet", python=LATEST_PYTHON, requirements=latest_requirements
    ),
}

SevenNetEnvironmentFactory = environment_factory_from_callable(
    lambda spec: environment_profiles[spec.environment_profile],
    DependencySummary(
        possible_requirements=tested_requirements + latest_requirements,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    ),
)
