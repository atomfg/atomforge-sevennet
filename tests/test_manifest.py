from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import structures
from atomforge_testing import (
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelManifestCase,
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelRegistryContract,
    ModelSinglePointRuntimeContract,
    ModelSpecContract,
)

PLUGIN_SRC = Path(__file__).resolve().parents[1] / "src"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from atomforge_sevennet.manifest import sevennet_manifest  # noqa: E402
from atomforge_sevennet.spec import SevenNet  # noqa: E402

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def sevennet_spec_factory(model_cls):
    return model_cls(model="7net-0", modal=None)


class TestSevenNetManifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=sevennet_manifest,
        entry_point_name="sevennet",
        entry_point_package="atomforge-sevennet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_sevennet.manifest:sevennet_manifest"),
        model_spec_factory=sevennet_spec_factory,
        runtime_structure=structures.periodic_bulk(),
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def sevennet_latest_spec_factory(model_cls):
    return model_cls(model="7net-0", modal=None, environment_profile="latest")


class TestSevenNetLatestProfile(
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=sevennet_manifest,
        entry_point_name="sevennet",
        entry_point_package="atomforge-sevennet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_sevennet.manifest:sevennet_manifest",
        model_spec_factory=sevennet_latest_spec_factory,
        runtime_structure=structures.periodic_bulk(),
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def test_sevennet_profile_constraints():
    factory = sevennet_manifest.environment_factory_cls.load_symbol()()

    tested = factory(SevenNet(environment_profile="tested"))
    latest = factory(SevenNet(environment_profile="latest"))

    assert tested.python == "==3.12.*"
    assert frozenset(tested.requirements) == frozenset(
        ("sevenn==0.13.0", "torch==2.14.0", "ase==3.29.0")
    )
    assert latest.python == ">=3.12"
    assert frozenset(latest.requirements) == frozenset(
        ("sevenn>=0.13.0", "torch>=2.14.0", "ase>=3.29.0")
    )
