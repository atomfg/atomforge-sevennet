from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import structures
from atomforge_testing import (
    ModelEnvironmentContract,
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

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def sevennet_spec_factory(model_cls):
    return model_cls(model="7net-0", modal=None)


class TestSevenNetManifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=sevennet_manifest,
        entry_point_name="sevennet",
        entry_point_package="atomforge-sevennet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=(
            "atomforge_sevennet.manifest:sevennet_manifest"
        ),
        model_spec_factory=sevennet_spec_factory,
        runtime_structure=structures.periodic_bulk(),
        runtime_exec_resources=RUNTIME_RESOURCES,
    )
