"""atomforge's SevenNet against sevenn's own, computed outside atomforge by
sevennet_values.py: the checkpoints the plugin loads, their modals and
elements, and the numbers of a few variants.

    uv run pytest tests/test_values.py
    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.elements import KNOWN_SYMBOLS, symbol
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_sevennet.definitions import (
    CHECKPOINTS,
    checkpoint_source,
    sevennet_variant_info,
)
from atomforge_sevennet.spec import SevenNet, SevenNetPretrainedModel

VALUES = json.loads((Path(__file__).parent / "sevennet_values.json").read_text())
RECORDED = VALUES["checkpoints"]

# Same checkpoint, same float32 model: what remains is summation order
# between runs and machines. Energies also get a relative tolerance: the
# omol25 heads' absolute energies reach -5e5 eV, where one float32 step is
# 0.06 eV (x86 CI differed from the arm64 recording by one such step).
TOLERANCES = {
    "energy_per_atom": 1e-5,
    "energy_relative": 1e-6,
    "forces": 1e-4,
    "stress": 1e-6,
    "sum_relative": 1e-6,
}


# The checkpoints


def test_the_recorded_checkpoints_are_the_models_the_spec_offers():
    assert set(RECORDED) == set(SevenNetPretrainedModel.__args__) == set(CHECKPOINTS)


@pytest.mark.parametrize("model", SevenNetPretrainedModel.__args__)
def test_the_plugin_pins_the_checkpoint_sevenn_loads(model):
    checkpoint, recorded = CHECKPOINTS[model], RECORDED[model]

    assert checkpoint.file == recorded["file"]
    assert checkpoint.sha256 == recorded["sha256"]
    assert checkpoint_source(model).startswith(recorded["source"].split(" ")[0]) or (
        checkpoint.url is None and recorded["source"].startswith("bundled")
    )
    if checkpoint.url is not None:
        assert checkpoint.url == recorded["source"]


@pytest.mark.parametrize("model", SevenNetPretrainedModel.__args__)
def test_the_plugin_offers_the_modals_of_each_checkpoint(model):
    assert sorted(CHECKPOINTS[model].modals) == RECORDED[model]["modals"]


@pytest.mark.parametrize(
    "spec", SevenNet.variants(), ids=lambda spec: spec.variant_name
)
def test_each_variant_declares_the_elements_of_its_checkpoint(spec):
    # sevenn's type map of the multi-modal models also has 0, which is no
    # element.
    numbers = [z for z in RECORDED[spec.model]["atomic_numbers"] if z > 0]
    elements = sevennet_variant_info(spec).elements

    assert elements == frozenset(symbol(z) for z in numbers)
    assert elements <= KNOWN_SYMBOLS


def test_every_modal_of_every_model_is_a_variant():
    variants = {(spec.model, spec.modal) for spec in SevenNet.variants()}
    expected = {
        (model, modal)
        for model, checkpoint in CHECKPOINTS.items()
        for modal in (checkpoint.modals or (None,))
    }
    assert variants == expected


def test_a_modal_the_model_does_not_have_is_refused():
    with pytest.raises(ValueError, match="has no modal"):
        SevenNet(model="7net-mf-ompa", modal="spice")
    with pytest.raises(ValueError, match="requires a modal"):
        SevenNet(model="7net-omni")
    with pytest.raises(ValueError, match="does not accept a modal"):
        SevenNet(model="7net-0", modal="mpa")


# The numbers


def cpu() -> ExecutionResources:
    return ExecutionResources(accelerator="cpu", precision="f32", strict=True)


def single_point(backend, spec: SevenNet, structure_name: str):
    from atomforge_builtins.task.single_point import SinglePoint

    structure = StructureData(**VALUES["structures"][structure_name])
    properties = {Property.ENERGY, Property.FORCES, Property.ENERGIES}
    if all(structure.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=cpu())


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def assert_close(result, expected):
    n_atoms = len(result.forces)
    assert abs(result.energy - expected["energy"]) <= max(
        TOLERANCES["energy_per_atom"] * n_atoms,
        TOLERANCES["energy_relative"] * abs(expected["energy"]),
    )
    np.testing.assert_allclose(
        result.forces, expected["forces"], rtol=0, atol=TOLERANCES["forces"]
    )
    np.testing.assert_allclose(
        result.energies,
        expected["energies"],
        rtol=TOLERANCES["energy_relative"],
        atol=TOLERANCES["energy_per_atom"],
    )
    scale = sum(abs(e) for e in result.energies)
    assert abs(sum(result.energies) - result.energy) <= (
        TOLERANCES["sum_relative"] * scale
    )
    if "stress" in expected:
        np.testing.assert_allclose(
            voigt(result.stress), expected["stress"], rtol=0, atol=TOLERANCES["stress"]
        )


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
@pytest.mark.parametrize("variant", list(VALUES["values"]))
def test_matches_sevenn(atomforge_backend, variant, structure):
    entry = VALUES["values"][variant]
    spec = SevenNet(model=entry["model"], modal=entry["modal"])
    result = single_point(atomforge_backend, spec, structure)
    assert_close(result, entry["float32"][structure])


# Inputs the model cannot take


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", ["H2O", "Cu111-slab"])
def test_stress_of_a_structure_not_periodic_in_all_directions_is_refused(
    atomforge_backend, structure
):
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(
        structure=StructureData(**VALUES["structures"][structure]),
        properties=frozenset({Property.STRESS}),
    )
    with pytest.raises(Exception, match="periodic"):
        atomforge_backend.execute(task, model=SevenNet(), exec_resources=cpu())


@pytest.mark.atomforge_runtime
def test_an_element_outside_the_checkpoint_is_refused(atomforge_backend):
    from atomforge_builtins.task.single_point import SinglePoint

    covered = set(RECORDED["7net-0"]["atomic_numbers"])
    outside = next(z for z in range(1, 119) if z not in covered)
    structure = StructureData(
        numbers=[outside, 1],
        positions=[[0, 0, 0], [0, 0, 1.6]],
        cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]],
        pbc=[True, True, True],
    )
    task = SinglePoint(structure=structure, properties=frozenset({Property.ENERGY}))
    # The worker checks the declared elements before compute and reports an
    # incompatibility.
    with pytest.raises(Exception, match="not supported"):
        atomforge_backend.execute(task, model=SevenNet(), exec_resources=cpu())
