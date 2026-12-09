from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_sevennet.checkpoints import checkpoint_path
from atomforge_sevennet.resource_resolution import get_device
from atomforge_sevennet.spec import SevenNet


class SevenNetExecutor(ModelExecutor[SevenNet]):
    def __init__(self, spec: SevenNet, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from sevenn.calculator import SevenNetCalculator

        # The pinned checkpoint file, checked against its sha256, rather than
        # sevenn's name for it: under the latest profile a newer sevenn could
        # map the name to another file.
        self._calc = SevenNetCalculator(
            model=str(checkpoint_path(spec.model)),
            modal=spec.modal,
            device=get_device(resolved_resources),
        )

    def convert_structure(self, structure: StructureData):
        from ase import Atoms

        return Atoms(**structure.to_ase_dict())

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        # sevenn divides the virial by the cell volume whatever the boundary
        # conditions, so a molecule or slab gets a stress that means nothing.
        if Property.STRESS in properties and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )

        atoms = self.convert_structure(structure)
        atoms.calc = self._calc

        # SevenNetCalculator computes everything in one pass and caches it for
        # the atoms. ModelResult holds float64 arrays whatever dtype the model
        # ran in (float32); np.array copies, so the result owns its memory.
        energy = forces = stress = energies = None
        if Property.ENERGY in properties:
            energy = float(atoms.get_potential_energy())
        if Property.FORCES in properties:
            forces = np.array(atoms.get_forces(), dtype=np.float64)
        if Property.ENERGIES in properties:
            energies = np.array(atoms.get_potential_energies(), dtype=np.float64)
        if Property.STRESS in properties:
            stress = np.array(atoms.get_stress(voigt=False), dtype=np.float64)

        return ModelResult(
            energy=energy, forces=forces, stress=stress, energies=energies
        )
