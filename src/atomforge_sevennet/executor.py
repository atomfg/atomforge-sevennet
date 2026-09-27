from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_sevennet.resource_resolution import get_device
from atomforge_sevennet.spec import SevenNet


class SevenNetExecutor(ModelExecutor[SevenNet]):
    def __init__(self, spec: SevenNet, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from sevenn.calculator import SevenNetCalculator

        self._calc = SevenNetCalculator(
            model=spec.model,
            modal=spec.modal,
            device=get_device(resolved_resources),
        )

    def convert_structure(self, structure: StructureData):
        from ase import Atoms

        return Atoms(**structure.to_ase_dict())

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        atoms = self.convert_structure(structure)
        atoms.calc = self._calc

        energy = None
        forces = None
        stress = None

        if Property.ENERGY in properties:
            energy = float(atoms.get_potential_energy())

        if Property.FORCES in properties:
            forces = atoms.get_forces().tolist()

        if Property.STRESS in properties:
            stress_voigt = atoms.get_stress()
            stress = [
                [
                    float(stress_voigt[0]),
                    float(stress_voigt[5]),
                    float(stress_voigt[4]),
                ],
                [
                    float(stress_voigt[5]),
                    float(stress_voigt[1]),
                    float(stress_voigt[3]),
                ],
                [
                    float(stress_voigt[4]),
                    float(stress_voigt[3]),
                    float(stress_voigt[2]),
                ],
            ]

        return ModelResult(energy=energy, forces=forces, stress=stress)
