"""Values from sevenn itself, outside atomforge, for test_values.py.

For every pretrained model the spec offers, records where sevenn 0.13.0 takes
the checkpoint from (bundled in the package, or the release URL it downloads),
the file's sha256, the modals (fidelities) the model has and the atomic numbers
it covers. For a few variants, evaluates fixed structures with sevenn's own
SevenNetCalculator and records energy, per-atom energies, forces and stress
(where periodic). Everything goes to sevennet_values.json, with the
structures and versions.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.12 \
        --with sevenn==0.13.0 --with torch==2.14.0 --with numpy==2.5.4 \
        --with ase==3.29.0 \
        python tests/sevennet_values.py

It downloads the checkpoints sevenn does not bundle (7net-omni, 7net-mf-ompa,
7net-omat, 7net-omni-i8, 7net-omni-i12; about 1.3 GB) into the sevenn package or ~/.cache/sevennet.
"""

import contextlib
import hashlib
import io
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, molecule

HERE = Path(__file__).parent

MODELS = [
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

# (model, modal): the variants whose numbers are recorded. 7net-0 is the
# contracts' variant; the others cover each checkpoint, and two modals of
# the multi-modal models.
VALUE_VARIANTS = [
    ("7net-0", None),
    ("7net-l3i5", None),
    ("7net-omat", None),
    ("7net-mf-ompa", "mpa"),
    ("7net-omni", "omat24"),
    ("7net-omni", "omol25_high"),
    ("7net-omni-i8", "mpa"),
    ("7net-omni-i12", "mpa"),
    ("7net-mf-0", "R2SCAN"),
    ("7net-0_22may2024", None),
]


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(7)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    mgo.cell[0, 1] = 0.1  # a non-orthogonal cell
    water = molecule("H2O")
    water.pbc = False
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    slab.pbc = [True, True, False]
    slab.positions += rng.normal(0, 0.05, slab.positions.shape)
    return {"Si-rattled": si, "MgO-rattled": mgo, "H2O": water, "Cu111-slab": slab}


def as_dict(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


@contextlib.contextmanager
def quiet():
    """sevenn prints and warns on load; keep that out of the output."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def checkpoint(name: str) -> dict:
    from sevenn import _const, util

    with quiet():
        path = util.pretrained_name_to_path(name)
        model = util.load_checkpoint(path).build_model()
    canonical = path.replace(
        str(Path("~/.cache/sevennet").expanduser()), _const._prefix
    )
    url = _const.CHECKPOINT_DOWNLOAD_LINKS.get(canonical)
    return {
        "source": url or f"bundled in sevenn {version('sevenn')}",
        "file": Path(path).name,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "modals": sorted(model.modal_map or {}),
        "atomic_numbers": sorted(int(z) for z in model.type_map),
    }


def evaluate(model, modal, atoms_by_name) -> dict:
    from sevenn.calculator import SevenNetCalculator

    with quiet():
        calc = SevenNetCalculator(model=model, modal=modal, device="cpu")
    values = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        with quiet():
            entry = {
                "energy": float(atoms.get_potential_energy()),
                "energies": atoms.get_potential_energies().tolist(),
                "forces": atoms.get_forces().tolist(),
            }
            if all(atoms.pbc):
                entry["stress"] = atoms.get_stress(voigt=True).tolist()
        values[name] = entry
    return values


def main() -> None:
    atoms_by_name = structures()
    record = {
        "versions": {
            "python": sys.version.split()[0],
            "sevenn": version("sevenn"),
            "torch": version("torch"),
            "numpy": version("numpy"),
            "ase": version("ase"),
        },
        "structures": {n: as_dict(a) for n, a in atoms_by_name.items()},
        "checkpoints": {name: checkpoint(name) for name in MODELS},
        "values": {},
    }
    for model, modal in VALUE_VARIANTS:
        key = model if modal is None else f"{model}-{modal}"
        record["values"][key] = {
            "model": model,
            "modal": modal,
            "float32": evaluate(model, modal, atoms_by_name),
        }
        print(f"recorded {key}", file=sys.stderr)
    target = HERE / "sevennet_values.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
