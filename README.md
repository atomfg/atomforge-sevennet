# atomforge-sevennet

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[SevenNet](https://github.com/MDIL-SNU/SevenNet) pretrained interatomic
potentials: SevenNet-0, l3i5, omat, the multi-fidelity MF-0 and MF-ompa, and
the multi-task SevenNet-Omni models.

```python
from atomforge_sevennet import SevenNet

model = SevenNet()                                   # 7net-0
model = SevenNet(model="7net-omat")
model = SevenNet(model="7net-mf-ompa", modal="mpa")  # multi-fidelity
model = SevenNet(model="7net-omni", modal="omol25_high")
```

Model kind: `sevennet`.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)
- energies (per atom)

Resources:

- cpu: f32
- cuda: f32

`atomforge model variants sevennet` lists the variants, with the training
data, level of theory and elements of each.

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `7net-omni`, `7net-omni-i8`, `7net-omni-i12`, `7net-mf-ompa`, `7net-mf-0`, `7net-omat`, `7net-l3i5`, `7net-0` (default), `7net-0_22may2024` |
| `modal` | Variant | for the multi-modal models only, and required for them: the fidelity, which sets the level of theory. `7net-omni*`: `mpa`, `omat24`, `matpes_pbe`, `matpes_r2scan`, `mp_r2scan`, `oc20`, `oc22`, `odac23`, `omol25_low`, `omol25_high`, `spice`, `qcml`, `pet_mad`. `7net-mf-ompa`: `mpa`, `omat24`. `7net-mf-0`: `PBE`, `R2SCAN` |
| `environment_profile` | | `"tested"` (default), `"latest"` |

## Run the tests

```bash
uv run pytest                            # wiring and host-side tests
uv run pytest --atomforge-environment    # + the worker environment resolves
uv run pytest --atomforge-runtime        # + runs the models
```

The runtime tests download the checkpoints sevenn does not bundle
(`7net-omni`, `7net-omni-i8`, `7net-omni-i12`, `7net-mf-ompa`, `7net-omat`;
about 1.3 GB) into `~/.cache/sevennet`. `tests/sevennet_values.py` recomputes
`tests/sevennet_values.json` with sevenn alone; its docstring has the
command.

## Model notes

The [model notes](https://github.com/atomfg/atomforge-sevennet/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, how the
checkpoints are pinned, modals, elements, outputs and units, precision,
resources and files outside the environment.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the weights sevenn does not
bundle, each under its own terms.

- Code and weights: [sevenn](https://github.com/MDIL-SNU/SevenNet) is under
  the [MIT License](https://github.com/MDIL-SNU/SevenNet/blob/main/LICENSE).
  The checkpoints are bundled in the package or published as assets of its
  GitHub releases, under the same licence. SevenNet's README asks users of
  the multi-fidelity and Omni models to cite their papers.
