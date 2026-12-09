# atomforge-sevennet: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md). Source references are to
sevenn 0.13.0.

**Package and pins.** The `tested` profile pins sevenn 0.13.0, torch 2.14.0
and ase 3.29.0 on Python 3.12. `latest` takes the same packages with lower
bounds on Python `>=3.12,<3.15`: sevenn depends on matscipy, whose 1.3.1
wheels stop at CPython 3.14, and its sdist needs a C compiler.

**Checkpoints.** sevenn maps a model name to a file (`util.pretrained_name_to_path`,
`_const`). It bundles `7net-0`, `7net-0_22may2024`, `7net-l3i5` and
`7net-mf-0` in its package, and downloads the others from fixed assets of its
GitHub releases (`_const.CHECKPOINT_DOWNLOAD_LINKS`). The plugin pins each
file by its sha256 (`definitions.CHECKPOINTS`) and passes sevenn the path
rather than the name, so the `latest` profile cannot load a different file
under the same name: a bundled file is taken from the installed sevenn and
checked; a release asset is downloaded once into `~/.cache/sevennet`, the
directory sevenn itself falls back to, through a temporary file that is
renamed only when complete, and checked. A mismatch is an error.
`tests/sevennet_values.py` records the files' hashes with sevenn alone, and
`test_values.py` checks the pins against them.

**Modals.** `7net-omni`, `7net-omni-i8`, `7net-omni-i12`, `7net-mf-ompa` and
`7net-mf-0` are multi-modal: one model with a head per training dataset
(fidelity). `SevenNetCalculator` requires a modal for them and ignores one
for the others with a warning; the spec instead refuses a missing modal, a
modal the model does not have, and a modal for a single-modal model. The
modals of each checkpoint are its `modal_map`, recorded by
`sevennet_values.py`. Each (model, modal) pair is a variant. The level of
theory declared per modal is that of the modal's dataset, where the dataset
documents one; `oc22`, `odac23` and `qcml` declare none. The training data
declared is the modal's dataset. `omol25_low` and `omol25_high` are two
heads fit to OMol25 (ωB97M-V); sevenn's documentation recommends
`omol25_low` and does not say how the two differ, so the plugin names their
training data by modal.

**Elements.** A checkpoint covers the atomic numbers in its `type_map`:
Z 1–83 and 89–94 for `7net-0`, `7net-0_22may2024`, `7net-l3i5`, `7net-omat`
and `7net-mf-0`, and Z 1–118 for the Omni and MF-ompa models (their type map
also has 0, which is no element). sevenn raises a `ValueError` for any other
element when the calculator is attached (`SevenNetCalculator.set_atoms`); the
plugin declares the elements per variant, so atomforge rejects such a
structure before compute.

**Outputs and units.** `SevenNetCalculator.output_to_results` returns the
energy (eV), forces (eV/Å), per-atom energies (eV, the model's atomic
energies, which sum to the energy) and the stress in ASE's convention
(eV/Å³, the negative virial over the volume, in Voigt order). The executor
takes them through ase and returns the stress as a 3×3 matrix. Forces and
stress are derivatives of the energy (conservative).

**Stress needs full periodicity.** sevenn divides the virial by the cell
volume whatever the boundary conditions: a molecule with no cell gets a
stress of order 100 eV/Å³ in some components, and a slab a small, meaningless
one. The executor refuses stress unless the structure is periodic in all
three directions. Energies and forces of molecules and slabs follow the
boundary conditions (ase's neighbour list) and are supported.

**Precision.** The checkpoints are float32, and sevenn builds the model in
float32; the plugin declares f32 only. sevenn does not change torch's
process-wide state when loading (no default dtype or matmul precision
calls outside its training code).

**Resources.** cpu and cuda. sevenn has no MPS support. Its optional
accelerated kernels (cuEquivariance, FlashTP, OpenEquivariance) are not
enabled; sevenn warns that none is installed.

**Files outside the environment.** `~/.cache/sevennet`, for the downloaded
checkpoints.
