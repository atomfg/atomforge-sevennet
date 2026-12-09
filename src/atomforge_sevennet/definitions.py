from dataclasses import dataclass

from atomforge_core.elements import symbol
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "sevennet"

# SevenNetCalculator returns all four (sevenn.calculator, output_to_results):
# stress from the virial the model differentiates from the energy, and the
# per-atom energies as the model's atomic energies, which sum to the energy.
SevenNetSupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS, Property.ENERGIES}
)

# The checkpoints are float32, and sevenn runs them on cpu or cuda.
SevenNetResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

SevenNetMetadata = ModelMetadata(
    id=model_kind,
    name="SevenNet",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/MDIL-SNU/SevenNet",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://sevennet.readthedocs.io/en/latest/",
            kind="docs",
        ),
        Reference(
            label="Paper",
            url="https://doi.org/10.1021/acs.jctc.4c00190",
            kind="paper",
        ),
    ),
)

_RELEASES = "https://github.com/MDIL-SNU/SevenNet/releases/download"
_ALL_ELEMENTS = tuple(range(1, 119))
_TO_PU = tuple(range(1, 84)) + tuple(range(89, 95))


@dataclass(frozen=True)
class Checkpoint:
    # Directory and file name as in sevenn 0.13.0 (sevenn._const); url is
    # None for a checkpoint sevenn bundles in its package.
    directory: str
    file: str
    url: str | None
    sha256: str
    # The modals (fidelities) of a multi-modal model; empty for the others.
    modals: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    description: str
    training_data: tuple[str, ...]


_OMNI_MODALS = (
    "matpes_pbe",
    "matpes_r2scan",
    "mp_r2scan",
    "mpa",
    "oc20",
    "oc22",
    "odac23",
    "omat24",
    "omol25_high",
    "omol25_low",
    "pet_mad",
    "qcml",
    "spice",
)

# By model name; sha256, modals and atomic numbers as recorded by
# tests/sevennet_values.py, which test_values.py checks against.
CHECKPOINTS = {
    "7net-omni": Checkpoint(
        "SevenNet_omni",
        "checkpoint_sevennet_omni.pth",
        f"{_RELEASES}/v0.12.0.cp/checkpoint_sevennet_omni.pth",
        "ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64",
        _OMNI_MODALS,
        _ALL_ELEMENTS,
        "Multi-task model over 13 datasets, one modal each.",
        (
            "MPtrj",
            "sAlex",
            "OMat24",
            "MatPES",
            "MP-r2SCAN",
            "OC20",
            "OC22",
            "ODAC23",
            "OMol25",
            "SPICE",
            "QCML",
            "MAD",
        ),
    ),
    "7net-omni-i8": Checkpoint(
        "SevenNet_omni_i8",
        "checkpoint_sevennet_omni_i8.pth",
        f"{_RELEASES}/v0.12.1.cp/checkpoint_sevennet_omni_i8.pth",
        "77bf2b7a5d7ab9e06dffda9cc4e19b0c397613cd89b5417381aa4efcc52b6e26",
        _OMNI_MODALS,
        _ALL_ELEMENTS,
        "7net-omni with 8 interaction layers.",
        (
            "MPtrj",
            "sAlex",
            "OMat24",
            "MatPES",
            "MP-r2SCAN",
            "OC20",
            "OC22",
            "ODAC23",
            "OMol25",
            "SPICE",
            "QCML",
            "MAD",
        ),
    ),
    "7net-omni-i12": Checkpoint(
        "SevenNet_omni_i12",
        "checkpoint_sevennet_omni_i12.pth",
        f"{_RELEASES}/v0.12.1.cp/checkpoint_sevennet_omni_i12.pth",
        "771543388f360d2762e09f62de685bfb85e9f637a06575f2545f03974d6f0522",
        _OMNI_MODALS,
        _ALL_ELEMENTS,
        "7net-omni with 12 interaction layers.",
        (
            "MPtrj",
            "sAlex",
            "OMat24",
            "MatPES",
            "MP-r2SCAN",
            "OC20",
            "OC22",
            "ODAC23",
            "OMol25",
            "SPICE",
            "QCML",
            "MAD",
        ),
    ),
    "7net-mf-ompa": Checkpoint(
        "SevenNet_MF_ompa",
        "checkpoint_sevennet_mf_ompa.pth",
        f"{_RELEASES}/v0.11.0.cp/checkpoint_sevennet_mf_ompa.pth",
        "7b7c97509f063cc49bcd4ce9205524a8ac937cbbbc453026eac14b8f4f1f91c8",
        ("mpa", "omat24"),
        _ALL_ELEMENTS,
        "Multi-fidelity model: mpa (MPtrj and sAlex) or omat24 (OMat24).",
        ("MPtrj", "sAlex", "OMat24"),
    ),
    "7net-mf-0": Checkpoint(
        "SevenNet_MF_0",
        "checkpoint_sevennet_mf_0.pth",
        None,
        "81791329b37d445f46b531578c182c41792d98c7814222c9e5dde276402225fd",
        ("PBE", "R2SCAN"),
        _TO_PU,
        "Multi-fidelity model: PBE (MPtrj) or R2SCAN (MP-r2SCAN).",
        ("MPtrj", "MP-r2SCAN"),
    ),
    "7net-omat": Checkpoint(
        "SevenNet_omat",
        "checkpoint_sevennet_omat.pth",
        f"{_RELEASES}/v0.11.0.cp/checkpoint_sevennet_omat.pth",
        "52d7111451a39e6d66b1f4c85cb7cb240dbda48e7bb7341b834ffa0cd8bdc29a",
        (),
        _TO_PU,
        "Model trained on OMat24.",
        ("OMat24",),
    ),
    "7net-l3i5": Checkpoint(
        "SevenNet_l3i5",
        "checkpoint_l3i5.pth",
        None,
        "a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d",
        (),
        _TO_PU,
        "Model with lmax 3 and 5 interaction layers, trained on MPtrj.",
        ("MPtrj",),
    ),
    "7net-0": Checkpoint(
        "SevenNet_0__11Jul2024",
        "checkpoint_sevennet_0.pth",
        None,
        "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36",
        (),
        _TO_PU,
        "SevenNet-0 (11 July 2024), trained on MPtrj.",
        ("MPtrj",),
    ),
    "7net-0_22may2024": Checkpoint(
        "SevenNet_0__22May2024",
        "checkpoint_sevennet_0.pth",
        None,
        "5d389fafd512e6ae2830d74d0b66ffc49a55d3832653ff8e7bf7f1343013c1d1",
        (),
        _TO_PU,
        "SevenNet-0 (22 May 2024), the earlier release, trained on MPtrj.",
        ("MPtrj",),
    ),
}

# The dataset each modal's head was fit to: a multi-modal variant declares its
# modal's, as its predictions follow that dataset's labels.
_MODAL_DATA = {
    "PBE": ("MPtrj",),
    "R2SCAN": ("MP-r2SCAN",),
    "mpa": ("MPtrj", "sAlex"),
    "omat24": ("OMat24",),
    "matpes_pbe": ("MatPES-PBE",),
    "matpes_r2scan": ("MatPES-r2SCAN",),
    "mp_r2scan": ("MP-r2SCAN",),
    "oc20": ("OC20",),
    "oc22": ("OC22",),
    "odac23": ("ODAC23",),
    # Two heads fit to OMol25, which sevenn does not document further; named
    # by modal so the two variants stay apart.
    "omol25_high": ("OMol25 (omol25_high)",),
    "omol25_low": ("OMol25 (omol25_low)",),
    "spice": ("SPICE",),
    "qcml": ("QCML",),
    "pet_mad": ("MAD",),
}

# The level of theory of each modal's training labels, where the dataset has
# one; the single-fidelity models are PBE/PBE+U (MPtrj, OMat24).
_LEVEL_OF_THEORY = {
    None: "PBE/PBE+U",
    "PBE": "PBE/PBE+U",
    "R2SCAN": "r2SCAN",
    "mpa": "PBE/PBE+U",
    "omat24": "PBE/PBE+U",
    "matpes_pbe": "PBE",
    "matpes_r2scan": "r2SCAN",
    "mp_r2scan": "r2SCAN",
    "omol25_high": "wB97M-V/def2-TZVPD",
    "omol25_low": "wB97M-V/def2-TZVPD",
    "spice": "wB97M-D3(BJ)/def2-TZVPPD",
    "oc20": "RPBE",
    "pet_mad": "PBEsol",
}


def checkpoint_source(model: str) -> str:
    checkpoint = CHECKPOINTS[model]
    if checkpoint.url is not None:
        return checkpoint.url
    return f"{checkpoint.directory}/{checkpoint.file} (bundled in sevenn 0.13.0)"


def sevennet_variant_info(spec) -> VariantInfo:
    checkpoint = CHECKPOINTS[spec.model]
    description = checkpoint.description
    if spec.modal is not None:
        description += f" Modal: {spec.modal}."
    return VariantInfo(
        description=description,
        training_data=_MODAL_DATA.get(spec.modal, checkpoint.training_data),
        level_of_theory=_LEVEL_OF_THEORY.get(spec.modal),
        checkpoint=checkpoint_source(spec.model),
        elements=frozenset(symbol(z) for z in checkpoint.atomic_numbers),
    )
