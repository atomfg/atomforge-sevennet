from atomforge_core.registry.model_manifest import ModelManifest

sevennet_manifest = ModelManifest(
    kind="sevennet",
    model_spec="atomforge_sevennet.spec:SevenNet",
    executor_cls="atomforge_sevennet.executor:SevenNetExecutor",
    supported_properties="atomforge_sevennet.definitions:SevenNetSupportedProperties",
    environment_factory_cls=(
        "atomforge_sevennet.environment:SevenNetEnvironmentFactory"
    ),
    metadata="atomforge_sevennet.definitions:SevenNetMetadata",
    resource_capabilities=(
        "atomforge_sevennet.definitions:SevenNetResourceCapabilities"
    ),
    distribution=["atomforge-sevennet"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_sevennet.definitions:sevennet_variant_info",
)
