from atomforge_core.resources.resource_models import ResolvedResources


def get_device(resolved_resources: ResolvedResources) -> str:
    if resolved_resources.accelerator == "cuda":
        return "cuda"
    return "cpu"
