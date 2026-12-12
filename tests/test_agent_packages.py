import importlib


def test_agent_target_packages_are_importable() -> None:
    packages = [
        "sake.agent.loop",
        "sake.agent.runtime",
        "sake.agent.tools",
        "sake.agent.memory",
        "sake.agent.prompts",
    ]

    for package in packages:
        importlib.import_module(package)


def test_coder_package_is_importable() -> None:
    importlib.import_module("sake.capability")
