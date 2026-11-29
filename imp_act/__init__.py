from typing import TYPE_CHECKING

from .environments.recorder import Recorder
from .environments.registry import Registry

if TYPE_CHECKING:
    from .environments.rollout_plotter import RolloutPlotter


def __getattr__(name):
    """Import RolloutPlotter on first access, so that matplotlib (the vis extra) is only needed for plotting."""
    if name == "RolloutPlotter":
        from .environments.rollout_plotter import RolloutPlotter

        return RolloutPlotter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make(environment_name):
    """Given a registered environment name return a fully initialized environment instance."""
    registry = Registry()
    return registry.make(environment_name)


def list_environments():
    """List all registered environments."""
    registry = Registry()
    return list(registry)


__all__ = ["Recorder", "Registry", "RolloutPlotter", "make", "list_environments"]
