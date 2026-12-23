from .synthetic_scm import IndependentSCM, CausalChainSCM, ConfoundedSCM
from .colored_mnist import ColoredMNIST, Environment, ENVIRONMENTS, environment_kwargs

__all__ = ["IndependentSCM", "CausalChainSCM", "ConfoundedSCM", "ColoredMNIST",
           "Environment", "ENVIRONMENTS", "environment_kwargs", "WaterbirdsWrapper", "group_metrics"]


def __getattr__(name):
    if name in ("WaterbirdsWrapper", "group_metrics"):
        from . import waterbirds
        return getattr(waterbirds, name)
    raise AttributeError(name)
