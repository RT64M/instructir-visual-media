"""Independent study adapters."""

from . import instructir

RUNNERS = {
    "05_instructir": instructir.run,
}

__all__ = ["RUNNERS"]
