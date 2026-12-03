"""Run the locked final model from the repository root."""

from src.model import *  # noqa: F403 - preserve the existing public import surface
from src.model import main as _run


if __name__ == "__main__":
    _run()
