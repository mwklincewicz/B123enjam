"""Export thesis figures and tables from the repository root."""

from src.thesis_export import *  # noqa: F403 - preserve the existing public import surface
from src.thesis_export import main as _run


if __name__ == "__main__":
    _run()
