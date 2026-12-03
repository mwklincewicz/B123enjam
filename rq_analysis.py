"""Run the research-question analyses from the repository root."""

from src.research_questions import *  # noqa: F403 - preserve the existing public import surface
from src.research_questions import main as _run


if __name__ == "__main__":
    _run()
