"""Run the prompt release commands with `python -m harness.prompts`."""

import sys

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main(["prompts", *sys.argv[1:]]))
