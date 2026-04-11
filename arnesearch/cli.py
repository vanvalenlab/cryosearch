"""Top-level command dispatcher for ArneSearch."""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from . import __version__


USAGE = """usage: arnesearch [-h] [--version] <command> [<args>]

Run ArneSearch workflows from one installed command.

commands:
  mcts         Dock components into a cryo-EM map with MCTS.
  postprocess  Resolve chain clashes, export accepted chains, and redock.

Run `arnesearch <command> --help` for command-specific options.
"""


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in {"-h", "--help"}:
        print(USAGE, end="")
        return

    if args[0] in {"-V", "--version"}:
        print(__version__)
        return

    command = args.pop(0)
    if command in {"mcts", "dock"}:
        from .mcts_dock import main as mcts_main

        mcts_main(args)
        return

    if command in {"postprocess", "post"}:
        from .postprocessing import main as postprocess_main

        postprocess_main(args)
        return

    print(f"arnesearch: unknown command '{command}'", file=sys.stderr)
    print(USAGE, file=sys.stderr, end="")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
