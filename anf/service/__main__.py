"""Run one isolated job worker: python -I -m anf.service _worker <staging directory>."""

from pathlib import Path
import sys

from .worker import _worker

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        raise SystemExit(_worker(Path(sys.argv[2])))
    raise SystemExit("usage: python -m anf.service _worker <staging directory>")
