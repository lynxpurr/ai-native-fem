"""Run the optional local service, or one isolated job worker.

    python -m anf.service --workspace PATH --port N   serve until interrupted
    python -m anf.service _worker <staging directory>  run one job for the service
"""

from pathlib import Path
import sys

from .http import main
from .worker import _worker

if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        if len(sys.argv) != 3:
            print("usage: python -m anf.service _worker <staging directory>", file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(_worker(Path(sys.argv[2])))
    raise SystemExit(main())
