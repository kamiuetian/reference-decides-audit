
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict

def _git_sha(repo_dir: Path) -> str | None:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir)).decode().strip()
        return sha
    except Exception:
        return None

def record_run(out_dir: Path, args: Dict[str, Any], extra: Dict[str, Any] | None = None) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "timestamp": int(time.time()),
        "cwd": str(Path.cwd()),
        "python": sys.version,
        "env": {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", None),
            "PYTHONPATH": os.environ.get("PYTHONPATH", None),
        },
        "git_sha": _git_sha(Path.cwd()),
        "args": args,
    }
    if extra:
        payload.update(extra)
    path = out_dir / "run.json"
    path.write_text(json.dumps(payload, indent=2))
    return str(path)