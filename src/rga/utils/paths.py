from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    root: Path
    outputs: Path
    exp_dir: Path
    artifacts: Path
    metrics_file: Path
    cfg_dump: Path

def project_paths(root: str = ".",
                  outputs: str = "outputs",
                  exp_id: str = "smoke") -> Paths:
    root_p = Path(root).resolve()
    out_p = root_p / outputs
    exp_p = out_p / exp_id
    art_p = exp_p / "artifacts"
    art_p.mkdir(parents=True, exist_ok=True)
    return Paths(
        root=root_p,
        outputs=out_p,
        exp_dir=exp_p,
        artifacts=art_p,
        metrics_file=exp_p / "metrics.json",
        cfg_dump=exp_p / "config_resolved.yaml",
    )
