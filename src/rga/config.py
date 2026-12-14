from dataclasses import dataclass
from typing import List, Any, Dict
from omegaconf import OmegaConf

@dataclass
class DatasetCfg:
    name: str
    seed: int
    n_users: int
    n_items: int
    density: float
    split: Dict[str, Any]
    paths: Dict[str, str]

@dataclass
class ModelCfg:
    candidate_pool_size: int
    topk: int
    ranker: str
    embeddings: Dict[str, Any]

@dataclass
class TrainCfg:
    exp_id: str
    device: str
    seed: int
    log_dir: str
    tracking: Dict[str, Any]

@dataclass
class EvalCfg:
    k_list: List[int]
    metrics: List[str]
    embedding_metrics: List[str]

@dataclass
class Cfg:
    dataset: DatasetCfg
    model: ModelCfg
    train: TrainCfg
    eval: EvalCfg

def _to_dict(cfg_obj):
    return OmegaConf.to_container(cfg_obj, resolve=True)

def load_cfg(conf_dir: str = "conf") -> Cfg:
    ds = OmegaConf.load(f"{conf_dir}/dataset.yaml")
    md = OmegaConf.load(f"{conf_dir}/model.yaml")
    tr = OmegaConf.load(f"{conf_dir}/train.yaml")
    ev = OmegaConf.load(f"{conf_dir}/eval.yaml")
    return Cfg(
        dataset=DatasetCfg(**_to_dict(ds)),
        model=ModelCfg(**_to_dict(md)),
        train=TrainCfg(**_to_dict(tr)),
        eval=EvalCfg(**_to_dict(ev)),
    )

def save_resolved(cfg_dict, out_path: str) -> None:
    OmegaConf.save(config=OmegaConf.create(cfg_dict), f=out_path)
