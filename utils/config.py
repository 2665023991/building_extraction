"""Config loading: merge a model yaml on top of base yaml."""
from pathlib import Path
import yaml
import copy


def _deep_update(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(model_cfg_path):
    model_cfg_path = Path(model_cfg_path)
    base_path = model_cfg_path.parent / "base.yaml"
    with open(base_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(model_cfg_path, "r", encoding="utf-8") as f:
        override = yaml.safe_load(f)
    cfg = _deep_update(copy.deepcopy(cfg), override)
    return cfg
