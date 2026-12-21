"""Shared CLI helpers: logging setup, config loading and `--set` overrides."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "model2.yaml"

if str(PROJECT_ROOT) not in sys.path:      # allow `python dl_model_pytorch/scripts/x.py` and IDE "run file"
    sys.path.insert(0, str(PROJECT_ROOT))

from dl_model_pytorch.config.config import ExperimentConfig  # noqa: E402


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(verbose: bool = True, log_file: str | Path | None = None) -> None:
    """Log to the console and, if given, also to `log_file` (e.g. <run_dir>/train.log)."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S")
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file, mode="a")
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        logging.getLogger().addHandler(handler)
        logging.getLogger(__name__).info("Logging to %s", log_file)


def run_dir(cfg: ExperimentConfig) -> Path:
    return Path(cfg.output.out_dir) / cfg.output.run_id


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config (default: configs/model2.yaml)")
    p.add_argument("--features-file", help="override data.features_file")
    p.add_argument("--out-dir", help="override output.out_dir")
    p.add_argument("--run-id", help="override output.run_id")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override any config value, e.g. --set train.batch_size=32 --set model.hidden_units=[128,64]")


def load_config(args: argparse.Namespace) -> ExperimentConfig:
    with open(args.config) as fh:
        raw = yaml.safe_load(fh) or {}
    shortcuts = {"features_file": ("data", "features_file"), "out_dir": ("output", "out_dir"),
                 "run_id": ("output", "run_id")}
    for attr, (section, key) in shortcuts.items():
        value = getattr(args, attr, None)
        if value is not None:
            raw.setdefault(section, {})[key] = value
    for item in args.overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit(f"--set expects SECTION.KEY=VALUE, got '{item}'")
        path, value = item.split("=", 1)
        section, key = path.split(".", 1)
        raw.setdefault(section, {})[key] = yaml.safe_load(value)
    return ExperimentConfig.from_dict(raw)
