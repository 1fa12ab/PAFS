"""YAML configuration loading and strict schema validation for PAFS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

HFF_STAGE_NAMES: Tuple[str, str, str, str, str] = (
    "maxpool",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
)
HFF_WEIGHT_KEYS: Tuple[str, str, str, str, str] = ("w1", "w2", "w3", "w4", "w5")
DEFAULT_HFF_WEIGHTS: Tuple[float, float, float, float, float] = (5.0, 5.0, 5.0, 5.0, 1.0)
SUPPORTED_DATASETS = {"cifar100", "imagenet"}
SUPPORTED_AUX_DATASETS = {"cifar100_demo", "cifar100", "imagenet"}
SUPPORTED_INIT_SOURCES = {"auto", "random", "pretrained", "pretrained_ref21"}


def resolve_generator_init_source(cfg: Dict[str, Any]) -> Tuple[str, str | None]:
    """Resolve and validate generator initialization source against pretrained_path.

    Ensures training logs never claim pretrained initialization when
    ``pretrained_path`` is null, and never silently ignore a provided path
    when ``init_source`` is ``random``.
    """
    gcfg = _require_section(cfg, "generator")
    raw_path = gcfg.get("pretrained_path")
    pretrained_path = raw_path.strip() if isinstance(raw_path, str) and raw_path.strip() else None
    if raw_path is not None and not isinstance(raw_path, str):
        raise ValueError(
            f"Config field 'generator.pretrained_path' must be a string or null, got {raw_path!r}"
        )

    raw_source = gcfg.get("init_source", "auto")
    if not isinstance(raw_source, str) or raw_source.lower() not in SUPPORTED_INIT_SOURCES:
        raise ValueError(
            f"Unsupported 'generator.init_source': {raw_source!r}. "
            f"Supported: {sorted(SUPPORTED_INIT_SOURCES)}"
        )
    source = raw_source.lower()

    if source == "auto":
        return ("pretrained" if pretrained_path else "random"), pretrained_path
    if source in {"pretrained", "pretrained_ref21"}:
        if pretrained_path is None:
            raise ValueError(
                f"Config sets generator.init_source={source!r} but generator.pretrained_path is null. "
                "Provide a valid pretrained_path, or set init_source to 'auto' or 'random'."
            )
        return source, pretrained_path
    # source == "random"
    if pretrained_path is not None:
        raise ValueError(
            f"Config sets generator.init_source='random' but generator.pretrained_path={pretrained_path!r} "
            "is also provided. Set pretrained_path to null or use init_source: 'auto'/'pretrained'."
        )
    return "random", None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_section(cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    if key not in cfg or not isinstance(cfg[key], dict):
        raise ValueError(f"Config missing required mapping section: '{key}'")
    return cfg[key]


def _require_positive_int(section: Dict[str, Any], key: str, section_name: str) -> int:
    value = section.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"Config field '{section_name}.{key}' must be a positive integer, got {value!r}"
        )
    return value


def _require_positive_number(section: Dict[str, Any], key: str, section_name: str) -> float:
    value = section.get(key)
    if not _is_number(value) or float(value) <= 0.0:
        raise ValueError(
            f"Config field '{section_name}.{key}' must be a positive number, got {value!r}"
        )
    return float(value)


def get_hff_weights(cfg: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    """Extract and validate the five stage-wise HFF weights (w1..w5).

    Supports either the explicit mapping ``generator.hff_weights`` with keys
    ``w1..w5`` (corresponding to MaxPool, Layer1, Layer2, Layer3, Layer4) or
    the 5-element sequence ``generator.hff_stage_weights``.
    """
    gcfg = _require_section(cfg, "generator")
    explicit = gcfg.get("hff_weights")
    seq = gcfg.get("hff_stage_weights")

    if explicit is not None:
        if not isinstance(explicit, dict):
            raise ValueError("Config field 'generator.hff_weights' must be a mapping with keys w1..w5.")
        missing = [k for k in HFF_WEIGHT_KEYS if k not in explicit]
        extra = [k for k in explicit if k not in HFF_WEIGHT_KEYS]
        if missing or extra:
            raise ValueError(
                f"Config field 'generator.hff_weights' must contain exactly {HFF_WEIGHT_KEYS}; "
                f"missing={missing}, extra={extra}"
            )
        parsed = []
        for k in HFF_WEIGHT_KEYS:
            val = explicit[k]
            if not _is_number(val) or float(val) < 0.0:
                raise ValueError(
                    f"Config field 'generator.hff_weights.{k}' must be a non-negative number, got {val!r}"
                )
            parsed.append(float(val))
        weights_tuple = tuple(parsed)
        if seq is not None:
            if not isinstance(seq, (list, tuple)) or len(seq) != 5:
                raise ValueError(
                    "Config field 'generator.hff_stage_weights' must be a 5-element sequence."
                )
            seq_tuple = tuple(float(v) for v in seq)
            if any(abs(a - b) > 1e-12 for a, b in zip(weights_tuple, seq_tuple)):
                raise ValueError(
                    f"Mismatch between 'generator.hff_weights' {weights_tuple} and "
                    f"'generator.hff_stage_weights' {seq_tuple}."
                )
        return weights_tuple  # type: ignore[return-value]

    if seq is not None:
        if not isinstance(seq, (list, tuple)) or len(seq) != 5:
            raise ValueError(
                f"Config field 'generator.hff_stage_weights' must contain exactly 5 weights "
                f"for {HFF_STAGE_NAMES}, got {seq!r}"
            )
        parsed = []
        for idx, val in enumerate(seq, start=1):
            if not _is_number(val) or float(val) < 0.0:
                raise ValueError(
                    f"Config field 'generator.hff_stage_weights[{idx - 1}]' must be a "
                    f"non-negative number, got {val!r}"
                )
            parsed.append(float(val))
        return tuple(parsed)  # type: ignore[return-value]

    return DEFAULT_HFF_WEIGHTS


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate configuration structure, value types, and HFF weight count."""
    if not isinstance(cfg, dict):
        raise ValueError("Top-level configuration must be a YAML mapping.")

    seed = cfg.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"Config field 'seed' must be an integer, got {seed!r}")

    if "device" in cfg and cfg["device"] is not None and not isinstance(cfg["device"], str):
        raise ValueError(f"Config field 'device' must be a string or null, got {cfg['device']!r}")

    paths = _require_section(cfg, "paths")
    for key in ("data_root", "checkpoint_dir", "output_dir"):
        val = paths.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Config field 'paths.{key}' must be a non-empty string, got {val!r}")

    dataset_cfg = cfg.get("dataset")
    if dataset_cfg is not None:
        if not isinstance(dataset_cfg, dict):
            raise ValueError("Config field 'dataset' must be a mapping.")
        ds_name = str(dataset_cfg.get("name", "cifar100")).lower()
        if ds_name not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported 'dataset.name': {ds_name!r}. Supported: {sorted(SUPPORTED_DATASETS)}"
            )
        if "resize_before_to_tensor" in dataset_cfg and not isinstance(
            dataset_cfg["resize_before_to_tensor"], bool
        ):
            raise ValueError("Config field 'dataset.resize_before_to_tensor' must be a boolean.")

    model = _require_section(cfg, "model")
    _require_positive_int(model, "num_classes", "model")
    _require_positive_int(model, "image_size", "model")
    _require_positive_number(model, "lr", "model")

    fl = _require_section(cfg, "federated")
    _require_positive_int(fl, "num_clients", "federated")
    _require_positive_int(fl, "client_dataset_size", "federated")
    _require_positive_int(fl, "batch_size", "federated")
    _require_positive_int(fl, "normal_epochs", "federated")
    if "poisoning_rounds" in fl:
        _require_positive_int(fl, "poisoning_rounds", "federated")
    if "poisoning_epochs" in fl:
        _require_positive_int(fl, "poisoning_epochs", "federated")
    malicious_ratio = fl.get("malicious_ratio")
    if not _is_number(malicious_ratio) or not (0.0 <= float(malicious_ratio) < 1.0):
        raise ValueError(
            f"Config field 'federated.malicious_ratio' must be in [0, 1), got {malicious_ratio!r}"
        )
    target_class = fl.get("target_class")
    if not isinstance(target_class, int) or isinstance(target_class, bool) or target_class < 0:
        raise ValueError(
            f"Config field 'federated.target_class' must be a non-negative integer, got {target_class!r}"
        )

    mcfg = _require_section(cfg, "malicious_model")
    _require_positive_int(mcfg, "epochs", "malicious_model")
    _require_positive_int(mcfg, "batch_size", "malicious_model")
    _require_positive_int(mcfg, "dataset_size", "malicious_model")
    _require_positive_number(mcfg, "lr", "malicious_model")

    gcfg = _require_section(cfg, "generator")
    _require_positive_int(gcfg, "epochs", "generator")
    _require_positive_int(gcfg, "batch_size", "generator")
    _require_positive_number(gcfg, "lr", "generator")
    lambda_h = gcfg.get("lambda_h", 0.01)
    if not _is_number(lambda_h) or float(lambda_h) < 0.0:
        raise ValueError(
            f"Config field 'generator.lambda_h' must be a non-negative number, got {lambda_h!r}"
        )
    aux_ds = str(gcfg.get("aux_dataset", "cifar100_demo")).lower()
    if aux_ds not in SUPPORTED_AUX_DATASETS:
        raise ValueError(
            f"Unsupported 'generator.aux_dataset': {aux_ds!r}. "
            f"Supported: {sorted(SUPPORTED_AUX_DATASETS)}"
        )
    sample_rate = gcfg.get("aux_sample_rate", 1.0)
    if not _is_number(sample_rate) or not (0.0 < float(sample_rate) <= 1.0):
        raise ValueError(
            f"Config field 'generator.aux_sample_rate' must be in (0, 1], got {sample_rate!r}"
        )
    get_hff_weights(cfg)
    resolve_generator_init_source(cfg)

    rcfg = cfg.get("reconstruction")
    if rcfg is not None:
        if not isinstance(rcfg, dict):
            raise ValueError("Config field 'reconstruction' must be a mapping.")
        for bool_key in (
            "random_target",
            "use_defense_in_reconstruction",
            "save_images",
            "compute_lpips",
            "compute_feature_metrics",
            "allow_random_generator",
        ):
            if bool_key in rcfg and not isinstance(rcfg[bool_key], bool):
                raise ValueError(
                    f"Config field 'reconstruction.{bool_key}' must be a boolean, got {rcfg[bool_key]!r}"
                )

    return cfg


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load and validate a YAML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Empty config file: {path}")
    return validate_config(cfg)


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create configured checkpoint, output, and local dataset directories."""
    paths = cfg.get("paths", {})
    for key in ("checkpoint_dir", "output_dir"):
        value = paths.get(key)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)
    ds_name = str(cfg.get("dataset", {}).get("name", "cifar100")).lower()
    data_root = paths.get("data_root")
    if data_root and ds_name == "cifar100":
        Path(data_root).mkdir(parents=True, exist_ok=True)
