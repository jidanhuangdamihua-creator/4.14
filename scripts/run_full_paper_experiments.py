"""Full paper experiment runner with scenario and sensitivity coverage.

This script supports:
1. Three datasets x six methods core evaluation (including No-TL).
2. Information-sharing scenarios:
    - without_information_sharing (same-store/entity source pool only)
    - with_information_sharing (cross-store/entity source pool)
3. Source-count sensitivity analysis:
    - paper track: k in [1, 3, 5]
    - extended track: k in [6, 9]

All failures are captured per experiment row and do not interrupt the full run.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dataset_registry import list_dataset_names

from experiment_runner import (
    prepare_base_data_for_experiments,
    run_msml_experiment,
    run_msml_rfe_experiment,
    run_mssb_experiment,
    run_mswa_experiment,
    run_no_tl_experiment,
    run_ss_tl_experiment,
)
from environment import setup_logging
from paper_reproduction_protocol import (
    MULTI_SOURCE_TL_METHODS,
    build_alignment_fields,
    ensure_paper_track_allowed,
    get_extended_source_counts,
    get_paper_source_counts,
    get_results_output_paths,
    load_paper_protocol,
    resolve_experiment_track,
    resolve_strict_paper_mode,
    validate_paper_protocol_config,
)
from result_visualizer import run_result_visualization
from src.utils.console_reporter import (
    print_completion,
    print_dataset_header,
    print_final_summary,
    print_global_progress,
    print_method_result,
    print_method_start,
    print_pipeline_header,
)
from src.utils.progress_tracker import ExperimentProgressTracker
from src.utils.runtime_control import set_verbose_mode


DATASETS = list_dataset_names()
METHODS = ["No-TL", "SS-TL", "MSWA-TL", "MSSB-TL", "MSML-TL", "MSML-TL-RFE"]
INFO_SHARING_SCENARIOS = [
    "without_information_sharing",
    "with_information_sharing",
]


def _strict_multi_source_topk(protocol: Dict[str, Any]) -> int:
    strict_cfg = protocol.get("strict_source_selection", {})
    if not isinstance(strict_cfg, dict):
        return 3
    return int(strict_cfg.get("multi_source_top_k", 3))


def _enforce_strict_multi_source_topk(protocol: Dict[str, Any]) -> bool:
    strict_cfg = protocol.get("strict_source_selection", {})
    if not isinstance(strict_cfg, dict):
        return True
    return bool(strict_cfg.get("enforce_multi_source_topk3", True))


def _scenario_to_bool(scenario: str) -> bool:
    if scenario == "with_information_sharing":
        return True
    if scenario == "without_information_sharing":
        return False
    raise ValueError(f"Unsupported information sharing scenario: {scenario}")


def _use_id_static_features_in_signature(cfg: Dict[str, Any]) -> bool:
    paper_cfg = cfg.get("paper_reproduction", {}) if isinstance(cfg, dict) else {}
    return bool(paper_cfg.get("use_id_static_features_in_signature", False))


def _load_config() -> Dict[str, Any]:
    config_path = ROOT / "configs" / "default_config.json"
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_dataset_feature_cols(
    dataset_name: str,
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> List[str]:
    """Resolve dataset-specific numeric feature columns shared by source/target."""
    default_cols = [str(c) for c in cfg.get("features", {}).get("default_feature_cols", ["sales", "year", "month", "week", "day"])]
    per_dataset_defaults: Dict[str, List[str]] = {
        "Dataset1": ["sales", "year", "month", "week", "day"],
        "Dataset2": ["sales", "year", "month", "week", "day", "promo", "item_id", "brand_code", "entity_id_code"],
        "Dataset3": [
            "sales",
            "year",
            "month",
            "week",
            "day",
            "day_of_week",
            "customers",
            "open",
            "promo",
            "state_holiday",
            "school_holiday",
            "store_id",
            "region_code",
            "holiday_promo_profile",
        ],
    }

    candidate = per_dataset_defaults.get(dataset_name, default_cols)
    source_numeric = {c for c in source_df.columns if pd.api.types.is_numeric_dtype(source_df[c])}
    target_numeric = {c for c in target_df.columns if pd.api.types.is_numeric_dtype(target_df[c])}

    resolved = [c for c in candidate if c in source_numeric and c in target_numeric]
    if "sales" not in resolved and "sales" in source_numeric and "sales" in target_numeric:
        resolved = ["sales"] + resolved

    if len(resolved) < 2:
        fallback = [c for c in default_cols if c in source_numeric and c in target_numeric]
        resolved = fallback

    if not resolved:
        raise ValueError(
            f"No shared numeric features available for {dataset_name}. "
            f"source_numeric={sorted(source_numeric)} target_numeric={sorted(target_numeric)}"
        )
    return resolved


def _signature_static_features_for_dataset(
    dataset_name: str,
    use_information_sharing: bool,
    cfg: Dict[str, Any],
) -> List[str]:
    """Return extra static/profile features used in source signature construction."""
    if not use_information_sharing:
        return []

    include_id_static = _use_id_static_features_in_signature(cfg)

    if dataset_name == "Dataset2":
        profile_features = ["promo"]
        id_features = ["brand_code", "entity_id_code", "item_id"]
        return profile_features + (id_features if include_id_static else [])
    if dataset_name == "Dataset3":
        profile_features = [
            "holiday_promo_profile",
            "promo",
            "state_holiday",
            "school_holiday",
            "open",
        ]
        id_features = ["store_id", "region_code"]
        return profile_features + (id_features if include_id_static else [])
    return []


def _apply_information_sharing_filter(
    dataset_name: str,
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    use_information_sharing: bool,
    strict_paper_mode: bool,
    protocol: Dict[str, Any],
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Apply source-pool filter for information-sharing scenario.

    without_information_sharing:
    - Dataset1: same store
    - Dataset2: same brand
    - Dataset3: same region (if region metadata unavailable, mark PARTIAL/TODO fallback)
    with_information_sharing: keep full source pool.
    """
    scenario = "with_information_sharing" if use_information_sharing else "without_information_sharing"
    source_df = source_df.copy()
    source_df.attrs["information_sharing_scenario"] = scenario
    source_df.attrs["signature_static_feature_cols"] = _signature_static_features_for_dataset(
        dataset_name=dataset_name,
        use_information_sharing=use_information_sharing,
        cfg=cfg,
    )

    if use_information_sharing:
        source_df.attrs["source_pool_scope_mode"] = "with_information_sharing_full_pool"
        return source_df

    target_entities = set(target_df["entity_id"].dropna().unique().tolist())
    filtered = source_df[source_df["entity_id"].isin(target_entities)].copy()

    if strict_paper_mode and dataset_name == "Dataset3":
        dataset_cfg = {}
        strict_dataset_protocol = protocol.get("strict_dataset_protocol", {})
        if isinstance(strict_dataset_protocol, dict):
            dataset_cfg = strict_dataset_protocol.get("Dataset3", {}) or {}
        region_field = str(dataset_cfg.get("region_field", "region_id"))
        if region_field in source_df.columns and region_field in target_df.columns:
            target_regions = set(target_df[region_field].dropna().astype(str).unique().tolist())
            region_filtered = source_df[source_df[region_field].astype(str).isin(target_regions)].copy()
            if not region_filtered.empty:
                region_values = set(source_df[region_field].dropna().astype(str).unique().tolist())
                if len(region_values) > 1 and any(v != "TODO_REGION_UNAVAILABLE" for v in region_values):
                    filtered = region_filtered
                    filtered.attrs["source_pool_scope_mode"] = "without_information_sharing_same_region"
                    return filtered
        # Keep auditable fallback when region metadata is unavailable.
        filtered = source_df.copy()
        filtered.attrs["source_pool_scope_mode"] = "without_information_sharing_region_fallback"
        filtered.attrs["source_pool_scope_note"] = (
            "PARTIAL/TODO: Dataset3 region metadata unavailable in current CSV; "
            "fallback to cross-region pool for reproducibility."
        )
        return filtered

    if strict_paper_mode and dataset_name == "Dataset1":
        filtered.attrs["source_pool_scope_mode"] = "without_information_sharing_same_store"
    elif strict_paper_mode and dataset_name == "Dataset2":
        filtered.attrs["source_pool_scope_mode"] = "without_information_sharing_same_brand"
    else:
        filtered.attrs["source_pool_scope_mode"] = "without_information_sharing_same_entity"

    if filtered.empty:
        raise ValueError(
            "No source rows left under without_information_sharing scenario; "
            "target/source entity_id overlap is empty."
        )
    return filtered


def run_experiment(
    dataset_name: str,
    method_name: str,
    source_count: int,
    information_sharing_scenario: str,
    cfg: Dict[str, Any],
    protocol: Dict[str, Any],
    strict_paper_mode: bool,
    verbose_mode: str = "summary",
    base_data: Dict[str, pd.DataFrame] | None = None,
) -> Dict[str, Any]:
    """Run one experiment with explicit method/scenario/sensitivity settings."""
    ds_paths = cfg["dataset_paths"]
    exp_cfg = cfg["single_experiment"]

    base = base_data
    if base is None:
        base = prepare_base_data_for_experiments(
            dataset_name=dataset_name,
            data_path=ds_paths[dataset_name],
            config=cfg,
            verbose_mode=verbose_mode,
        )
    source_df = base["source_df"]
    target_df = base["target_df"].copy()

    feature_cols = _resolve_dataset_feature_cols(
        dataset_name=dataset_name,
        source_df=source_df,
        target_df=target_df,
        cfg=cfg,
    )

    use_information_sharing = _scenario_to_bool(information_sharing_scenario)
    requested_source_count = int(source_count)
    if strict_paper_mode and method_name in MULTI_SOURCE_TL_METHODS and _enforce_strict_multi_source_topk(protocol):
        source_count = _strict_multi_source_topk(protocol)

    source_df = _apply_information_sharing_filter(
        dataset_name=dataset_name,
        source_df=source_df,
        target_df=target_df,
        use_information_sharing=use_information_sharing,
        strict_paper_mode=strict_paper_mode,
        protocol=protocol,
        cfg=cfg,
    )
    target_df.attrs["information_sharing_scenario"] = source_df.attrs.get("information_sharing_scenario", "")
    target_df.attrs["signature_static_feature_cols"] = list(source_df.attrs.get("signature_static_feature_cols", []))

    common_kwargs: Dict[str, Any] = {
        "source_df": source_df,
        "target_df": target_df,
        "feature_cols": feature_cols,
        "horizon": int(exp_cfg["horizon"]),
        "window_size": int(exp_cfg["window_size"]),
        "learning_rate": float(exp_cfg.get("learning_rate", 0.001)),
        "source_epochs": int(exp_cfg["source_epochs"]),
        "target_epochs": int(exp_cfg["target_epochs"]),
        "batch_size": int(exp_cfg["batch_size"]),
        "metric_protocol": protocol.get("metric_protocol", {}),
    }

    number_of_sources = int(source_count) if method_name in MULTI_SOURCE_TL_METHODS else (1 if method_name == "SS-TL" else 0)
    ensure_paper_track_allowed(
        method_name=method_name,
        requested_source_count=number_of_sources,
        protocol=protocol,
        strict_paper_mode=strict_paper_mode,
    )

    if method_name == "No-TL":
        raw = run_no_tl_experiment(
            target_df=target_df,
            horizon=int(exp_cfg["horizon"]),
            window_size=int(exp_cfg["window_size"]),
            learning_rate=float(exp_cfg.get("learning_rate", 0.001)),
            target_epochs=int(exp_cfg["target_epochs"]),
            batch_size=int(exp_cfg["batch_size"]),
            metric_protocol=protocol.get("metric_protocol", {}),
        )
    elif method_name == "SS-TL":
        raw = run_ss_tl_experiment(**common_kwargs)
    elif method_name == "MSWA-TL":
        raw = run_mswa_experiment(
            **common_kwargs,
            k=number_of_sources,
            number_of_sources=number_of_sources,
            weight_mode=str(exp_cfg["weight_mode"]),
        )
    elif method_name == "MSSB-TL":
        raw = run_mssb_experiment(
            **common_kwargs,
            k=number_of_sources,
            number_of_sources=number_of_sources,
            weight_mode=str(exp_cfg["weight_mode"]),
        )
    elif method_name == "MSML-TL":
        raw = run_msml_experiment(
            **common_kwargs,
            k=number_of_sources,
            number_of_sources=number_of_sources,
            weight_mode=str(exp_cfg["weight_mode"]),
        )
    elif method_name == "MSML-TL-RFE":
        raw = run_msml_rfe_experiment(
            **common_kwargs,
            k=number_of_sources,
            number_of_sources=number_of_sources,
            weight_mode=str(exp_cfg["weight_mode"]),
            estimator_name=str(exp_cfg.get("estimator_name", "random_forest")),
            keep_ratio=float(exp_cfg["keep_ratio"]),
        )
    else:
        raise ValueError(f"Unsupported method: {method_name}")

    alignment = build_alignment_fields(
        method_name=str(raw["method"]),
        requested_source_count=number_of_sources,
        method_meta=raw.get("meta", {}),
        base_data=base,
        protocol=protocol,
    )

    source_identification: List[Dict[str, Any]] = []
    method_meta = raw.get("meta", {}) if isinstance(raw, dict) else {}
    if method_name == "SS-TL":
        key = method_meta.get("source_key")
        if isinstance(key, list):
            key = tuple(key)
        source_identification.append(
            {
                "dataset": dataset_name,
                "method": str(raw["method"]),
                "information_sharing": information_sharing_scenario,
                "requested_source_count": int(requested_source_count),
                "effective_source_count": int(number_of_sources),
                "source_rank": 1,
                "source_key": str(key),
                "distance": float(method_meta.get("source_distance", 0.0)),
                "weight": float(method_meta.get("source_weight", 1.0)),
                "source_pool_scope_mode": str(source_df.attrs.get("source_pool_scope_mode", "")),
                "source_pool_scope_note": str(source_df.attrs.get("source_pool_scope_note", "")),
                "signature_base_features": "|".join(feature_cols),
                "signature_static_features": "|".join(source_df.attrs.get("signature_static_feature_cols", [])),
            }
        )
    else:
        selected = method_meta.get("selected_sources", []) if isinstance(method_meta, dict) else []
        if isinstance(selected, list):
            for idx, source_meta in enumerate(selected, start=1):
                source_identification.append(
                    {
                        "dataset": dataset_name,
                        "method": str(raw["method"]),
                        "information_sharing": information_sharing_scenario,
                        "requested_source_count": int(requested_source_count),
                        "effective_source_count": int(number_of_sources),
                        "source_rank": int(idx),
                        "source_key": str(source_meta.get("source_key")),
                        "distance": float(source_meta.get("distance", 0.0)),
                        "weight": float(source_meta.get("weight", 0.0)),
                        "source_pool_scope_mode": str(source_df.attrs.get("source_pool_scope_mode", "")),
                        "source_pool_scope_note": str(source_df.attrs.get("source_pool_scope_note", "")),
                        "signature_base_features": "|".join(feature_cols),
                        "signature_static_features": "|".join(source_df.attrs.get("signature_static_feature_cols", [])),
                    }
                )

    return {
        "dataset": dataset_name,
        "method": str(raw["method"]),
        "information_sharing": information_sharing_scenario,
        "source_count": int(number_of_sources),
        "experiment_scope": alignment["experiment_scope"],
        "experiment_track": alignment["experiment_track"],
        "source_protocol_aligned": bool(alignment.get("source_protocol_aligned", False)),
        "strict_paper_mode": bool(strict_paper_mode),
        "alignment_status": alignment["alignment_status"],
        "metric_alignment_status": alignment["metric_alignment_status"],
        "split_alignment_status": alignment["split_alignment_status"],
        "source_pretrained_alignment_status": alignment["source_pretrained_alignment_status"],
        "paper_metric_space": alignment["paper_metric_space"],
        "metric_space_current": str(raw.get("metric_space_current", alignment["current_metric_space"])),
        "metric_space_paper": str(raw.get("metric_space_paper", alignment["paper_metric_space"])),
        "paper_metric_aligned": bool(raw.get("paper_metric_aligned", False)),
        "inverse_transform_applied": bool(raw.get("inverse_transform_applied", False)),
        "metric_notes": str(raw.get("metric_notes", "")),
        "paper_split_reference": alignment["paper_split_reference"],
        "target_start_date": alignment["target_start_date"],
        "target_end_date": alignment["target_end_date"],
        "target_window_days": alignment["target_window_days"],
        "target_window_expected_days": alignment["target_window_expected_days"],
        "target_window_range_days": alignment["target_window_range_days"],
        "target_window_unique_days": alignment["target_window_unique_days"],
        "target_strict_paper_mode": alignment["target_strict_paper_mode"],
        "target_split_mode": alignment["target_split_mode"],
        "source_split_mode": alignment["source_split_mode"],
        "paper_pretrained_model_cap": alignment["paper_pretrained_model_cap"],
        "pretrained_model_count": alignment["actual_pretrained_model_count"],
        "requested_source_count": alignment["requested_source_count"],
        "actual_pretrained_model_count": alignment["actual_pretrained_model_count"],
        "rmse": float(raw["rmse"]),
        "accuracy": float(raw["accuracy"]),
        "prediction_shape": str(raw["prediction_shape"]),
        "alignment_notes": alignment["alignment_notes"],
        "error": "",
        "source_identification": source_identification,
        "feature_cols_final": list(feature_cols),
        "rfe_candidate_features": list(feature_cols),
        "rfe_selected_features": list(
            ((raw.get("meta", {}) or {}).get("selected_feature_cols", []))
            if isinstance(raw, dict)
            else []
        ),
        "signature_components": {
            "scenario": str(source_df.attrs.get("information_sharing_scenario", "")),
            "base_features": list(feature_cols),
            "static_features": list(source_df.attrs.get("signature_static_feature_cols", [])),
        },
    }


def _build_run_plan(
    methods: Sequence[str],
    protocol: Dict[str, Any],
    strict_paper_mode: bool,
) -> List[Tuple[str, int, str, str]]:
    plan: List[Tuple[str, int, str, str]] = []
    paper_counts = get_paper_source_counts(protocol)
    extended_counts = [] if strict_paper_mode else get_extended_source_counts(protocol)
    for method_name in methods:
        if method_name in {"No-TL", "SS-TL"}:
            plan.append((method_name, 1, "without_information_sharing", "paper"))
            continue
        for scenario in INFO_SHARING_SCENARIOS:
            effective_paper_counts = list(paper_counts)
            if strict_paper_mode and _enforce_strict_multi_source_topk(protocol):
                effective_paper_counts = [_strict_multi_source_topk(protocol)]
            for source_count in effective_paper_counts:
                plan.append((method_name, int(source_count), scenario, "paper"))
            for source_count in extended_counts:
                plan.append((method_name, int(source_count), scenario, "extended"))
    return plan


def _print_runtime_steps() -> None:
    print("[1/5] 检查系统架构...")
    print(f"Python: {sys.executable}")
    print(f"Python 版本: {sys.version.split()[0]}")
    print(f"系统架构: {platform.machine()}")
    print("[2/5] 准备共享虚拟环境（固定路径，避免项目搬家后重复下载）...")
    print("环境由启动器统一管理，当前直接执行实验脚本。")
    print("[3/5] 校验 Python 架构...")
    print(f"解释器架构: {platform.machine()}")
    print("[4/5] 安装依赖（仅首次）...")
    print("依赖检查由当前解释器环境负责。")
    print("[5/5] 启动实验脚本...")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full paper experiments with summary/full console mode.")
    parser.add_argument(
        "--verbose-mode",
        choices=["summary", "full"],
        default="summary",
        help="Console output mode. summary suppresses low-level logs and shows high-level progress with ETA.",
    )
    parser.add_argument(
        "--strict-paper-mode",
        action="store_true",
        help="Run only paper-track experiments and block all extended settings.",
    )
    parser.add_argument(
        "--strict-paper-split",
        action="store_true",
        help="Force strict paper split protocol (1-month observed + 6-month forecast) without fallback.",
    )
    return parser.parse_args()


def _build_error_row(
    dataset_name: str,
    method_name: str,
    source_count: int,
    information_sharing_scenario: str,
    protocol: Dict[str, Any],
    strict_paper_mode: bool,
    exc: Exception,
) -> Dict[str, Any]:
    requested_source_count = int(source_count) if method_name in MULTI_SOURCE_TL_METHODS else (1 if method_name == "SS-TL" else 0)
    alignment = build_alignment_fields(
        method_name=method_name,
        requested_source_count=requested_source_count,
        method_meta={},
        base_data=None,
        protocol=protocol,
    )
    return {
        "dataset": dataset_name,
        "method": method_name,
        "information_sharing": information_sharing_scenario,
        "source_count": int(source_count),
        "experiment_scope": alignment["experiment_scope"],
        "experiment_track": alignment["experiment_track"],
        "source_protocol_aligned": bool(alignment.get("source_protocol_aligned", False)),
        "strict_paper_mode": bool(strict_paper_mode),
        "alignment_status": alignment["alignment_status"],
        "metric_alignment_status": alignment["metric_alignment_status"],
        "split_alignment_status": alignment["split_alignment_status"],
        "source_pretrained_alignment_status": alignment["source_pretrained_alignment_status"],
        "paper_metric_space": alignment["paper_metric_space"],
        "metric_space_current": alignment["current_metric_space"],
        "metric_space_paper": alignment["paper_metric_space"],
        "paper_metric_aligned": False,
        "inverse_transform_applied": False,
        "metric_notes": "",
        "paper_split_reference": alignment["paper_split_reference"],
        "target_start_date": alignment["target_start_date"],
        "target_end_date": alignment["target_end_date"],
        "target_window_days": alignment["target_window_days"],
        "target_window_expected_days": alignment["target_window_expected_days"],
        "target_window_range_days": alignment["target_window_range_days"],
        "target_window_unique_days": alignment["target_window_unique_days"],
        "target_strict_paper_mode": alignment["target_strict_paper_mode"],
        "target_split_mode": alignment["target_split_mode"],
        "source_split_mode": alignment["source_split_mode"],
        "paper_pretrained_model_cap": alignment["paper_pretrained_model_cap"],
        "pretrained_model_count": alignment["actual_pretrained_model_count"],
        "requested_source_count": alignment["requested_source_count"],
        "actual_pretrained_model_count": alignment["actual_pretrained_model_count"],
        "rmse": np.nan,
        "accuracy": np.nan,
        "prediction_shape": "N/A",
        "alignment_notes": alignment["alignment_notes"],
        "error": f"{type(exc).__name__}: {exc}",
    }


def main() -> None:
    args = _parse_args()
    verbose_mode = str(args.verbose_mode).lower()

    set_verbose_mode(verbose_mode)
    setup_logging(log_level="WARNING" if verbose_mode == "summary" else "INFO", log_file=None)

    cfg = _load_config()
    protocol = load_paper_protocol(cfg)
    strict_paper_mode = resolve_strict_paper_mode(cfg, explicit=bool(args.strict_paper_mode))
    strict_paper_split = bool(
        args.strict_paper_split
        or strict_paper_mode
        or cfg.get("paper_reproduction", {}).get("strict_paper_split", False)
    )
    protocol["strict_paper_mode"] = strict_paper_mode
    protocol["paper_strict_mode"] = strict_paper_mode
    protocol.setdefault("metric_protocol", {})["strict_paper_metrics"] = bool(strict_paper_mode)
    cfg.setdefault("paper_reproduction", {})["strict_paper_mode"] = strict_paper_mode
    cfg["paper_reproduction"]["paper_strict_mode"] = strict_paper_mode
    cfg["paper_reproduction"]["strict_paper_split"] = strict_paper_split
    cfg["paper_reproduction"]["paper_strict_split"] = strict_paper_split
    cfg["paper_reproduction"].setdefault("metric_protocol", {})["strict_paper_metrics"] = bool(strict_paper_mode)
    validation = validate_paper_protocol_config(protocol=protocol, strict_paper_mode=strict_paper_mode)
    print(
        "[paper_protocol_validation] "
        f"status={validation['status']} strict_paper_mode={strict_paper_mode} "
        f"strict_paper_split={strict_paper_split} "
        f"failures={len(validation['failures'])} warnings={len(validation['warnings'])}"
    )
    for warning in validation["warnings"]:
        print(f"[paper_protocol_todo] {warning}")
    output_paths = get_results_output_paths(ROOT, protocol)
    if verbose_mode == "summary":
        _print_runtime_steps()
        print_pipeline_header()

    paper_records: List[Dict[str, Any]] = []
    extended_records: List[Dict[str, Any]] = []
    source_identification_records: List[Dict[str, Any]] = []

    dataset_run_plan = _build_run_plan(METHODS, protocol=protocol, strict_paper_mode=strict_paper_mode)
    total_runs = len(DATASETS) * len(dataset_run_plan)
    tracker = ExperimentProgressTracker(total_runs=max(1, total_runs))

    base_cache: Dict[str, Dict[str, pd.DataFrame]] = {}
    method_index = {name: idx for idx, name in enumerate(METHODS, start=1)}
    method_total = len(METHODS)
    run_index = 0

    for dataset_name in DATASETS:
        if dataset_name not in base_cache:
            base_cache[dataset_name] = prepare_base_data_for_experiments(
                dataset_name=dataset_name,
                data_path=cfg["dataset_paths"][dataset_name],
                config=cfg,
                verbose_mode=verbose_mode,
            )

        if verbose_mode == "summary":
            target_shape = str(tuple(base_cache[dataset_name]["target_df"].shape))
            source_unique = int(
                len(
                    base_cache[dataset_name]["source_df"][["entity_id", "item_id"]]
                    .drop_duplicates()
                )
            )
            print_dataset_header(dataset_name, target_shape, source_unique)

        for method_name, source_count, info_scenario, configured_track in dataset_run_plan:
            run_index += 1
            if verbose_mode == "summary":
                snapshot = tracker.update(current_dataset=dataset_name, current_method=method_name)
                print_global_progress(
                    current=run_index,
                    total=total_runs,
                    dataset_name=dataset_name,
                    method_name=method_name,
                    eta_seconds=snapshot.eta_seconds,
                )
                print_method_start(
                    method_index.get(method_name, 0),
                    method_total,
                    f"{method_name} (k={source_count}, scenario={info_scenario})",
                )
            else:
                print(
                    f"Running experiment: {dataset_name} - {method_name} "
                    f"(k={source_count}, scenario={info_scenario}, track={configured_track})"
                )

            try:
                record = run_experiment(
                    dataset_name=dataset_name,
                    method_name=method_name,
                    source_count=source_count,
                    information_sharing_scenario=info_scenario,
                    cfg=cfg,
                    protocol=protocol,
                    strict_paper_mode=strict_paper_mode,
                    verbose_mode=verbose_mode,
                    base_data=base_cache[dataset_name],
                )
                if record["experiment_track"] == "paper":
                    paper_records.append(record)
                else:
                    extended_records.append(record)
                source_identification_records.extend(record.get("source_identification", []))
                if verbose_mode == "summary":
                    print_method_result(
                        method_name=record["method"],
                        rmse=float(record["rmse"]),
                        accuracy=float(record["accuracy"]),
                    )
                else:
                    print(f"Finished: RMSE={record['rmse']:.6f}, Accuracy={record['accuracy']:.6f}")
            except Exception as exc:
                error_row = _build_error_row(
                    dataset_name=dataset_name,
                    method_name=method_name,
                    source_count=source_count,
                    information_sharing_scenario=info_scenario,
                    protocol=protocol,
                    strict_paper_mode=strict_paper_mode,
                    exc=exc,
                )
                if error_row["experiment_track"] == "paper":
                    paper_records.append(error_row)
                else:
                    extended_records.append(error_row)
                print("Finished: RMSE=nan, Accuracy=nan")
                print(f"Error: {error_row['error']}")
            finally:
                tracker.mark_completed()

    result_columns = [
        "dataset",
        "method",
        "information_sharing",
        "source_count",
        "experiment_scope",
        "experiment_track",
        "source_protocol_aligned",
        "strict_paper_mode",
        "alignment_status",
        "metric_alignment_status",
        "split_alignment_status",
        "source_pretrained_alignment_status",
        "paper_metric_space",
        "metric_space_current",
        "metric_space_paper",
        "paper_metric_aligned",
        "inverse_transform_applied",
        "metric_notes",
        "paper_split_reference",
        "target_start_date",
        "target_end_date",
        "target_window_days",
        "target_window_expected_days",
        "target_window_range_days",
        "target_window_unique_days",
        "target_strict_paper_mode",
        "target_split_mode",
        "source_split_mode",
        "paper_pretrained_model_cap",
        "pretrained_model_count",
        "requested_source_count",
        "actual_pretrained_model_count",
        "rmse",
        "accuracy",
        "prediction_shape",
        "alignment_notes",
        "error",
    ]

    paper_results_df = pd.DataFrame(
        paper_records,
        columns=result_columns,
    )
    extended_results_df = pd.DataFrame(
        extended_records,
        columns=[
            *result_columns,
        ],
    )

    output_paths["results_dir"].mkdir(parents=True, exist_ok=True)
    paper_results_df.to_csv(output_paths["paper_csv"], index=False, encoding="utf-8")
    # Backward compatibility for existing downstream scripts.
    if output_paths["paper_csv"] != output_paths["full_paper_csv"]:
        paper_results_df.to_csv(output_paths["full_paper_csv"], index=False, encoding="utf-8")
    extended_results_df.to_csv(output_paths["extended_csv"], index=False, encoding="utf-8")

    # Source identification audit report for Table 5/6 style verification.
    paper_alignment_dir = ROOT / "outputs" / "paper_alignment"
    paper_alignment_dir.mkdir(parents=True, exist_ok=True)
    source_report_csv = paper_alignment_dir / "source_identification_report.csv"
    source_report_json = paper_alignment_dir / "source_identification_report.json"
    source_report_df = pd.DataFrame(source_identification_records)
    if not source_report_df.empty:
        source_report_df.to_csv(source_report_csv, index=False, encoding="utf-8")
        source_report_json.write_text(
            json.dumps(source_identification_records, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    viz_report = run_result_visualization(
        csv_path=str(output_paths["paper_csv"]),
        output_dir=str(output_paths["reports_dir"]),
        method_order=["No-TL", "SS-TL", "MSWA-TL", "MSSB-TL", "MSML-TL", "MSML-TL-RFE"],
    )
    extended_viz_report = None
    if not extended_results_df.empty:
        extended_viz_report = run_result_visualization(
            csv_path=str(output_paths["extended_csv"]),
            output_dir=str(output_paths["reports_dir"]),
            method_order=["MSWA-TL", "MSSB-TL", "MSML-TL", "MSML-TL-RFE"],
        )

    if verbose_mode == "summary":
        print_final_summary(paper_results_df)
        print("\n结果文件")
        print(f"论文结果 CSV: {output_paths['paper_csv']}")
        print(f"扩展结果 CSV: {output_paths['extended_csv']}")
        print(f"表格: {viz_report['formatted_table_path']}")
        print(f"RMSE 图: {viz_report['rmse_plot_path']}")
        print(f"Accuracy 图: {viz_report['accuracy_plot_path']}")
        if not source_report_df.empty:
            print(f"Source identification 报告: {source_report_csv}")
        if extended_viz_report is not None:
            print(f"扩展表格: {extended_viz_report['formatted_table_path']}")
        print_completion()
    else:
        print("Full paper matrix experiments completed.")
        print("Paper Results CSV Path:")
        print(str(output_paths["paper_csv"]))
        print("Extended Results CSV Path:")
        print(str(output_paths["extended_csv"]))
        print("Formatted Ranking Table Path:")
        print(viz_report["formatted_table_path"])
        print("RMSE Plot Path:")
        print(viz_report["rmse_plot_path"])
        print("Accuracy Plot Path:")
        print(viz_report["accuracy_plot_path"])


if __name__ == "__main__":
    main()
