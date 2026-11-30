from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from movebench.features.config import SamplerConfig
from movebench.features.manifest import read_manifest, utc_now_iso
from movebench.features.points import (
    PointStoreReader,
    load_point_store_manifest,
    point_store_dir,
    point_store_train_stats_path,
    resolve_sampler_hash,
)
from movebench.geometry import LOCAL_GEOMETRY
from movebench.layers.plan import LayerPlan


def movement_stats_from_reader(reader: PointStoreReader) -> dict[str, float]:
    sl_sum = 0.0
    sl_sumsq = 0.0
    log_sum = 0.0
    log_sumsq = 0.0
    cos_sum = 0.0
    cos_sumsq = 0.0
    count = 0
    for block in reader.iter_row_blocks(
        band_ids=None,
        shared_keys=["step_length_m", "turn_angle_rad"],
        block_size=2048,
    ):
        sl = block["step_length_m"][:, -1].to(dtype=torch.float64)
        ta = block["turn_angle_rad"][:, -1].to(dtype=torch.float64)
        log_sl = torch.log(sl + 1e-8)
        cos_ta = torch.cos(ta)
        sl_sum += float(sl.sum().item())
        sl_sumsq += float((sl * sl).sum().item())
        log_sum += float(log_sl.sum().item())
        log_sumsq += float((log_sl * log_sl).sum().item())
        cos_sum += float(cos_ta.sum().item())
        cos_sumsq += float((cos_ta * cos_ta).sum().item())
        count += int(sl.shape[0])
    if count == 0:
        raise ValueError("Cannot compute movement stats from an empty point store")

    def _finalize(total: float, total_sq: float) -> tuple[float, float]:
        mean = total / float(count)
        var = (total_sq / float(count)) - (mean * mean)
        std = math.sqrt(max(var, 0.0))
        if not math.isfinite(std) or std < 1e-8:
            std = 1.0
        return float(mean), float(std)

    sl_mean, sl_std = _finalize(sl_sum, sl_sumsq)
    log_sl_mean, log_sl_std = _finalize(log_sum, log_sumsq)
    cos_ta_mean, cos_ta_std = _finalize(cos_sum, cos_sumsq)
    return {
        "sl_mean": sl_mean,
        "sl_std": sl_std,
        "log_sl_mean": log_sl_mean,
        "log_sl_std": log_sl_std,
        "cos_ta_mean": cos_ta_mean,
        "cos_ta_std": cos_ta_std,
    }


def load_movement_stats(
    *, study_dir: Path, rasters_hash: str, sampler_hash: str
) -> dict[str, float]:
    stats_path = point_store_train_stats_path(
        study_dir=study_dir, rasters_hash=rasters_hash, sampler_hash=sampler_hash
    )
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8")).get("movement_stats")
        if stats is not None:
            return stats
    store_dir, manifest = load_point_store_manifest(
        study_dir=study_dir,
        split="train",
        rasters_hash=rasters_hash,
        sampler_hash=sampler_hash,
    )
    with PointStoreReader(store_dir=store_dir, manifest=manifest) as reader:
        return movement_stats_from_reader(reader)


def load_points_normalization_mean_std(
    *,
    study_dir: Path,
    plan: LayerPlan,
    sampler_config: SamplerConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    study_dir = Path(study_dir)
    sampler_hash = resolve_sampler_hash(sampler_config)
    stats_path = point_store_train_stats_path(
        study_dir=study_dir,
        rasters_hash=str(plan.rasters_hash),
        sampler_hash=str(sampler_hash),
    )
    if not stats_path.exists():
        raise FileNotFoundError(
            "Normalization stats not found. Run "
            "Study.compute_normalization_vals(from_='points', ...) first. "
            f"Expected: {stats_path}"
        )

    with open(stats_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if str(payload.get("schema_version")) != "4":
        raise ValueError(f"Unsupported normalization schema in {stats_path}")
    if payload.get("geometry") != LOCAL_GEOMETRY:
        raise ValueError(f"Unsupported normalization geometry in {stats_path}")
    if payload.get("rasters_hash") != str(plan.rasters_hash):
        raise ValueError(f"Normalization rasters_hash mismatch in {stats_path}")
    if payload.get("sampler_hash") != str(sampler_hash):
        raise ValueError(f"Normalization sampler_hash mismatch in {stats_path}")
    band_stats: dict[str, Any] = dict(payload.get("band_stats", {}))

    mean = torch.zeros(int(plan.num_channels()), dtype=torch.float32)
    std = torch.ones(int(plan.num_channels()), dtype=torch.float32)
    for idx, channel in enumerate(plan.channels):
        if not channel.normalize:
            continue
        stats = band_stats.get(channel.band_id)
        if stats is None:
            raise ValueError(
                f"Missing normalization stats for band_id={channel.band_id!r} in {stats_path}"
            )
        mean[idx] = float(stats["mean"])
        value = float(stats["std"])
        if not math.isfinite(value) or value < 1e-8:
            value = 1.0
        std[idx] = value
    return mean, std


def compute_points_normalization_stats(
    *,
    study_dir: Path,
    plan: LayerPlan,
    sampler_config: SamplerConfig,
    split: str = "train",
    skip_existing: bool = True,
) -> dict[str, Any]:
    study_dir = Path(study_dir)
    split = str(split)
    if split != "train":
        raise ValueError("Point normalization stats are stored only for split='train'")

    sampler_hash = resolve_sampler_hash(sampler_config)
    store_dir = point_store_dir(
        study_dir=study_dir,
        split="train",
        rasters_hash=str(plan.rasters_hash),
        sampler_hash=str(sampler_hash),
    )
    manifest_path = store_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")
    manifest = read_manifest(manifest_path)
    reader = PointStoreReader(store_dir=store_dir, manifest=manifest)

    stats_path = point_store_train_stats_path(
        study_dir=study_dir,
        rasters_hash=str(plan.rasters_hash),
        sampler_hash=str(sampler_hash),
    )
    existing: dict[str, Any] = {}
    band_stats: dict[str, dict[str, Any]] = {}
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        band_stats = {
            str(key): dict(value) for key, value in existing.get("band_stats", {}).items()
        }

    wanted = [
        channel.band_id
        for channel in plan.channels
        if channel.normalize and channel.band_id in manifest.bands
    ]
    if skip_existing:
        wanted = [band_id for band_id in wanted if band_id not in band_stats]

    if wanted:
        sums = torch.zeros(len(wanted), dtype=torch.float64)
        sumsq = torch.zeros(len(wanted), dtype=torch.float64)
        counts = torch.zeros(len(wanted), dtype=torch.float64)
        for block in reader.iter_row_blocks(
            band_ids=wanted,
            shared_keys=[],
            block_size=2048,
        ):
            env = block["env"].to(dtype=torch.float64)
            valid = block["valid"].to(dtype=torch.float64)
            sums += (env * valid).sum(dim=(0, 2))
            sumsq += (env * env * valid).sum(dim=(0, 2))
            counts += valid.sum(dim=(0, 2))

        for idx, band_id in enumerate(wanted):
            count = int(counts[idx].item())
            if count == 0:
                mean = 0.0
                std = 1.0
            else:
                mean = float((sums[idx] / counts[idx]).item())
                var = float((sumsq[idx] / counts[idx]).item()) - (mean * mean)
                std = math.sqrt(max(var, 0.0))
                if not math.isfinite(std) or std < 1e-8:
                    std = 1.0
            band_stats[band_id] = {"mean": mean, "std": std, "count": count}

    stats = {
        "schema_version": "4",
        "created_at": utc_now_iso(),
        "source": "points",
        "geometry": LOCAL_GEOMETRY,
        "source_split": "train",
        "scope": "all_candidates",
        "ddof": 0,
        "rasters_hash": str(plan.rasters_hash),
        "sampler_hash": str(sampler_hash),
        "band_stats": band_stats,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
    return {
        "status": "existing" if existing and not wanted else "written",
        "stats_path": str(stats_path),
        "rasters_hash": str(plan.rasters_hash),
        "sampler_hash": str(sampler_hash),
        "n_bands_normalized": int(len(band_stats)),
    }
