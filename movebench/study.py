from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from movebench import evaluation, paths
from movebench.datasets import rasters, step_candidates, steps
from movebench.features.config import SamplerConfig, load_sampler_config
from movebench.geometry import DEFAULT_OUTPUT_HW
from movebench.layers import REGISTRY
from movebench.layers.config import _format_slug_duration, load_layers_config
from movebench.layers.plan import LayerPlan
from movebench.layers.selection import select_band_ids, selection_tokens, subset_plan
from movebench.release import LATEST_RELEASE, load_release, release_layer_registry
from movebench.trajectories import (
    SET_COL,
    canonicalize_split_key,
    fit_interval_step_support,
    load_step_rows,
    load_trajectories_csv,
    select_raster_download_rows,
)

MINI_STUDIES: tuple[str, ...] = (
    "forrest2024_buffalo",
    "bellan_48c93576",
    "garthe_ae7b0b8c",
    "aikens2024_pronghorn",
    "costa2024_elephant_seals",
    "acacio_967b7813",
    "bartlambrooks_c9b4f9b5",
    "lago_8b91498b",
    "bildstein_b6a0d056",
    "bastillerousseau_9eaf99f2_chelonoidis_porteri",
)

# animals needing marine covariates -- any study that intersects the sea -- includes many birds 
MARINE_STUDIES: tuple[str, ...] = (
    "borrmann_7528b6f8",
    "buitendijk_8318572a_anser_albifrons",
    "buitendijk_8318572a_anser_anser",
    "buitendijk_8318572a_branta_leucopsis",
    "byholm_10bb3544",
    "byholm_aae3de22",
    "cabot_2769c15e",
    "cruz_b118f49f",
    "eby_c5d8e38f",
    "fifield_4362d62f",
    "garthe_335a3479",
    "garthe_ae7b0b8c",
    "geary_a398b445",
    "griffin_644e46c6",
    "hays_bd9f2614_eretmochelys_imbricata",
    "hays_df53968d",
    "ilyashenko_e82ecc51",
    "irvine_4c7988df",
    "irvine_a6f0c2e4",
    "jeglinski_12a063ce",
    "Kays_c8aac319_raw_merged",
    "Kikillus_75d6171c_raw_merged",
    "kolzsch_22d42221_2e9dace9_all",
    "kolzsch_a61cb8c5_anser_brachyrhynchus",
    "kolzsch_a61cb8c5_branta_leucopsis",
    "lago_8b91498b",
    "lamb_cec3bcf7",
    "lidgard_1a65b7b8",
    "mallory_91804022",
    "matthes_316cff40",
    "mcconnell_48f3a4ac",
    "padget_12d8637e",
    "patricio_c2bfb336",
    "pezzo_2f7d3d21",
    "piironen_cd62a27e",
    "ronconi_4f193d93",
    "ronconi_70744563",
    "schwemmer_aa260e37",
    "setyawan_0425c92c",
    "toivonen_338388ea",
    "warwickevans_8e78d67d",
    "costa2024_elephant_seals",
    "dentremont_831030a3",
    "klappstein2024_smoothssf_data_petrel",
    "skrabal_a8224f36",
    "vantoor_1111b046_anas_platyrhynchos",
    "vantoor_86f824b7",
    "vanderjeugd_181634a2",
    "wilson2018_sea_lion_telemetry",
    "zydelis_346009bb",
)

NAMED_STUDY_SETS: dict[str, tuple[str, ...]] = {
    "mini": MINI_STUDIES,
    "marine": MARINE_STUDIES,
}


def normalize_split_keys(split_keys: list[object]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in split_keys:
        split = canonicalize_split_key(raw)
        if not split or split == "unused" or split in seen:
            continue
        out.append(split)
        seen.add(split)
    return out


def _list_available_studies(data_root: str | Path | None = None) -> list[str]:
    root = paths.studies_root(root=data_root)
    if not root.exists():
        return []
    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def is_named_study_set(
    name: str,
    *,
    release: str | None = LATEST_RELEASE,
    data_root: str | Path | None = None,
) -> bool:
    named_sets = NAMED_STUDY_SETS
    if release is not None:
        _, definition = load_release(release, data_root=data_root)
        named_sets = definition.get("named_sets", {})
    return str(name).strip().lower() in named_sets


def resolve_study_selection(
    selection: str | list[str] | None,
    *,
    release: str | None = LATEST_RELEASE,
    data_root: str | Path | None = None,
) -> list[str]:
    if release is None:
        available = _list_available_studies(data_root)
        named_sets = NAMED_STUDY_SETS
    else:
        _, definition = load_release(release, data_root=data_root)
        available = definition["studies"]
        named_sets = definition.get("named_sets", {})
    available_set = set(available)
    tokens = selection_tokens(selection)
    if not tokens:
        studies = list(available)
    else:
        studies = []
        seen: set[str] = set()
        for token in tokens:
            key = token.lower()
            if key == "all":
                candidates = available
            elif key in named_sets:
                candidates = [
                    study_id
                    for study_id in named_sets[key]
                    if study_id in available_set
                ]
            else:
                candidates = [token]
            for study_id in candidates:
                if study_id in seen:
                    continue
                studies.append(study_id)
                seen.add(study_id)
    if not studies:
        raise ValueError(
            "No studies resolved. "
            f"Expected studies under: {paths.studies_root(root=data_root, release=release)} "
            "(override with env MOVEBENCH_DATA_ROOT or config.env)."
        )
    if release is not None:
        unknown = sorted(set(studies) - available_set)
        if unknown:
            raise ValueError(f"Studies not in release {release!r}: {unknown}")
    return studies


def _build_split_inventory(split_keys: list[object]) -> dict[str, object]:
    ordered = normalize_split_keys(list(split_keys))
    held_out = [split for split in ordered if split != "train"]
    return {
        "has_train": "train" in ordered,
        "split_keys": ordered,
        "held_out_splits": held_out,
    }


def _manifest_split_keys_from_count_fields(
    trajectories: dict[str, object],
) -> list[str] | None:
    raw_split_keys: list[str] = []
    for key, value in trajectories.items():
        key_str = str(key)
        if not key_str.startswith("n_"):
            continue
        raw_split = canonicalize_split_key(key_str[2:])
        if raw_split in {"", "points", "individuals"}:
            continue
        if int(value or 0) <= 0:
            continue
        raw_split_keys.append(raw_split)

    if not raw_split_keys:
        return None

    ordered = [split for split in raw_split_keys if split != "train"]
    if "train" in raw_split_keys:
        ordered.insert(0, "train")
    return ordered


@dataclass(frozen=True)
class Study:
    study_id: str
    release: str | None = LATEST_RELEASE
    data_root: str | Path | None = None

    def __post_init__(self) -> None:
        if self.release is not None:
            _, definition = load_release(self.release, data_root=self.data_root)
            if self.study_id not in definition["studies"]:
                raise ValueError(
                    f"Study {self.study_id!r} is not in release {self.release!r}"
                )
        sd = self.study_dir
        if not sd.exists():
            raise FileNotFoundError(f"Study directory not found: {sd}")
        traj = sd / "trajectories.csv"
        if not traj.exists():
            raise FileNotFoundError(f"Study trajectories.csv not found: {traj}")

    @property
    def study_dir(self) -> Path:
        return paths.study_dir(self.study_id, root=self.data_root, release=self.release)

    @property
    def trajectories_path(self) -> Path:
        return self.study_dir / "trajectories.csv"

    @property
    def manifest_path(self) -> Path:
        return self.study_dir / "manifest.json"

    @classmethod
    def list_available(
        cls,
        *,
        release: str | None = LATEST_RELEASE,
        data_root: str | Path | None = None,
    ) -> list[str]:
        """List release studies, or installed studies for unversioned data."""
        if release is None:
            return _list_available_studies(data_root)
        _, definition = load_release(release, data_root=data_root)
        return list(definition["studies"])

    def split_inventory(self) -> dict[str, object]:
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            trajectories = manifest.get("trajectories", {})
            if not isinstance(trajectories, dict):
                raise ValueError(
                    f"Study manifest missing trajectories metadata: {self.manifest_path}"
                )

            split_keys = trajectories.get("split_keys")
            if split_keys is not None:
                return _build_split_inventory(split_keys)

            split_counts = trajectories.get("split_counts")
            if isinstance(split_counts, dict):
                filtered = [
                    str(split)
                    for split, count in split_counts.items()
                    if int(count or 0) > 0
                ]
                return _build_split_inventory(filtered)

            manifest_split_keys = _manifest_split_keys_from_count_fields(trajectories)
            if manifest_split_keys is not None:
                return _build_split_inventory(manifest_split_keys)

        df = load_trajectories_csv(self.trajectories_path)
        if SET_COL not in df.columns:
            return _build_split_inventory([])
        split_keys = (
            df[SET_COL].dropna().astype(str).drop_duplicates().tolist()
        )
        return _build_split_inventory(split_keys)

    def layer_plan(
        self,
        layers_config: str | Path | None = None,
        *,
        timescale: str = "1h",
    ) -> LayerPlan:
        definition = None
        if self.release is not None:
            config_dir, definition = load_release(
                self.release, data_root=self.data_root
            )
        if layers_config is None:
            if self.release is None:
                layers_config = "configs/layers/all.yaml"
                if timescale != "1h":
                    prefix = (
                        "all_ae_plus_marine" if self.study_id in MARINE_STUDIES else "all_ae"
                    )
                    layers_config = f"configs/layers/{prefix}_{timescale}_{timescale}.yaml"
            else:
                settings = definition["timescales"][timescale]
                marine = definition.get("named_sets", {}).get("marine", [])
                key = "marine_layers_config" if self.study_id in marine else "layers_config"
                layers_config = config_dir / settings[key]
        cfg = load_layers_config(layers_config)
        return release_layer_registry(definition).resolve(cfg)

    def layer_io(
        self, layers_config: str | Path | None = None, *, timescale: str = "1h"
    ):
        from movebench.layers.io import LayerIO

        plan = self.layer_plan(layers_config, timescale=timescale)
        return LayerIO(study_dir=self.study_dir, plan=plan)

    def _load_sampler(
        self, sampler_config: str | Path | SamplerConfig | None
    ) -> SamplerConfig:
        if sampler_config is None:
            if self.release is None:
                sampler_config = "configs/samplers/issf_defaults.yaml"
            else:
                config_dir, definition = load_release(
                    self.release, data_root=self.data_root
                )
                sampler_config = config_dir / definition["sampler_config"]
        if isinstance(sampler_config, SamplerConfig):
            return sampler_config
        return load_sampler_config(sampler_config)

    def _require_editable(self) -> None:
        if self.release is not None:
            _, definition = load_release(self.release, data_root=self.data_root)
            if definition["status"] != "draft":
                raise ValueError(
                    "Preparing data requires a draft release or Study(..., release=None)."
                )

    def download_rasters(
        self,
        *,
        layers_config: str | Path = "configs/layers/all.yaml",
        splits: list[str] | None = None,
        n_workers: int = 16,
        skip_existing: bool = True,
    ) -> dict:
        self._require_editable()
        from movebench.layers import download as mb2dl

        cfg = load_layers_config(layers_config)
        plan = REGISTRY.resolve(cfg)

        df = load_trajectories_csv(self.trajectories_path)
        train_df = df[df[SET_COL] == "train"].copy()
        if len(train_df) == 0:
            raise ValueError(
                "No training data found (set=='train'); cannot compute buffer"
            )
        step = plan.step_spec
        support = fit_interval_step_support(
            train_df,
            step_time_s=int(step.step_time_s),
            gap_q=float(step.gap_q),
            step_q=float(step.step_q),
            max_step_q=float(step.max_step_q),
            step_multiplier=float(step.step_multiplier),
        )
        extent_buffer_m = float(support.max_step_length_m)
        resolution_buffer_m = float(extent_buffer_m)

        if splits is None:
            splits = list(self.split_inventory()["split_keys"])
            if not splits:
                splits = sorted(df[SET_COL].dropna().unique().tolist())
        else:
            splits = [canonicalize_split_key(split) for split in splits]
        download_df = select_raster_download_rows(
            df,
            splits=splits,
            step_spec=plan.step_spec,
            support=support,
        )

        clamp = cfg.raster_params["scale_clamp"]
        min_pixels = int(clamp["min_pixels"])
        max_pixels = int(clamp["max_pixels"])
        px_per_side = int(cfg.raster_params["tiles"]["px_per_side"])

        if len(download_df) == 0:
            return {
                "rasters_hash": plan.rasters_hash,
                "buffer_m": extent_buffer_m,
                "resolution_buffer_m": resolution_buffer_m,
                "extent_buffer_m": extent_buffer_m,
                "chips": {
                    "total_points": 0,
                    "downloaded": 0,
                    "existing": 0,
                    "failed": 0,
                    "failures": [],
                },
                "tiles": {},
            }

        chip_stats = mb2dl.download_chips(
            download_df,
            study_dir=self.study_dir,
            plan=plan,
            resolution_buffer_m=resolution_buffer_m,
            extent_buffer_m=extent_buffer_m,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            splits=splits,
            n_workers=n_workers,
            skip_existing=skip_existing,
        )
        tile_stats = mb2dl.download_tiles(
            download_df,
            study_dir=self.study_dir,
            plan=plan,
            resolution_buffer_m=resolution_buffer_m,
            extent_buffer_m=extent_buffer_m,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            px_per_side=px_per_side,
            n_workers=n_workers,
            skip_existing=skip_existing,
        )

        return {
            "rasters_hash": plan.rasters_hash,
            "buffer_m": extent_buffer_m,
            "resolution_buffer_m": resolution_buffer_m,
            "extent_buffer_m": extent_buffer_m,
            "chips": chip_stats,
            "tiles": tile_stats,
        }

    def extract_point_features(
        self,
        *,
        layers_config: str | Path = "configs/layers/all.yaml",
        sampler_config: str | Path | SamplerConfig = "configs/samplers/issf_defaults.yaml",
        splits: list[str] | None = None,
        n_workers: int = 16,
        skip_existing: bool = True,
    ) -> dict:
        self._require_editable()
        from movebench.features.points import extract_point_feature_stores

        plan = self.layer_plan(layers_config)
        sampler = self._load_sampler(sampler_config)
        if splits is None:
            splits = list(self.split_inventory()["split_keys"])
        else:
            splits = [canonicalize_split_key(split) for split in splits]
        return extract_point_feature_stores(
            study_id=self.study_id,
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            plan=plan,
            sampler_config=sampler,
            splits=splits,
            n_workers=n_workers,
            skip_existing=skip_existing,
        )

    def _step_settings(
        self, timescale: str, *, split: str | None = None
    ) -> tuple[LayerPlan, tuple[int, int]]:
        output_hw = DEFAULT_OUTPUT_HW
        if self.release is not None:
            preparation = json.loads(self.manifest_path.read_text())["preparation"][
                timescale
            ]
            if preparation["status"] == "unsupported":
                raise ValueError(
                    f"Study {self.study_id!r} does not support timescale={timescale!r}: "
                    f"{preparation['reason']}"
                )
            if split is not None and preparation["split_counts"].get(split, 0) == 0:
                raise ValueError(
                    f"No forecast steps for study={self.study_id!r}, "
                    f"timescale={timescale!r}, split={split!r}"
                )
            _, definition = load_release(self.release, data_root=self.data_root)
            output_hw = tuple(
                definition["timescales"][timescale].get("output_hw", DEFAULT_OUTPUT_HW)
            )
        return self.layer_plan(timescale=timescale), output_hw

    def evaluate(self, predictions: dict[str, object], *, timescale: str, split: str):
        """Return per-step energy scores and summary metrics without writing files."""
        split = canonicalize_split_key(split)
        plan, output_hw = self._step_settings(timescale)
        rows, support = load_step_rows(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            split=split,
            step_spec=plan.step_spec,
            prepared_timescale=timescale if self.release is not None else None,
        )
        return evaluation.evaluate(
            predictions, steps=rows, split=split, output_hw=output_hw,
            support_buffer_m=support.max_step_length_m,
        )

    def step_loader(
        self,
        timescale: str,
        *,
        split: str = "train",
        batch_size: int = 256,
        shuffle: bool | None = None,
        num_workers: int = 0,
    ):
        """Load forecast starts and observed endpoints without environmental data.

        Released studies use their saved steps. Unversioned studies select within
        the requested split. By default, only training steps are shuffled.
        """
        split = canonicalize_split_key(split)
        plan, output_hw = self._step_settings(timescale, split=split)
        dataset = steps.StepDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            split=split,
            step_spec=plan.step_spec,
            output_hw=output_hw,
            prepared_timescale=timescale if self.release is not None else None,
        )
        if len(dataset) == 0:
            raise ValueError(
                f"No forecast steps for study={self.study_id!r}, "
                f"timescale={timescale!r}, split={split!r}"
            )
        if shuffle is None:
            shuffle = split == "train"
        return steps.step_loader(
            dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
        )

    def raster_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        mode: str = "points",
        output_hw: tuple[int, int] = DEFAULT_OUTPUT_HW,
        normalize: bool = True,
        selected_splits: list[str] | None = None,
    ):
        plan = self.layer_plan(layers_config, timescale=timescale)
        sampler = (
            None
            if sampler_config is None and self.release is None
            else self._load_sampler(sampler_config)
        )
        return rasters.RasterDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            split=split,
            plan=plan,
            sampler_config=sampler,
            mode=mode,
            output_hw=output_hw,
            normalize=normalize,
            selected_splits=selected_splits,
            prepared_timescale=(
                _format_slug_duration(plan.step_spec.step_time_s)
                if self.release is not None and mode == "steps"
                else None
            ),
        )

    def deepssf_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        output_hw: tuple[int, int] = DEFAULT_OUTPUT_HW,
        normalize: bool = True,
        selected_splits: list[str] | None = None,
    ):
        from movebench.datasets.deepssf import DeepSSFDataset

        rasters = self.raster_dataset(
            split=split,
            layers_config=layers_config,
            sampler_config=self._load_sampler(sampler_config),
            timescale=timescale,
            mode="steps",
            output_hw=output_hw,
            normalize=normalize,
            selected_splits=selected_splits,
        )
        return DeepSSFDataset(rasters)

    def moveformer_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        context_splits: list[str] | None = None,
        max_len: int = 500,
        min_len: int = 2,
        normalize_env: bool = True,
        require_normalization_stats: bool = False,
        subset_band_ids: list[str] | None = None,
    ):
        from movebench.datasets.moveformer import MoveFormerPointStoreDataset

        plan = self.layer_plan(layers_config, timescale=timescale)
        sampler = self._load_sampler(sampler_config)
        return MoveFormerPointStoreDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            plan=plan,
            sampler_config=sampler,
            split=split,
            context_splits=context_splits,
            max_len=max_len,
            min_len=min_len,
            normalize_env=normalize_env,
            require_normalization_stats=require_normalization_stats,
            subset_band_ids=subset_band_ids,
        )

    def _select_band_ids(self, plan: LayerPlan, layers: str | list[str] | None) -> list[str]:
        marine_studies = MARINE_STUDIES
        if self.release is not None:
            _, definition = load_release(self.release, data_root=self.data_root)
            marine_studies = definition.get("named_sets", {}).get("marine", [])
        return select_band_ids(plan, layers, marine=self.study_id in marine_studies)

    def step_candidate_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        normalize_env: bool = True,
        subset_env_layers: list[str] | None = None,
        subset_band_ids: list[str] | None = None,
        normalize_movement: bool = True,
        include_time: bool = False,
        include_observed_endpoint: bool = True,
        movement_stats: dict[str, float] | None = None,
    ):
        if subset_env_layers is not None and subset_band_ids is not None:
            raise ValueError("Pass at most one of subset_env_layers or subset_band_ids")
        plan = self.layer_plan(layers_config, timescale=timescale)
        if subset_env_layers is not None:
            subset_band_ids = self._select_band_ids(plan, subset_env_layers)
        sampler = self._load_sampler(sampler_config)
        return step_candidates.StepCandidateDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            plan=plan,
            sampler_config=sampler,
            split=split,
            normalize_env=normalize_env,
            subset_band_ids=subset_band_ids,
            normalize_movement=normalize_movement,
            include_time=include_time,
            include_observed_endpoint=include_observed_endpoint,
            movement_stats=movement_stats,
            prepared_timescale=(
                _format_slug_duration(plan.step_spec.step_time_s)
                if self.release is not None else None
            ),
        )

    def step_candidate_loader(
        self,
        timescale: str,
        *,
        layers: str | list[str] | None = None,
        split: str = "train",
        batch_size: int = 256,
        shuffle: bool | None = None,
        num_workers: int = 0,
        normalize_env: bool = True,
        normalize_movement: bool = True,
        include_time: bool = False,
        include_observed_endpoint: bool = True,
    ):
        """Load steps and stored candidate features.

        The observed endpoint is last when included. Set
        include_observed_endpoint=False for forecasting or energy scoring.
        Ground-truth step metadata remains available in either case.
        """
        split = canonicalize_split_key(split)
        plan, _ = self._step_settings(timescale, split=split)
        dataset = self.step_candidate_dataset(
            timescale=timescale,
            split=split,
            subset_band_ids=self._select_band_ids(plan, layers),
            normalize_env=normalize_env,
            normalize_movement=normalize_movement,
            include_time=include_time,
            include_observed_endpoint=include_observed_endpoint,
        )
        if len(dataset) == 0:
            raise ValueError(
                f"No forecast steps for study={self.study_id!r}, "
                f"timescale={timescale!r}, split={split!r}"
            )
        if shuffle is None:
            shuffle = split == "train"
        return step_candidates.step_candidate_loader(
            dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
            device=torch.device("cpu"),
        )

    def step_raster_loader(
        self,
        timescale: str,
        *,
        layers: str | list[str] | None,
        split: str = "train",
        batch_size: int = 256,
        shuffle: bool | None = None,
        num_workers: int = 0,
        normalize_env: bool = True,
    ):
        """Load step metadata, environmental grids, and observed endpoint targets.

        Select at least one environmental layer. By default, only training steps
        are shuffled. Released studies use their saved steps.
        """
        split = canonicalize_split_key(split)
        plan, output_hw = self._step_settings(timescale, split=split)
        band_ids = self._select_band_ids(plan, layers)
        if not band_ids:
            raise ValueError("step_raster_loader requires at least one environmental layer")
        _, plan = subset_plan(plan, band_ids)
        reader = rasters.RasterDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            split=split,
            plan=plan,
            sampler_config=self._load_sampler(None),
            output_hw=output_hw,
            normalize=normalize_env,
            mode="steps",
            prepared_timescale=timescale if self.release is not None else None,
        )
        dataset = rasters.StepRasterDataset(reader, include_env=True)
        if shuffle is None:
            shuffle = split == "train"
        return rasters.make_grid_loader(
            dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
            device=torch.device("cpu"),
        )

    def compute_normalization_vals(
        self,
        *,
        from_: str = "points",
        layers_config: str | Path = "configs/layers/all.yaml",
        sampler_config: str | Path | SamplerConfig = "configs/samplers/issf_defaults.yaml",
        split: str = "train",
        skip_existing: bool = True,
    ) -> dict:
        self._require_editable()
        from movebench.features.normalization import compute_points_normalization_stats

        if from_ != "points":
            raise NotImplementedError(
                f"Unsupported from_={from_!r}. Only 'points' is implemented."
            )
        plan = self.layer_plan(layers_config)
        sampler = self._load_sampler(sampler_config)
        return compute_points_normalization_stats(
            study_dir=self.study_dir,
            plan=plan,
            sampler_config=sampler,
            split=split,
            skip_existing=skip_existing,
        )
