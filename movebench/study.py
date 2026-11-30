from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from movebench import paths
from movebench.features.config import SamplerConfig, load_sampler_config
from movebench.layers import REGISTRY
from movebench.layers.config import _format_slug_duration, load_layers_config
from movebench.layers.plan import LayerPlan
from movebench.release import LATEST_RELEASE, load_release, release_layer_registry
from movebench.trajectories import (
    SET_COL,
    canonicalize_split_key,
    fit_interval_step_support,
    load_trajectories_csv,
    select_raster_download_rows,
)

MINI_STUDIES: tuple[str, ...] = (
    "forrest2024_buffalo",
    "Bellan_48c93576_raw_merged",
    "Garthe_ae7b0b8c_raw_merged",
    "aikens2024_pronghorn",
    "costa2024_elephant_seals",
    "Accio_967b7813_raw_merged",
    "BartlamBrooks_c9b4f9b5_raw_merged",
    "Lago_8b91498b_raw_merged",
    "Bildstein_b6a0d056_raw_merged",
    "BastilleRousseau_9eaf99f2_raw_merged_Chelonoidis_porteri",
)

# animals needing marine covariates -- any study that intersects the sea -- includes many birds 
MARINE_STUDIES: tuple[str, ...] = (
    "Borrmann_7528b6f8_raw_merged",
    "Buitendijk_8318572a_raw_merged_Anser_albifrons",
    "Buitendijk_8318572a_raw_merged_Anser_anser",
    "Buitendijk_8318572a_raw_merged_Branta_leucopsis",
    "Byholm_10bb3544_raw_merged",
    "Byholm_aae3de22_raw_merged",
    "Cabot_2769c15e_raw_merged",
    "Cruz_b118f49f_raw_merged",
    "Eby_c5d8e38f_raw_merged",
    "Fifield_4362d62f_raw_merged",
    "Garthe_335a3479_raw_merged",
    "Garthe_ae7b0b8c_raw_merged",
    "Geary_a398b445_raw_merged",
    "Griffin_644e46c6_raw_merged",
    "Hays_bd9f2614_raw_merged_Eretmochelys_imbricata",
    "Hays_df53968d_raw_merged",
    "Ilyashenko_e82ecc51_raw_merged",
    "Irvine_4c7988df_raw_merged",
    "Irvine_a6f0c2e4_raw_merged",
    "Jeglinski_12a063ce_raw_merged",
    "Kays_c8aac319_raw_merged",
    "Kikillus_75d6171c_raw_merged",
    "Klzsch_22d42221_2e9dace9_all",
    "Klzsch_a61cb8c5_raw_merged_Anser_brachyrhynchus",
    "Klzsch_a61cb8c5_raw_merged_Branta_leucopsis",
    "Lago_8b91498b_raw_merged",
    "Lamb_cec3bcf7_raw_merged",
    "Lidgard_1a65b7b8_raw_merged",
    "Mallory_91804022_raw_merged",
    "Matthes_316cff40_raw_merged",
    "McConnell_48f3a4ac_raw_merged",
    "Padget_12d8637e_raw_merged",
    "Patrcio_c2bfb336_raw_merged",
    "Pezzo_2f7d3d21_raw_merged",
    "Piironen_cd62a27e_raw_merged",
    "Ronconi_4f193d93_raw_merged",
    "Ronconi_70744563_raw_merged",
    "Schwemmer_aa260e37_raw_merged",
    "Setyawan_0425c92c_raw_merged",
    "Toivonen_338388ea_raw_merged",
    "WarwickEvans_8e78d67d_raw_merged",
    "costa2024_elephant_seals",
    "dEntremont_831030a3_raw_merged",
    "klappstein2024_smoothSSF_data_petrel",
    "krbal_a8224f36_raw_merged",
    "vanToor_1111b046_raw_merged_Anas_platyrhynchos",
    "vanToor_86f824b7_raw_merged",
    "vanderJeugd_181634a2_raw_merged",
    "wilson2018_sea_lion_telemetry",
    "ydelis_346009bb_raw_merged",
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


def selection_tokens(selection: str | list[str] | None) -> list[str]:
    if selection is None:
        return []
    values = [selection] if isinstance(selection, str) else list(selection)
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            text = part.strip()
            if text:
                out.append(text)
    return list(dict.fromkeys(out))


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

    def chip_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        mode: str = "points",
        output_hw: tuple[int, int] = (101, 101),
        normalize: bool = True,
        selected_splits: list[str] | None = None,
    ):
        from movebench.datasets.chips import ChipDataset

        plan = self.layer_plan(layers_config, timescale=timescale)
        sampler = (
            None
            if sampler_config is None and self.release is None
            else self._load_sampler(sampler_config)
        )
        return ChipDataset(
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
        output_hw: tuple[int, int] = (101, 101),
        normalize: bool = True,
        selected_splits: list[str] | None = None,
    ):
        from movebench.datasets.deepssf import DeepSSFDataset

        chips = self.chip_dataset(
            split=split,
            layers_config=layers_config,
            sampler_config=self._load_sampler(sampler_config),
            timescale=timescale,
            mode="steps",
            output_hw=output_hw,
            normalize=normalize,
            selected_splits=selected_splits,
        )
        return DeepSSFDataset(chips)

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

    def issf_dataset(
        self,
        *,
        split: str = "train",
        layers_config: str | Path | None = None,
        sampler_config: str | Path | SamplerConfig | None = None,
        timescale: str = "1h",
        normalize: bool = True,
        subset_env_layers: list[str] | None = None,
        subset_band_ids: list[str] | None = None,
        normalize_movement: bool = True,
        include_time: bool = False,
        movement_stats: dict[str, float] | None = None,
    ):
        from movebench.datasets.ssf import iSSFDataset

        plan = self.layer_plan(layers_config, timescale=timescale)
        sampler = self._load_sampler(sampler_config)
        return iSSFDataset(
            study_dir=self.study_dir,
            trajectories_path=self.trajectories_path,
            plan=plan,
            sampler_config=sampler,
            split=split,
            normalize=normalize,
            subset_env_layers=subset_env_layers,
            subset_band_ids=subset_band_ids,
            normalize_movement=normalize_movement,
            include_time=include_time,
            movement_stats=movement_stats,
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
