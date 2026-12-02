from __future__ import annotations

import csv
import gzip
import io
import json
import os
import threading
import zipfile
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from movebench import paths
from movebench.download_reports import _write_json_atomic
from movebench.features.points import point_store_dir, point_store_train_stats_path
from movebench.layers.config import load_layers_config
from movebench.layers.io import _clamp_year
from movebench.layers.registry import LayerRegistry
from movebench.layers.selection import select_band_ids, selection_tokens
from movebench.release import LATEST_RELEASE, load_release, release_layer_registry
from movebench.study import resolve_study_selection
from movebench.trajectories import canonicalize_split_key, read_prepared_steps

PUBLIC_RELEASES_URL = "https://data.csail.mit.edu/movebench/"
_STATE_DIRNAME = ".movebench_zip_download"


class _RangeReader:
    def __init__(
        self,
        *,
        session: requests.Session,
        url: str,
        size: int,
        chunk_size: int = 8 * 1024 * 1024,
        max_cached_chunks: int = 8,
        n_workers: int = 1,
        prefetch_chunks: int | None = None,
    ) -> None:
        self.session = session
        self.url = str(url)
        self.size = int(size)
        self.chunk_size = int(chunk_size)
        self.max_cached_chunks = int(max(max_cached_chunks, 1))
        self.n_workers = int(max(n_workers, 1))
        if prefetch_chunks is None:
            prefetch_chunks = self.n_workers if self.n_workers > 1 else 0
        self.prefetch_chunks = int(max(prefetch_chunks, 0))
        self.pos = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.n_chunks = max((self.size + self.chunk_size - 1) // self.chunk_size, 0)
        self.base_headers = dict(session.headers)
        self._thread_local = threading.local()
        self._sessions: list[requests.Session] = []
        self._sessions_lock = threading.Lock()
        self._executor = (
            ThreadPoolExecutor(max_workers=self.n_workers)
            if self.n_workers > 1 and self.prefetch_chunks > 0
            else None
        )
        self._futures: dict[int, Future[bytes]] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return int(self.pos)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = int(offset)
        elif whence == io.SEEK_CUR:
            self.pos += int(offset)
        elif whence == io.SEEK_END:
            self.pos = int(self.size) + int(offset)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if self.pos < 0:
            raise ValueError(f"Negative seek position: {self.pos}")
        self.pos = min(self.pos, self.size)
        return int(self.pos)

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or int(n) < 0:
            end = self.size
        else:
            end = min(self.pos + int(n), self.size)
        out = bytearray()
        while self.pos < end:
            chunk_index = self.pos // self.chunk_size
            self._prefetch_from(chunk_index)
            chunk = self._get_chunk(chunk_index)
            chunk_start = chunk_index * self.chunk_size
            rel_start = self.pos - chunk_start
            take = min(end - self.pos, len(chunk) - rel_start)
            out.extend(chunk[rel_start : rel_start + take])
            self.pos += int(take)
        return bytes(out)

    def close(self) -> None:
        for future in self._futures.values():
            future.cancel()
        self._futures.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        for session in self._sessions:
            session.close()
        self.cache.clear()

    def _store_chunk(self, chunk_index: int, chunk: bytes) -> bytes:
        self.cache[int(chunk_index)] = chunk
        self.cache.move_to_end(int(chunk_index))
        while len(self.cache) > self.max_cached_chunks:
            self.cache.popitem(last=False)
        return chunk

    def _thread_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is not None:
            return session
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=self.n_workers,
            pool_maxsize=self.n_workers,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(self.base_headers)
        self._thread_local.session = session
        with self._sessions_lock:
            self._sessions.append(session)
        return session

    def _fetch_chunk_with_session(
        self,
        session: requests.Session,
        chunk_index: int,
    ) -> bytes:
        start = int(chunk_index) * self.chunk_size
        end = min(start + self.chunk_size, self.size) - 1
        response = session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=120,
        )
        response.raise_for_status()
        chunk = bytes(response.content)
        if len(chunk) != end - start + 1:
            raise RuntimeError(
                f"Expected {end - start + 1} bytes from {self.url} range "
                f"{start}-{end}, got {len(chunk)}"
            )
        return chunk

    def _submit_chunk(self, chunk_index: int) -> None:
        if self._executor is None:
            return
        if (
            chunk_index < 0
            or chunk_index >= self.n_chunks
            or int(chunk_index) in self.cache
            or int(chunk_index) in self._futures
        ):
            return
        self._futures[int(chunk_index)] = self._executor.submit(
            self._fetch_chunk_async,
            int(chunk_index),
        )

    def _fetch_chunk_async(self, chunk_index: int) -> bytes:
        return self._fetch_chunk_with_session(self._thread_session(), int(chunk_index))

    def _prefetch_from(self, chunk_index: int) -> None:
        if self._executor is None:
            return
        stop = min(int(chunk_index) + self.prefetch_chunks, self.n_chunks)
        for index in range(int(chunk_index), stop):
            self._submit_chunk(index)

    def _get_chunk(self, chunk_index: int) -> bytes:
        cached = self.cache.get(int(chunk_index))
        if cached is not None:
            self.cache.move_to_end(int(chunk_index))
            return cached
        future = self._futures.pop(int(chunk_index), None)
        if future is not None:
            return self._store_chunk(int(chunk_index), future.result())
        return self._store_chunk(
            int(chunk_index),
            self._fetch_chunk_with_session(self.session, int(chunk_index)),
        )


def _load_entries(
    session: requests.Session,
    archive: dict[str, object],
    members: dict[str, str],
    *,
    range_workers: int = 1,
    range_prefetch_chunks: int | None = None,
) -> list[dict[str, object]]:
    reader = _RangeReader(
        session=session,
        url=str(archive["content_url"]),
        size=int(archive["content_length"]),
        n_workers=range_workers,
        prefetch_chunks=range_prefetch_chunks,
    )
    try:
        with zipfile.ZipFile(reader) as zf:
            entries = []
            for relative_path, member in members.items():
                info = zf.getinfo(member)
                if info.is_dir() or info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(f"Expected an uncompressed file in the ZIP: {member}")
                entries.append({
                    "archive_path": member,
                    "relative_path": relative_path,
                    "size": info.file_size,
                    "crc32": info.CRC,
                    "mode": (info.external_attr >> 16) & 0o777,
                    "header_offset": info.header_offset,
                })
    finally:
        reader.close()
    return sorted(entries, key=lambda entry: entry["header_offset"])


def _extract_entries(
    study_dir: Path,
    session: requests.Session,
    archive: dict[str, object],
    pending: list[dict[str, object]],
    completed: list[str],
    *,
    range_workers: int = 1,
    range_prefetch_chunks: int | None = None,
) -> list[dict[str, object]]:
    if not pending:
        return []
    reader = _RangeReader(
        session=session,
        url=str(archive["content_url"]),
        size=int(archive["content_length"]),
        n_workers=range_workers,
        prefetch_chunks=range_prefetch_chunks,
    )
    failures: list[dict[str, object]] = []
    try:
        with zipfile.ZipFile(reader) as zf:
            info_by_name = {str(info.filename): info for info in zf.infolist()}
            with tqdm(
                total=sum(int(entry["size"]) for entry in pending),
                desc=str(archive["study_id"]),
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                dynamic_ncols=True,
            ) as pbar:
                for entry in pending:
                    info = info_by_name.get(str(entry["archive_path"]))
                    if info is None:
                        failures.append(
                            {
                                "relative_path": str(entry["relative_path"]),
                                "size": int(entry["size"]),
                                "error": "missing_archive_entry",
                            }
                        )
                        continue
                    out_path = Path(study_dir) / str(entry["relative_path"])
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    os.chmod(out_path.parent, 0o775)
                    tmp_path = out_path.with_name(f"{out_path.name}.part")
                    if tmp_path.exists():
                        tmp_path.unlink()
                    try:
                        with zf.open(info) as src, open(tmp_path, "wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                                pbar.update(len(chunk))
                        mode = int(entry["mode"]) if int(entry["mode"]) > 0 else 0o664
                        os.chmod(tmp_path, mode | 0o660)
                        tmp_path.replace(out_path)
                        os.chmod(out_path, mode | 0o660)
                        completed.append(str(entry["relative_path"]))
                    except Exception as e:
                        if tmp_path.exists():
                            tmp_path.unlink()
                        failures.append(
                            {
                                "relative_path": str(entry["relative_path"]),
                                "size": int(entry["size"]),
                                "error": str(e),
                            }
                        )
    finally:
        reader.close()
    return failures


def _install_files(
    directory: Path,
    session: requests.Session,
    files: dict[str, dict[str, str]],
    *,
    range_workers: int = 1,
) -> None:
    state_path = directory / _STATE_DIRNAME / "state.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"schema_version": "2", "files": {}}
    )
    archives = defaultdict(dict)
    for name, source in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Unsafe download path: {name!r}")
        if not (directory / name).resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Download path leaves its destination directory: {name!r}")
        archives[source["archive"]][name] = source["member"]
    for url, members in archives.items():
        response = session.head(url, allow_redirects=True, timeout=120)
        response.raise_for_status()
        archive = {
            "study_id": directory.name, "content_url": url,
            "content_length": int(response.headers["Content-Length"]),
        }
        entries = _load_entries(session, archive, members, range_workers=range_workers)
        sources = {
            entry["relative_path"]: {
                "archive": url, "member": entry["archive_path"],
                "size": entry["size"], "crc32": entry["crc32"],
            }
            for entry in entries
        }
        pending = []
        for entry in entries:
            name = entry["relative_path"]
            path = directory / name
            if (
                state["files"].get(name) != sources[name]
                or not path.is_file()
                or path.stat().st_size != entry["size"]
            ):
                pending.append(entry)
        completed = []
        try:
            failures = _extract_entries(
                directory, session, archive, pending, completed, range_workers=range_workers
            )
        finally:
            for name in completed:
                state["files"][name] = sources[name]
            _write_json_atomic(state_path, state)
        if failures:
            failure = failures[0]
            raise RuntimeError(
                f"Could not download {failure['relative_path']}: {failure['error']}"
            )


def _fetch_file_list(
    directory: Path, session: requests.Session, base_url: str, version: str, name: str
) -> dict[str, dict[str, str]]:
    if name in {".", ".."} or PurePosixPath(name).name != name:
        raise ValueError(f"Invalid file-list name: {name!r}")
    filename = f"files/{name}.csv.gz"
    response = session.get(urljoin(base_url, f"{version}/{filename}"), timeout=120)
    response.raise_for_status()
    rows = csv.DictReader(io.StringIO(gzip.decompress(response.content).decode("utf-8")))
    files = {
        row["path"]: {
            "archive": urljoin(base_url, row["archive"]), "member": row["member"]
        }
        for row in rows
    }
    destination = directory / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_bytes(response.content)
    temporary.replace(destination)
    return files


def _download_point_store(
    study_dir: Path, store_dir: Path, layers: list[str], files: dict,
    session: requests.Session, range_workers: int,
) -> None:
    prefix = store_dir.relative_to(study_dir).as_posix()
    published = f"{prefix}/published-manifest.json"
    _install_files(
        study_dir, session, {published: files[f"{prefix}/manifest.json"]},
        range_workers=range_workers,
    )
    manifest = json.loads((study_dir / published).read_text())
    wanted = {f"{prefix}/{manifest['shared']['path']}"}
    for layer in layers:
        metadata = manifest["layers"][layer]
        wanted.update(f"{prefix}/{metadata[key]}" for key in ("env_path", "valid_path"))
    _install_files(
        study_dir, session, {name: files[name] for name in sorted(wanted)},
        range_workers=range_workers,
    )
    manifest["layers"] = {
        layer: metadata for layer, metadata in manifest["layers"].items()
        if all((store_dir / metadata[key]).is_file() for key in ("env_path", "valid_path"))
    }
    manifest["bands"] = {
        band: metadata for band, metadata in manifest["bands"].items()
        if metadata["layer"] in manifest["layers"]
    }
    _write_json_atomic(store_dir / "manifest.json", manifest)


def _download_rasters(
    study_dir: Path, steps, record: dict, plan, layers: list[str],
    registry: LayerRegistry, files: dict, session: requests.Session, range_workers: int,
) -> set[str]:
    required, _ = registry._resolve_required_layers(layers)
    prefix = f"rasters/{record['rasters_hash']}"
    wanted = set()
    for group, settings in plan.chip_groups.items():
        if required.intersection(settings["layers"]):
            wanted.add(f"{prefix}/chips_meta.json")
            wanted.update(
                f"{prefix}/chips/{group}/{point:05d}.tif"
                for point in steps["point_id_start"]
            )
    tile_layers = sorted(
        layer for layer in required if registry.get(layer).source == "gee_tile"
    )
    for layer in tile_layers:
        layer_files = {
            name for name in files if name.startswith(f"{prefix}/tiles/{layer}/")
        }
        pattern = (
            "index*.json" if registry.get(layer).temporal == "annual" else "index.json"
        )
        if not any(PurePosixPath(name).match(pattern) for name in layer_files):
            raise FileNotFoundError(
                f"Required tile index not listed: {prefix}/tiles/{layer}/{pattern}"
            )
        wanted.update(layer_files)
    _install_files(
        study_dir, session, {name: files[name] for name in sorted(wanted)},
        range_workers=range_workers,
    )
    shared = set()
    for layer in required:
        spec = registry.get(layer)
        if spec.source != "local_tiff":
            continue
        if "{band_num}" in spec.path_pattern:
            variants = [{"band_num": band} for band in range(1, len(spec.bands) + 1)]
        elif "{year}" in spec.path_pattern:
            variants = [
                {"year": _clamp_year(int(year), spec.year_bounds)}
                for year in steps["timestamp"].dt.year.unique()
            ]
        else:
            variants = [{}]
        shared.update(spec.path_pattern.format(**{layer: layer}, **values) for values in variants)
    return shared


def download_release(
    *,
    kind: str,
    release: str | None = LATEST_RELEASE,
    studies: str | list[str] | None = None,
    timescales: str | list[str] | None = None,
    splits: str | list[str] | None = None,
    layers: str | list[str] | None = "all",
    data_root: str | Path | None = None,
    range_workers: int = 1,
) -> int:
    if release is None:
        raise ValueError("No default data release is set yet; choose --release.")
    if release in {".", ".."} or Path(release).name != release:
        raise ValueError("The release version must be a directory name.")
    if kind not in {"trajectories", "points", "rasters"}:
        raise ValueError(f"Unknown download kind: {kind}")
    if kind != "trajectories" and not selection_tokens(layers):
        raise ValueError(
            "Point and raster downloads require a nonempty layer selection; "
            "use layers='all' for all configured layers."
        )
    directory = paths.data_root(data_root) / "releases" / release
    with requests.Session() as session:
        if not (directory / "release.yaml").exists():
            _install_files(directory, session, {"release.yaml": {
                "archive": urljoin(PUBLIC_RELEASES_URL, f"{release}/trajectories.zip"),
                "member": "release.yaml",
            }}, range_workers=range_workers)
        _, definition = load_release(release, data_root=data_root)
        if definition["status"] != "final":
            raise ValueError(f"Cannot download over draft release {release!r}.")
        base_url = definition["publication_url"].rstrip("/") + "/"
        names = resolve_study_selection(studies, release=release, data_root=data_root)
        intervals = selection_tokens(timescales) or list(definition["timescales"])
        selected_splits = list(dict.fromkeys(
            canonicalize_split_key(split) for split in selection_tokens(splits)
        )) or definition["splits"]
        for label, requested, available in (
            ("timescales", intervals, definition["timescales"]),
            ("splits", selected_splits, definition["splits"]),
        ):
            unknown = sorted(set(requested) - set(available))
            if unknown:
                raise ValueError(f"Unknown {label} in release {release}: {unknown}")
        configs = {definition["sampler_config"]}
        for settings in definition["timescales"].values():
            configs.update((settings["layers_config"], settings["marine_layers_config"]))
        _install_files(directory, session, {
            name: {"archive": urljoin(base_url, f"{release}/trajectories.zip"), "member": name}
            for name in sorted(configs)
        }, range_workers=range_workers)
        scores_path = directory / "baseline_scores.csv"
        if not scores_path.exists():
            response = session.get(urljoin(base_url, f"{release}/baseline_scores.csv"), timeout=120)
            response.raise_for_status()
            temporary = scores_path.with_suffix(".csv.part")
            temporary.write_bytes(response.content)
            temporary.replace(scores_path)
        registry = release_layer_registry(definition)
        marine_studies = definition.get("named_sets", {}).get("marine", [])
        shared = set()
        any_failed = False
        for name in names:
            try:
                files = _fetch_file_list(directory, session, base_url, release, name)
                study_dir = directory / "studies" / name
                _install_files(study_dir, session, {
                    path: source for path, source in files.items()
                    if len(PurePosixPath(path).parts) == 1
                }, range_workers=range_workers)
                if kind == "trajectories":
                    print(f"OK {name}: trajectories installed")
                    continue
                manifest = json.loads((study_dir / "manifest.json").read_text())
                for interval in intervals:
                    record = manifest["preparation"][interval]
                    if record["status"] == "unsupported":
                        print(f"SKIP {name} {interval}: {record['reason']}")
                        continue
                    settings = definition["timescales"][interval]
                    marine = name in marine_studies
                    config_key = "marine_layers_config" if marine else "layers_config"
                    plan = registry.resolve(load_layers_config(directory / settings[config_key]))
                    band_ids = set(select_band_ids(plan, layers, marine=marine))
                    wanted_layers = list(dict.fromkeys(
                        channel.layer for channel in plan.channels if channel.band_id in band_ids
                    ))
                    groups = [
                        split for split in selected_splits
                        if record["split_counts"].get(split, 0)
                    ]
                    if not groups:
                        print(f"SKIP {name} {interval}: no saved movements for the requested groups")
                        continue
                    hashes = {key: record[key] for key in ("rasters_hash", "sampler_hash")}
                    stats = point_store_train_stats_path(
                        study_dir=study_dir, **hashes
                    ).relative_to(study_dir).as_posix()
                    _install_files(
                        study_dir, session, {stats: files[stats]}, range_workers=range_workers
                    )
                    if kind == "points":
                        for split in groups:
                            store = point_store_dir(study_dir=study_dir, split=split, **hashes)
                            _download_point_store(
                                study_dir, store, wanted_layers, files, session, range_workers
                            )
                    else:
                        steps, _, _ = read_prepared_steps(
                            study_dir, timescale=interval, splits=groups
                        )
                        shared.update(_download_rasters(
                            study_dir, steps, record, plan,
                            wanted_layers, registry, files, session, range_workers,
                        ))
                    print(f"OK {name} {interval}: {kind} installed")
            except Exception as exc:
                any_failed = True
                print(f"ERROR {name}: {exc}")
        if shared:
            files = _fetch_file_list(directory, session, base_url, release, "shared")
            _install_files(directory / "shared", session, {
                name: files[name] for name in sorted(shared)
            }, range_workers=range_workers)
    return 2 if any_failed else 0
