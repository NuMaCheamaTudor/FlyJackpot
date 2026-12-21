"""Episode storage: studio recordings and read-only Phase 3.1 recordings.

An *episode* is a sequence of recorded body frames (full MuJoCo integration
states at a fixed frame interval) plus synchronized telemetry and events.
Studio episodes are written by the studio engine. Phase 3.1 recordings are
adapted read-only through ``src.phase31.replay.Recording`` (integrity checked
against their manifest); nothing is written back to them.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.studio.controller import MODES
from src.studio.scenario import ROOT, Scenario

FORMAT = "flyjackpot-studio-episode-v1"
EPISODE_DIR = ROOT / "results/local/studio/episodes"
PHASE31_RECORDINGS = (ROOT / "results/phase31/integrated20.npz",)
TELEMETRY_FIELDS = ("tick", "pos", "heading", "speed", "mode", "drive", "probe", "stance",
                    "touching", "target", "wall_s")
PROVENANCE = {
    "live": "Live computation in this application (studio engine, FlyGym/MuJoCo physics)",
    "saved": "Saved studio episode (recorded physics states, replayed without stepping)",
    "phase31": "Recorded Phase 3.1 episode (physics + full C0 spikes), replayed read-only",
}



def _display(path):
    """Repository-relative path when possible, absolute otherwise."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)

def _digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class Episode:
    """In-memory episode; grows frame by frame while a live run is active."""

    def __init__(self, episode_id, kind, meta, scenario=None):
        self.id = episode_id
        self.kind = kind                  # "studio" or "phase31"
        self.meta = meta
        self.scenario = scenario
        self.frames = {name: [] for name in TELEMETRY_FIELDS}
        self.states = []
        self.events = []
        self.checkpoints = []
        self.population = None            # {"bin_ticks", "groups": {name: counts}}
        self.runtime = None               # per-window runtime telemetry (phase31)
        self.status = "complete"
        self.error = None
        self.path = None

    # ------------------------------------------------------------ frames
    def add_frame(self, frame):
        for name in TELEMETRY_FIELDS:
            value = frame.get(name)
            if isinstance(value, np.ndarray):
                value = value.tolist()
            self.frames[name].append(value)
        self.states.append(np.asarray(frame["state"], dtype=np.float64))

    @property
    def n_frames(self):
        return len(self.states)

    @property
    def ticks(self):
        return self.frames["tick"]

    def frame_at_tick(self, tick):
        """Index of the last recorded frame at or before ``tick``."""
        index = int(np.searchsorted(np.asarray(self.ticks), tick, side="right")) - 1
        return max(0, min(index, self.n_frames - 1))

    def telemetry(self, since=0):
        data = {name: self.frames[name][since:] for name in TELEMETRY_FIELDS}
        data["since"] = since
        data["n_frames"] = self.n_frames
        return data

    def summary(self):
        duration = (self.ticks[-1] * 1e-4) if self.n_frames else 0.0
        return {"id": self.id, "kind": self.kind, "status": self.status,
                "name": self.meta.get("name", self.id), "frames": self.n_frames,
                "duration_s": duration, "seed": self.meta.get("seed"),
                "controller": self.meta.get("controller"),
                "provenance": self.meta.get("provenance"),
                "scenario_id": self.meta.get("scenario_id"),
                "created": self.meta.get("created"), "error": self.error,
                "path": _display(self.path) if self.path else None}

    def describe(self):
        """Everything the interface needs except per-frame telemetry."""
        info = self.summary()
        info.update(meta=self.meta, events=self.events, modes=list(MODES),
                    scenario=self.scenario.to_dict() if self.scenario else None,
                    population=self.population, runtime=self.runtime,
                    checkpoints=[c["tick"] for c in self.checkpoints])
        return info

    # ------------------------------------------------------------- disk
    def save(self, directory=None):
        if self.kind != "studio":
            raise ValueError("only studio episodes are written by the studio")
        directory = Path(directory or EPISODE_DIR / self.id)
        directory.mkdir(parents=True, exist_ok=True)
        ticks = np.asarray(self.ticks, dtype=np.int64)
        states = np.asarray(self.states, dtype=np.float64)
        arrays = {
            "ticks": ticks, "states": states,
            "pos": np.asarray(self.frames["pos"], dtype=np.float64),
            "heading": np.asarray(self.frames["heading"], dtype=np.float64),
            "speed": np.asarray(self.frames["speed"], dtype=np.float64),
            "mode": np.asarray(self.frames["mode"], dtype=np.int8),
            "drive": np.asarray(self.frames["drive"], dtype=np.float64),
            "probe": np.asarray(self.frames["probe"], dtype=np.float64),
            "stance": np.asarray(self.frames["stance"], dtype=np.int8),
            "wall_s": np.asarray([w if w is not None else np.nan
                                  for w in self.frames["wall_s"]], dtype=np.float64),
        }
        tmp = directory / "episode.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(directory / "episode.npz")
        meta = dict(self.meta)
        meta.update(format=FORMAT, id=self.id, status=self.status, error=self.error,
                    frames=self.n_frames, pose_stream_sha256=_digest(ticks, states),
                    scenario=self.scenario.to_dict(), events=self.events,
                    touching=self.frames["touching"], target=self.frames["target"])
        (directory / "episode.json").write_text(json.dumps(meta, indent=1, allow_nan=False))
        with gzip.open(directory / "checkpoints.json.gz", "wt") as handle:
            json.dump(self.checkpoints, handle)
        self.path = directory
        return directory


def load_studio_episode(directory):
    directory = Path(directory)
    meta = json.loads((directory / "episode.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{directory.name}: not a studio episode")
    with np.load(directory / "episode.npz", allow_pickle=False) as pack:
        arrays = {key: pack[key] for key in pack.files}
    if _digest(arrays["ticks"], arrays["states"]) != meta["pose_stream_sha256"]:
        raise ValueError(f"{directory.name}: recorded state stream failed its integrity check")
    scenario = Scenario.from_dict(meta.pop("scenario"))
    events = meta.pop("events")
    touching, target = meta.pop("touching"), meta.pop("target")
    episode = Episode(meta["id"], "studio", meta, scenario)
    episode.meta["provenance"] = PROVENANCE["saved"]
    episode.events = events
    n = len(arrays["ticks"])
    if not (len(touching) == len(target) == n and arrays["states"].shape[0] == n):
        raise ValueError(f"{directory.name}: inconsistent frame counts")
    for i in range(n):
        episode.add_frame({"tick": int(arrays["ticks"][i]), "state": arrays["states"][i],
                           "pos": arrays["pos"][i].tolist(),
                           "heading": float(arrays["heading"][i]),
                           "speed": float(arrays["speed"][i]), "mode": int(arrays["mode"][i]),
                           "drive": arrays["drive"][i].tolist(),
                           "probe": float(arrays["probe"][i]),
                           "stance": int(arrays["stance"][i]), "touching": touching[i],
                           "target": target[i],
                           "wall_s": None if np.isnan(arrays["wall_s"][i])
                           else float(arrays["wall_s"][i])})
    checkpoint_file = directory / "checkpoints.json.gz"
    if checkpoint_file.exists():
        with gzip.open(checkpoint_file, "rt") as handle:
            episode.checkpoints = json.load(handle)
    episode.status = meta.get("status", "complete")
    episode.error = meta.get("error")
    episode.path = directory
    return episode


# ---------------------------------------------------------------- phase 3.1
POPULATION_BIN_TICKS = 500   # 50 ms


def load_phase31_episode(path):
    """Adapt a Phase 3.1 recording; telemetry pose is derived later by the scene."""
    from src.phase31.replay import Recording

    path = Path(path)
    recording = Recording.read(path)
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta = {"name": f"Phase 3.1 recording: {path.stem}", "seed": recording.seed,
            "controller": recording.mode, "provenance": PROVENANCE["phase31"],
            "scenario_id": "recorded-c0", "source": _display(path),
            "manifest_verified": recording.manifest_verified,
            "brain_active": recording.brain_active,
            "graph": manifest.get("graph"), "dt_s": manifest.get("dt_s", 1e-4),
            "window_ms": manifest.get("window_ms"),
            "recorded_wall_s": manifest.get("wall_s"),
            "recorded_sim_seconds_per_wall_second":
                manifest.get("simulation_seconds_per_wall_second"),
            "spikes": int(len(recording.spike_ids)),
            "sources": [vars(s) for s in recording.sources],
            "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))}
    episode = Episode(f"phase31-{path.stem}", "phase31", meta)
    episode.recording = recording
    for i, tick in enumerate(recording.ticks):
        position = (recording.positions[i].tolist() if recording.positions is not None
                    else [np.nan] * 3)
        episode.add_frame({"tick": int(tick), "state": recording.states[i], "pos": position,
                           "heading": None, "speed": None, "mode": None, "drive": None,
                           "probe": 0.0, "stance": None, "touching": [], "target": None,
                           "wall_s": None})
    episode.events = [{"tick": int(t), "type": str(k), "label": str(l)}
                      for t, l, k in zip(recording.stimulus_ticks, recording.stimulus_labels,
                                         recording.stimulus_kinds)
                      if str(k) != "contact" or True]
    _attach_phase31_windows(episode, path)
    episode.population = _population(recording, path)
    episode.path = path
    return episode


def _attach_phase31_windows(episode, path):
    """Recorded per-window motor commands and runtime measurements, if present."""
    candidates = [path.with_suffix(".windows.jsonl.gz"), path.with_suffix(".windows.jsonl")]
    source = next((c for c in candidates if c.exists()), None)
    if source is None:
        return
    opener = gzip.open if source.suffix == ".gz" else open
    rows = []
    with opener(source, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            rows.append({key: row.get(key) for key in (
                "start", "end", "motor", "brain_s", "physics_s", "window_s",
                "host_rss_bytes", "brain_rss_bytes", "pulse_count")})
    episode.runtime = rows
    by_end = {row["end"]: row for row in rows}
    elapsed = 0.0
    for i, tick in enumerate(episode.ticks):
        row = by_end.get(tick)
        if row is not None:
            elapsed += row["window_s"] or 0.0
            episode.frames["drive"][i] = row["motor"]
            episode.frames["wall_s"][i] = elapsed
    if episode.n_frames:
        episode.frames["drive"][0] = rows[0]["motor"] if rows else None
        episode.frames["wall_s"][0] = 0.0


def _population(recording, path):
    """Exact recorded spike counts per v630 population in 50 ms bins (cached)."""
    if not recording.brain_active:
        return None
    cache = ROOT / "results/local/studio/cache" / f"population-{_file_sha(path)[:16]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    groups = recording.population_ticks()
    end = int(recording.ticks[-1])
    edges = np.append(np.arange(0, end, POPULATION_BIN_TICKS, dtype=np.int64), end)
    result = {"bin_ticks": edges.tolist(), "unit": "recorded spikes per 50 ms bin",
              "groups": {name: np.histogram(ticks, bins=edges)[0].tolist()
                         for name, ticks in groups.items()}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def list_saved_episodes():
    found = []
    if EPISODE_DIR.exists():
        for meta_path in sorted(EPISODE_DIR.glob("*/episode.json")):
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                continue
            if meta.get("format") == FORMAT:
                found.append({"id": meta["id"], "kind": "studio", "name": meta.get("name"),
                              "created": meta.get("created"), "status": meta.get("status"),
                              "frames": meta.get("frames"), "seed": meta.get("seed"),
                              "path": _display(meta_path.parent)})
    for path in PHASE31_RECORDINGS:
        if path.exists():
            found.append({"id": f"phase31-{path.stem}", "kind": "phase31",
                          "name": f"Phase 3.1 recording: {path.stem}",
                          "path": _display(path), "status": "complete"})
    return found


def load_episode(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_dir():
        return load_studio_episode(path)
    if path.name == "episode.json":
        return load_studio_episode(path.parent)
    if path.suffix == ".npz":
        return load_phase31_episode(path)
    raise ValueError(f"unrecognized episode path: {path}")
