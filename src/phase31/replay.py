"""Render a Phase 3.1 recording to H.264 with no simulation stepping."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib")
)

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.phase31.arena import (
    ARENA_VERSION, Body, DEFAULT_SOURCES, SOURCE_RGB, Source, TICK_SECONDS,
)
from src.circuits import ROOT, sha

POPULATIONS = ("MN9", "ORN", "ALPN", "KC", "APL", "DPM", "PAM", "PPL1", "MBON")
CAMERAS = ("montage", "tracking", "top", "close")
SCENE_WIDTH = 832
HEIGHT = 600
WIDTH = 1200
PANEL = (17, 26, 34)
FOREGROUND = (241, 245, 239)
MUTED = (171, 190, 186)
TEAL = (109, 220, 189)


def ints(pack, name):
    array = pack[name]
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


@dataclass
class Recording:
    ticks: np.ndarray
    states: np.ndarray
    positions: np.ndarray | None
    spike_ticks: np.ndarray
    spike_ids: np.ndarray
    stimulus_ticks: np.ndarray
    stimulus_labels: np.ndarray
    stimulus_kinds: np.ndarray
    seed: int
    mode: str
    brain_active: bool
    sources: tuple
    manifest_verified: bool

    @classmethod
    def read(cls, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as pack:
            ticks = ints(pack, "ticks")
            states = pack["states"]
            if (not len(ticks) or ticks[0] != 0 or np.any(np.diff(ticks) <= 0)
                    or states.ndim != 2 or states.shape[0] != len(ticks)
                    or states.shape[1] < 2 or not np.isfinite(states).all()
                    or not np.allclose(states[:, 0], ticks * TICK_SECONDS, rtol=0, atol=1e-8)):
                raise ValueError("Body snapshots must begin at zero and match increasing ticks")
            if "arena_version" in pack and str(pack["arena_version"].item()) != ARENA_VERSION:
                raise ValueError("Unsupported recording arena version")
            positions = pack["positions"] if "positions" in pack else None
            if positions is not None and (positions.shape != (len(ticks), 3)
                                          or not np.isfinite(positions).all()):
                raise ValueError("Invalid recorded positions")
            spike_ticks, spike_ids = (ints(pack, name) for name in ("spike_ticks", "spike_ids"))
            if (len(spike_ticks) != len(spike_ids)
                    or np.any((spike_ticks < 0) | (spike_ticks >= ticks[-1]))
                    or np.any(np.diff(spike_ticks) < 0) or np.any(spike_ids <= 0)):
                raise ValueError("Spike records must be ordered in the recorded half-open interval")
            if len(set(zip(spike_ticks.tolist(), spike_ids.tolist()))) != len(spike_ticks):
                raise ValueError("Duplicate spike in recording")
            stimulus_ticks = (
                ints(pack, "stimulus_ticks") if "stimulus_ticks" in pack
                else np.empty(0, dtype=np.int64)
            )
            stimulus_labels = (
                pack["stimulus_labels"] if "stimulus_labels" in pack else np.empty(0, dtype="U")
            )
            stimulus_kinds = (
                pack["stimulus_kinds"] if "stimulus_kinds" in pack
                else np.full(stimulus_labels.shape, "event", dtype="U")
            )
            if (stimulus_ticks.shape != stimulus_labels.shape
                    or stimulus_kinds.shape != stimulus_labels.shape
                    or not np.issubdtype(stimulus_kinds.dtype, np.str_)
                    or not np.issubdtype(stimulus_labels.dtype, np.str_)
                    or np.any(np.diff(stimulus_ticks) < 0)
                    or np.any((stimulus_ticks < 0) | (stimulus_ticks > ticks[-1]))):
                raise ValueError("Invalid stimulus events")
            seed = int(pack["seed"].item()) if "seed" in pack else 0
            mode = (str(pack["controller_mode"].item()) if "controller_mode" in pack
                    else "recorded peripheral CPG")
            brain = (bool(pack["brain_active"].item()) if "brain_active" in pack
                     else not mode.lower().startswith("body-only"))
            if not brain and len(spike_ticks):
                raise ValueError("Body-only recording contains a neural stream")
            sources = (
                tuple(Source(**row) for row in json.loads(str(pack["sources_json"].item())))
                if "sources_json" in pack else DEFAULT_SOURCES
            )
        manifest_verified = False
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            manifest = json.loads(sidecar.read_text())
            if manifest.get("format") == "flyjackpot-phase31-v1":
                for field, arrays in (("pose_stream_sha256", (ticks, states)),
                                      ("spike_stream_sha256", (spike_ids, spike_ticks))):
                    digest = hashlib.sha256()
                    for array in arrays:
                        digest.update(np.ascontiguousarray(array).tobytes())
                    if digest.hexdigest() != manifest[field]:
                        raise ValueError(f"Recording integrity check failed for {field}")
                manifest_verified = True
        return cls(ticks, states, positions, spike_ticks, spike_ids, stimulus_ticks,
                   stimulus_labels, stimulus_kinds, seed, mode, brain, sources,
                   manifest_verified)

    def population_ticks(self):
        if not self.brain_active:
            return {}
        import pandas as pd

        names = [f"pop_{p}" for p in POPULATIONS]
        inventory = pd.read_parquet(ROOT / "data/processed/circuits/inventory_630.parquet",
                                    columns=["dataset_version", *names])
        if (len(inventory) != 127400 or not inventory.index.is_unique
                or not inventory.dataset_version.eq(630).all()):
            raise ValueError("Expected complete v630 population annotations")
        event_membership = inventory.reindex(self.spike_ids)
        if event_membership["dataset_version"].isna().any():
            raise ValueError("Recording contains a root ID outside C0")
        groups = {name: self.spike_ticks[event_membership["pop_" + name].to_numpy(dtype=bool)]
                  for name in POPULATIONS}
        return {"Whole C0": self.spike_ticks, **groups}


@lru_cache(maxsize=24)
def font(size, bold=False, mono=False):
    candidates = (
        ("/System/Library/Fonts/Supplemental/Menlo.ttc", "DejaVuSansMono.ttf") if mono
        else ("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit_text(draw, xy, text, span, size=15, color=FOREGROUND, bold=False):
    face = font(size, bold=bold)
    while len(text) > 2 and draw.textlength(text, font=face) > span:
        text = text[:-2].rstrip("…") + "…"
    draw.text(xy, text, fill=color, font=face)


def camera_for(mode, position, tick, end_tick):
    if mode == "montage":
        if tick < min(12_000, end_tick * 0.26):
            mode = "top"
        elif end_tick * 0.52 <= tick < end_tick * 0.73:
            mode = "close"
        else:
            mode = "tracking"
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    if mode == "top":
        camera.azimuth = 90
        camera.elevation = -89.9
        camera.distance = 19
        camera.lookat[:] = (max(5.5, position[0]), position[1], 0)
    elif mode == "close":
        camera.azimuth = 127
        camera.elevation = -19
        camera.distance = 4.4
        camera.lookat[:] = position + (0.25, 0, 0.10)
    else:
        camera.azimuth = 123
        camera.elevation = -39
        camera.distance = 8.3
        camera.lookat[:] = position + (0.65, 0, -0.10)
    return mode, camera


def paint(frame, recording, groups, tick, index, mode, position):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), PANEL)
    canvas.paste(Image.fromarray(frame), (0, 0))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, SCENE_WIDTH, 62), fill=(20, 33, 38))
    draw.text((24, 10), "FlyJackpot", font=font(27, bold=True), fill=FOREGROUND)
    draw.text((25, 43), f"{mode.upper()}  /  RECORDED PHYSICS", font=font(12, bold=True), fill=TEAL)
    draw.rectangle((0, HEIGHT - 51, SCENE_WIDTH, HEIGHT), fill=(20, 33, 38))
    draw.text((24, HEIGHT - 38), "ARENA", font=font(13, bold=True), fill=MUTED)
    for i, source in enumerate(recording.sources):
        x = 98 + i * 118
        color = tuple(int(255 * v) for v in SOURCE_RGB[source.kind])
        draw.ellipse((x, HEIGHT - 35, x + 10, HEIGHT - 25), fill=color)
        draw.text((x + 17, HEIGHT - 38), source.kind.title(), font=font(14), fill=FOREGROUND)

    x = SCENE_WIDTH + 22
    draw.text((x, 17), "SIMULATION TIME", font=font(13, bold=True), fill=MUTED)
    draw.text((x - 1, 36), f"{tick * TICK_SECONDS:07.4f} s", font=font(35, mono=True),
              fill=FOREGROUND)
    draw.text((x + 207, 48), f"TICK {tick:,}", font=font(13, mono=True), fill=MUTED)
    draw.text((x, 87), f"XYZ  {position[0]:.2f} / {position[1]:.2f} / {position[2]:.2f} mm",
              font=font(14, mono=True), fill=FOREGROUND)
    fit_text(draw, (x, 112), "Controller  " + recording.mode, WIDTH - x - 20, color=MUTED)
    draw.line((x, 144, WIDTH - 24, 144), fill=(59, 76, 80))
    draw.text((x, 156), "SPIKES IN PRECEDING 50 MS", font=font(13, bold=True), fill=TEAL)
    if not groups:
        draw.text((x, 192), "Neural stream disabled", font=font(16), fill=MUTED)
    for row, (group, event_ticks) in enumerate(groups.items()):
        y = 185 + 21 * row
        lo, hi = np.searchsorted(event_ticks, [max(0, tick - 500), tick])
        count = int(hi - lo)
        draw.text((x, y), group, font=font(14, bold=(row == 0)), fill=FOREGROUND)
        fit_text(draw, (x + 73, y), f"{count:,}", 65, size=14,
                 color=TEAL if count else MUTED)
        draw.rounded_rectangle((x + 144, y + 4, WIDTH - 26, y + 11), radius=3,
                               fill=(47, 62, 66))
        if count:
            width = max(3, round((WIDTH - x - 170) * min(1, math.log1p(count) / math.log1p(1500))))
            draw.rounded_rectangle((x + 144, y + 4, x + 144 + width, y + 11),
                                   radius=3, fill=TEAL)
    draw.line((x, 411, WIDTH - 24, 411), fill=(59, 76, 80))
    draw.text((x, 422), "STIMULUS & PATCH CONTACTS", font=font(13, bold=True), fill=TEAL)
    end = int(np.searchsorted(recording.stimulus_ticks, tick, side="left"))
    if end == 0:
        draw.text((x, 449), "No recorded events before this tick", font=font(14), fill=MUTED)
    visible_events = list(range(max(0, end - 3), end))
    prior_protocol = np.flatnonzero(recording.stimulus_kinds[:end] == "protocol")
    if len(prior_protocol) and prior_protocol[-1] not in visible_events:
        visible_events[0] = prior_protocol[-1]
    for row, i in enumerate(visible_events):
        label = f"{recording.stimulus_ticks[i] * TICK_SECONDS:6.3f}s  {recording.stimulus_labels[i]}"
        fit_text(draw, (x, 449 + row * 22), label, WIDTH - x - 20, size=14)
    draw.rectangle((x, HEIGHT - 31, WIDTH - 24, HEIGHT - 26), fill=(47, 62, 66))
    extent = (WIDTH - 24 - x) * index / max(1, len(recording.ticks) - 1)
    if extent:
        draw.rectangle((x, HEIGHT - 31, x + extent, HEIGHT - 26), fill=TEAL)
    return canvas


def render(recording_path, output, camera="montage", fps=60, speed=1.0, preview=None):
    if camera not in CAMERAS or not 1 <= fps <= 120 or not math.isfinite(speed) or not 0 < speed <= 4:
        raise ValueError("Unsupported camera, frame rate or replay speed")
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("FFmpeg is required for H.264 MP4 export")
    recording = Recording.read(recording_path)
    groups = recording.population_ticks()
    body = Body(seed=recording.seed, sources=recording.sources)
    if recording.states.shape[1] != body.state_size:
        body.close()
        raise ValueError("Recording integration state does not match the FlyGym model")
    dt_wall = 1.0 / fps
    targets = np.arange(0, recording.ticks[-1] * TICK_SECONDS / speed + dt_wall / 2, dt_wall)
    targets = np.minimum(recording.ticks[-1], np.floor(targets * speed / TICK_SECONDS + 1e-7))
    indices = np.searchsorted(recording.ticks, targets, side="right") - 1
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".tmp.mp4")
    render_s, compose_s, write_s = [], [], []
    footage_ticks = []
    used_cameras = set()
    started = time.perf_counter()
    try:
        # Keep the camera offscreen. Each frame uses a completed recorded tick.
        with mujoco.Renderer(body.model, HEIGHT, SCENE_WIDTH) as renderer:
            with subprocess.Popen([
                encoder, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                "-threads", "2", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(tmp),
            ], stdin=subprocess.PIPE) as writer:
                last_index = -1
                preview_pending = preview is not None
                for index in indices:
                    tick = int(recording.ticks[index])
                    if index != last_index:
                        then = time.perf_counter()
                        body.load_render_state(recording.states[index], tick)
                        position = body.sim.physics.bind(body.sim.fly.thorax).xpos.copy()
                        if recording.positions is not None:
                            position = recording.positions[index]
                        mode, view = camera_for(camera, position, tick, int(recording.ticks[-1]))
                        used_cameras.add(mode)
                        renderer.update_scene(body.data, camera=view)
                        pixels = renderer.render()
                        render_s.append(time.perf_counter() - then)
                        then = time.perf_counter()
                        canvas = paint(pixels, recording, groups, tick, index, mode, position)
                        frame_bytes = canvas.tobytes()
                        compose_s.append(time.perf_counter() - then)
                    if preview_pending and len(footage_ticks) >= len(indices) // 10:
                        Path(preview).parent.mkdir(parents=True, exist_ok=True)
                        canvas.save(preview)
                        preview_pending = False
                    then = time.perf_counter()
                    writer.stdin.write(frame_bytes)
                    write_s.append(time.perf_counter() - then)
                    footage_ticks.append(tick)
                    last_index = index
                writer.stdin.close()
                if writer.wait() != 0:
                    raise RuntimeError("FFmpeg did not produce a valid video")
        tmp.replace(output)
    finally:
        body.close()
        tmp.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    rss_scale = 1 if sys.platform == "darwin" else 1024
    return {
        "recording_sha256": sha(recording_path), "mp4_sha256": sha(output), "frames": len(indices),
        "recording_manifest_verified": recording.manifest_verified,
        "fps": fps, "playback_speed": speed, "views": sorted(used_cameras),
        "body_sample_count": len(recording.ticks), "first_frame_tick": footage_ticks[0],
        "last_frame_tick": footage_ticks[-1], "distinct_frame_ticks": len(set(footage_ticks)),
        "frame_tick_sha256": hashlib.sha256(np.asarray(footage_ticks, dtype="<i8").tobytes()).hexdigest(),
        "spike_events": len(recording.spike_ids), "stimulus_events": len(recording.stimulus_ticks),
        "mode": recording.mode, "wall_s": elapsed, "video_frames_per_wall_s": len(indices) / elapsed,
        "sim_seconds_per_render_wall_second": recording.ticks[-1] * TICK_SECONDS / elapsed,
        "replay_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale,
        "encoder_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * rss_scale,
        "profile": {str(name): {"total_s": float(np.sum(values)),
                                 "p50_ms": 1000 * float(np.quantile(values, 0.5)),
                                 "p95_ms": 1000 * float(np.quantile(values, 0.95))}
                    for name, values in [("physics_state_render", render_s), ("hud", compose_s),
                                         ("encoder_pipe", write_s)]},
    }



def plot_activity(recording_path, output):
    """Plot exact event counts in 50 ms bins from the recorded spike IDs and ticks."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    recording = Recording.read(recording_path)
    groups = recording.population_ticks()
    if not groups:
        raise ValueError("An activity plot requires a recorded C0 spike stream")
    end = int(recording.ticks[-1])
    edges = np.append(np.arange(0, end, 500, dtype=np.int64), end)
    seconds = edges * TICK_SECONDS
    whole_counts = np.histogram(groups["Whole C0"], bins=edges)[0]
    population_counts = np.vstack([np.histogram(groups[group], bins=edges)[0]
                                   for group in POPULATIONS])
    with plt.rc_context({"figure.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        fig, (brain, members) = plt.subplots(
            2, 1, figsize=(10, 5.6), sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": [1, 2]},
        )
        brain.stairs(whole_counts, seconds, color="#175c66", fill=True, alpha=0.8)
        brain.set_title("Full C0 activity during the scripted body run", loc="left")
        brain.set_ylabel("Whole C0\nspikes / 50 ms")
        for tick, label, kind in zip(recording.stimulus_ticks, recording.stimulus_labels,
                                     recording.stimulus_kinds, strict=True):
            if kind == "protocol":
                at = tick * TICK_SECONDS
                brain.axvline(at, color="#d5752a", lw=1.2, alpha=0.9)
                if label.endswith("begins"):
                    brain.text(at + 0.02, 0.95, label.removeprefix("Scripted ").removesuffix(" replay begins"),
                               transform=brain.get_xaxis_transform(), va="top", fontsize=9)
        palette = plt.get_cmap("viridis").copy()
        palette.set_bad("#edf3f3")
        image = members.pcolormesh(
            seconds, np.arange(len(POPULATIONS) + 1),
            np.ma.masked_equal(population_counts, 0), cmap=palette,
            norm=LogNorm(vmin=1, vmax=max(2, int(population_counts.max()))),
        )
        members.set_yticks(np.arange(len(POPULATIONS)) + 0.5, POPULATIONS)
        members.invert_yaxis()
        members.set(xlabel="Recorded simulation time (s)",
                    title="v630 populations · empty cells mark zero recorded spikes",
                    xlim=(seconds[0], seconds[-1]))
        fig.colorbar(image, ax=members, pad=0.02, label="Spikes / 50 ms")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=CAMERAS, default="montage")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--activity-plot", type=Path)
    args = parser.parse_args()
    evidence = render(args.recording, args.output, args.camera, args.fps, args.speed, args.preview)
    if args.activity_plot:
        plot_activity(args.recording, args.activity_plot)
    metadata = json.dumps(evidence, indent=2) + "\n"
    args.output.with_suffix(".render.json").write_text(metadata)
    print(metadata, end="")


if __name__ == "__main__":
    main()
