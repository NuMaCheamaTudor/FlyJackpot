"""Export a recorded episode to H.264 MP4 with a labelled heads-up display.

Each video frame shows a *recorded* body state; frames are sampled on the
episode's simulation clock at the requested playback speed, so event timing
in the video matches the recording exactly.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.studio.controller import MODES
from src.studio.episode import load_episode
from src.studio.render import (CAMERA_PRESETS, MODE_RGBA, Scene, cinematic_camera,
                               preset_camera)
from src.studio.scenario import ROOT

EXPORT_DIR = ROOT / "results/local/studio/exports"
PANEL = (16, 22, 27)


@lru_cache(maxsize=16)
def _font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)) + (
            "/System/Library/Fonts/Supplemental/Arial.ttf",):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _hud(pixels, episode, index, camera_name, banner):
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image, "RGBA")
    w, h = image.size
    draw.rectangle((0, 0, w, 54), fill=(*PANEL, 215))
    draw.text((18, 8), "FlyJackpot Research Studio", font=_font(20, True), fill=(240, 245, 240))
    draw.text((18, 32), banner, font=_font(13), fill=(255, 205, 90))
    tick = episode.ticks[index]
    draw.text((w - 250, 10), f"t = {tick * 1e-4:7.3f} s", font=_font(22, True),
              fill=(240, 245, 240))
    draw.text((w - 250, 36), f"camera: {camera_name}", font=_font(12), fill=(170, 190, 185))
    mode = episode.frames["mode"][index]
    speed = episode.frames["speed"][index]
    draw.rectangle((0, h - 40, w, h), fill=(*PANEL, 215))
    if mode is not None:
        name = MODES[mode]
        color = tuple(int(255 * c) for c in MODE_RGBA[name][:3])
        draw.rounded_rectangle((16, h - 31, 150, h - 9), radius=6, fill=color)
        draw.text((26, h - 29), name.upper(), font=_font(14, True), fill=(15, 20, 24))
    if speed is not None:
        draw.text((166, h - 30), f"speed {speed:5.1f} mm/s", font=_font(14), fill=(240, 245, 240))
    recent = [e for e in episode.events if e["tick"] <= tick
              and e.get("type") not in ("contact", "plan")][-1:]
    if recent:
        draw.text((340, h - 30), recent[0]["label"][:80], font=_font(14), fill=(170, 220, 205))
    frac = index / max(1, episode.n_frames - 1)
    draw.rectangle((0, h - 4, int(w * frac), h), fill=(109, 220, 189))
    return image


def export(episode, output, camera="cinematic", fps=30, speed=1.0, width=1280, height=720,
           progress=None, overlays=None):
    if camera not in CAMERA_PRESETS:
        raise ValueError(f"camera must be one of {CAMERA_PRESETS}")
    if not (1 <= fps <= 60 and math.isfinite(speed) and 0.05 <= speed <= 8):
        raise ValueError("fps must be 1-60 and speed 0.05-8")
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("FFmpeg is required for MP4 export")
    if episode.n_frames < 2:
        raise ValueError("episode has fewer than two frames")
    width, height = int(width) // 2 * 2, int(height) // 2 * 2
    scene = Scene(episode)
    if any(h is None for h in episode.frames["heading"]):
        scene.derive_kinematics()
    end_s = episode.ticks[-1] * 1e-4
    times = np.arange(0, end_s / speed + 1e-9, 1 / fps)
    indices = [episode.frame_at_tick(round(t * speed * 1e4 + 1e-6)) for t in times]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".partial.mp4")
    is_script = episode.kind == "studio"
    banner = ("SCRIPTED DIAGNOSTIC CONTROLLER - software demonstration, not a neural result"
              if is_script else
              "RECORDED Phase 3.1 episode: scripted CPG + full C0 (recorded), replayed")
    started = time.perf_counter()
    timing = {"render": 0.0, "hud": 0.0, "encode": 0.0}
    base = {"azimuth": 135.0, "distance": 14.0}
    try:
        with subprocess.Popen([encoder, "-hide_banner", "-loglevel", "error", "-y",
                               "-f", "rawvideo", "-pixel_format", "rgb24",
                               "-video_size", f"{width}x{height}", "-framerate", str(fps),
                               "-i", "-", "-an", "-c:v", "libx264", "-crf", "20",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                              stdin=subprocess.PIPE) as writer:
            for k, index in enumerate(indices):
                t0 = time.perf_counter()
                pos = episode.frames["pos"][index]
                heading = episode.frames["heading"][index] or 0.0
                if camera == "cinematic":
                    cam = cinematic_camera(episode, index, times[k])
                else:
                    cam = preset_camera(camera, pos, heading, times[k], base)
                pixels = scene.render(index, cam, width, height, overlays)
                t1 = time.perf_counter()
                frame = _hud(pixels, episode, index, camera, banner)
                t2 = time.perf_counter()
                writer.stdin.write(frame.tobytes())
                t3 = time.perf_counter()
                timing["render"] += t1 - t0
                timing["hud"] += t2 - t1
                timing["encode"] += t3 - t2
                if progress and k % 5 == 0:
                    progress(k / len(indices))
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the video")
        tmp.replace(output)
    finally:
        scene.close()
        tmp.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    meta = {"episode": episode.id, "episode_kind": episode.kind, "camera": camera, "fps": fps,
            "playback_speed": speed, "width": width, "height": height,
            "video_frames": len(indices), "distinct_recorded_frames": len(set(indices)),
            "first_tick": episode.ticks[indices[0]], "last_tick": episode.ticks[indices[-1]],
            "wall_s": elapsed, "video_frames_per_wall_s": len(indices) / elapsed,
            "profile_s": timing, "mp4_sha256": digest, "banner": banner,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    if progress:
        progress(1.0)
    return meta


def _job(conn, path, output, options):
    try:
        episode = load_episode(path)
        meta = export(episode, output, progress=lambda f: conn.send(("progress", f)), **options)
        conn.send(("done", meta))
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", help="studio episode directory or Phase 3.1 .npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=CAMERA_PRESETS, default="cinematic")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    meta = export(load_episode(args.episode), args.output, args.camera, args.fps, args.speed,
                  args.width, args.height)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
