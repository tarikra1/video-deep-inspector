#!/usr/bin/env python3
"""
Fast Comprehensive Video Analyzer (video-deep-analyzer)
All-in-one local pipeline for rapid, multimodal AI video understanding:
1. URL auto-download via yt-dlp (capped at 720p H.264 MP4 for speed) or local file probe.
2. Fast proxy normalization (--make-proxy) into lightweight 720p/480p H.264 AAC MP4.
3. Scene cut detection + pacing metrics (cuts/min, avg/min/max shot duration, VFR check).
4. Timestamped visual Contact Sheet generation (single image grid to inspect whole video in 1 read).
5. Dominant Hex color palette extraction via ffmpeg palettegen.
6. Ultra-fast local speech transcription via faster-whisper (INT8 + VAD) with word/segment timestamps.
7. Scene-by-scene alignment merging visual shots with spoken transcript into analysis.json & summary.md.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

URL_PATTERNS = (
    "http://",
    "https://",
    "www.youtube.com",
    "youtu.be",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "facebook.com",
    "fb.watch",
    "vimeo.com",
    "loom.com",
    "linkedin.com",
    "reddit.com",
)


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(f"[video-deep-analyzer] {msg}", file=sys.stderr, flush=True)


def is_url(target: str) -> bool:
    low = target.strip().lower()
    return any(low.startswith(p) or p in low for p in URL_PATTERNS)


def fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round((seconds - int(seconds)) * 1000))
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def fmt_short_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def download_url(url: str, out_dir: Path, max_height: int = 720, quiet: bool = False) -> tuple[Path, dict]:
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp is not installed or not in PATH.")
    log(f"Downloading URL at <= {max_height}p MP4 via yt-dlp...", quiet)
    out_tmpl = str(out_dir / "source_video.%(ext)s")
    info_meta = {}

    meta_cmd = ["yt-dlp", "--dump-single-json", "--no-playlist", "--no-warnings", url]
    meta_proc = subprocess.run(meta_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if meta_proc.returncode == 0 and meta_proc.stdout.strip():
        try:
            raw = json.loads(meta_proc.stdout)
            info_meta = {
                "title": raw.get("title"),
                "uploader": raw.get("uploader"),
                "duration": raw.get("duration"),
                "view_count": raw.get("view_count"),
                "like_count": raw.get("like_count"),
                "webpage_url": raw.get("webpage_url", url),
                "description": (raw.get("description") or "")[:1000],
            }
        except json.JSONDecodeError:
            pass

    dl_cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/bv*[height<={max_height}]+ba/b",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl,
        url,
    ]
    proc = subprocess.run(dl_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()}")

    candidates = sorted(out_dir.glob("source_video.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    video_files = [c for c in candidates if c.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if not video_files:
        raise RuntimeError("yt-dlp finished but no output video file was found.")
    return video_files[0], info_meta


def probe_media(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def parse_rate(rate_str: str) -> float:
        if not rate_str or rate_str == "0/0":
            return 0.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            return float(num) / float(den) if float(den) != 0 else 0.0
        return float(rate_str)

    r_fps = parse_rate(v_stream.get("r_frame_rate", "30/1"))
    avg_fps = parse_rate(v_stream.get("avg_frame_rate", "0/0"))
    is_vfr = avg_fps > 0 and r_fps > 0 and (abs(avg_fps - r_fps) / r_fps) > 0.015

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or video_path.stat().st_size)

    aspect = "unknown"
    if width and height:
        ratio = width / height
        if abs(ratio - 16 / 9) < 0.08:
            aspect = "16:9 (Landscape)"
        elif abs(ratio - 9 / 16) < 0.08:
            aspect = "9:16 (Vertical/Reels)"
        elif abs(ratio - 1.0) < 0.08:
            aspect = "1:1 (Square)"
        elif abs(ratio - 4 / 5) < 0.08:
            aspect = "4:5 (Portrait Feed)"
        else:
            aspect = f"{width}:{height} ({ratio:.2f})"

    return {
        "file_name": video_path.name,
        "file_path": str(video_path.resolve()),
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "duration_sec": round(duration, 3),
        "duration_formatted": fmt_ts(duration),
        "width": width,
        "height": height,
        "aspect_ratio": aspect,
        "video_codec": v_stream.get("codec_name", "unknown"),
        "fps": round(r_fps, 3),
        "avg_fps": round(avg_fps, 3),
        "is_vfr": is_vfr,
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_sample_rate": int(a_stream.get("sample_rate", 0)) if a_stream and a_stream.get("sample_rate") else None,
    }


def build_fast_proxy(video_path: Path, out_dir: Path, height: int = 720, quiet: bool = False) -> Path:
    proxy_path = out_dir / f"proxy_{height}p.mp4"
    log(f"Creating lightweight {height}p H.264 MP4 proxy for direct AI reading...", quiet)
    vf = f"scale=-2:'min({height},ih)'"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "26",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-ac",
        "1",
        "-movflags",
        "+faststart",
        str(proxy_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return proxy_path


def detect_scene_cuts(video_path: Path, duration: float, fps: float, threshold: float = 0.28, quiet: bool = False) -> tuple[list[float], dict]:
    log(f"Detecting scene cuts (threshold={threshold})...", quiet)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        f"scale=320:-2,select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = proc.stderr or ""
    cuts = []
    min_gap = max(2.0 / max(fps, 24.0), 0.12)
    for m in re.finditer(r"pts_time:([0.9.]+)".replace("0.9", "0-9"), stderr):
        t = float(m.group(1))
        if t > 0.08 and (not cuts or (t - cuts[-1]) >= min_gap):
            cuts.append(round(t, 3))

    boundaries = [0.0] + [c for c in cuts if c < max(0.0, duration - 0.1)] + [round(duration, 3)]
    shots = []
    for i in range(len(boundaries) - 1):
        s_start = boundaries[i]
        s_end = boundaries[i + 1]
        s_dur = round(max(0.0, s_end - s_start), 3)
        if s_dur <= 0:
            continue
        shots.append(
            {
                "shot_index": len(shots) + 1,
                "start": s_start,
                "end": s_end,
                "start_formatted": fmt_ts(s_start),
                "end_formatted": fmt_ts(s_end),
                "duration": s_dur,
            }
        )

    durations = [s["duration"] for s in shots] or [duration]
    avg_shot = sum(durations) / len(durations)
    cuts_per_min = (len(cuts) / (duration / 60.0)) if duration > 0 else 0.0

    if avg_shot < 1.8:
        pacing_label = "Hyper-fast / Viral Hook Pacing (<1.8s avg shot)"
    elif avg_shot < 3.5:
        pacing_label = "Dynamic / Commercial Pacing (1.8s–3.5s avg shot)"
    elif avg_shot < 7.0:
        pacing_label = "Moderate / Storytelling Pacing (3.5s–7.0s avg shot)"
    else:
        pacing_label = "Slow / Continuous / Talking-Head Pacing (>7.0s avg shot)"

    stats = {
        "cut_count": len(cuts),
        "shot_count": len(shots),
        "cuts_per_minute": round(cuts_per_min, 1),
        "avg_shot_sec": round(avg_shot, 2),
        "min_shot_sec": round(min(durations), 2),
        "max_shot_sec": round(max(durations), 2),
        "pacing_style": pacing_label,
        "cut_timestamps": cuts,
        "shots": shots,
    }
    return cuts, stats


def generate_contact_sheets(
    video_path: Path,
    out_dir: Path,
    duration: float,
    cols: int = 5,
    max_tiles: int = 30,
    tile_width: int = 384,
    quiet: bool = False,
) -> list[str]:
    log("Generating timestamped visual contact sheet...", quiet)
    if duration <= 0:
        return []
    target_tiles = min(max_tiles, max(6, int(math.ceil(duration / 2.0))))
    rows = max(1, int(math.ceil(target_tiles / cols)))
    interval = max(0.25, duration / target_tiles)
    fps_expr = f"1/{interval:.4f}"

    sheet_pattern = out_dir / "contact_sheet_%02d.jpg"
    vf = (
        f"fps={fps_expr},"
        f"scale={tile_width}:-2,"
        f"drawtext=text='%{{pts\\:hms}}':x=8:y=h-th-8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=4,"
        f"tile={cols}x{rows}:padding=4:margin=4:color=0x111111"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-q:v",
        "3",
        str(sheet_pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        # Fallback without drawtext if ffmpeg build lacks libfreetype
        vf_fallback = f"fps={fps_expr},scale={tile_width}:-2,tile={cols}x{rows}:padding=4:margin=4:color=0x111111"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-y", "-i", str(video_path), "-vf", vf_fallback, "-q:v", "3", str(sheet_pattern)],
            capture_output=True,
            check=False,
        )

    sheets = sorted(str(p.resolve()) for p in out_dir.glob("contact_sheet_*.jpg"))
    return sheets


def extract_key_frames(video_path: Path, shots: list[dict], out_dir: Path, max_frames: int = 16, quiet: bool = False) -> list[dict]:
    frames_dir = out_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    log(f"Extracting up to {max_frames} representative shot keyframes...", quiet)

    selected_shots = shots
    if len(shots) > max_frames:
        step = len(shots) / max_frames
        selected_shots = [shots[int(i * step)] for i in range(max_frames)]

    extracted = []
    for idx, shot in enumerate(selected_shots, start=1):
        mid_t = round((shot["start"] + shot["end"]) / 2.0, 3)
        out_img = frames_dir / f"shot_{idx:02d}_{int(mid_t * 1000):07d}ms.jpg"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-ss",
            str(mid_t),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale='min(960,iw)':-2",
            "-q:v",
            "3",
            str(out_img),
        ]
        subprocess.run(cmd, capture_output=True, check=False)
        if out_img.exists():
            extracted.append(
                {
                    "shot_index": shot["shot_index"],
                    "timestamp": mid_t,
                    "timestamp_formatted": fmt_ts(mid_t),
                    "path": str(out_img.resolve()),
                }
            )
    return extracted


def _read_png_rgb_colors(png_path: Path, max_colors: int = 8) -> list[str]:
    """Read raw RGB colors directly from an ffmpeg palettegen PNG (supports RGB, RGBA, and PLTE indexed PNGs)."""
    try:
        raw_bytes = png_path.read_bytes()
        if raw_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            return []
        pos = 8
        width = height = bit_depth = color_type = 0
        idat_chunks = []
        plte_colors = []
        while pos < len(raw_bytes):
            length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
            chunk_type = raw_bytes[pos + 4 : pos + 8]
            chunk_data = raw_bytes[pos + 8 : pos + 8 + length]
            pos += 12 + length
            if chunk_type == b"IHDR":
                width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk_data)
            elif chunk_type == b"PLTE":
                for i in range(0, len(chunk_data), 3):
                    if i + 2 < len(chunk_data):
                        r, g, b = chunk_data[i], chunk_data[i + 1], chunk_data[i + 2]
                        hex_col = f"#{r:02X}{g:02X}{b:02X}"
                        if hex_col not in plte_colors and hex_col != "#000000":
                            plte_colors.append(hex_col)
            elif chunk_type == b"IDAT":
                idat_chunks.append(chunk_data)
            elif chunk_type == b"IEND":
                break
        if color_type == 3 and plte_colors:
            return plte_colors[:max_colors]
        if bit_depth != 8 or color_type not in (2, 6) or not idat_chunks:
            return []
        bpp = 4 if color_type == 6 else 3
        decompressed = zlib.decompress(b"".join(idat_chunks))
        stride = width * bpp
        seen = []
        offset = 0
        prev_row = bytearray(stride)
        for _ in range(height):
            filter_type = decompressed[offset]
            row = bytearray(decompressed[offset + 1 : offset + 1 + stride])
            offset += 1 + stride
            if filter_type == 1:  # Sub
                for i in range(bpp, stride):
                    row[i] = (row[i] + row[i - bpp]) & 0xFF
            elif filter_type == 2:  # Up
                for i in range(stride):
                    row[i] = (row[i] + prev_row[i]) & 0xFF
            elif filter_type not in (0,):
                prev_row = row
                continue
            prev_row = row
            for x in range(0, stride, bpp):
                r, g, b = row[x], row[x + 1], row[x + 2]
                a = row[x + 3] if bpp == 4 else 255
                if a < 128:
                    continue
                hex_col = f"#{r:02X}{g:02X}{b:02X}"
                if hex_col not in seen:
                    seen.append(hex_col)
                if len(seen) >= max_colors:
                    return seen
        return seen
    except Exception:
        return []


def extract_color_palette(video_path: Path, out_dir: Path, max_colors: int = 8, quiet: bool = False) -> dict:
    log("Sampling dominant color palette...", quiet)
    pal_png = out_dir / "palette.png"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1,scale=160:-2,palettegen=max_colors={max_colors}:stats_mode=diff",
        str(pal_png),
    ]
    subprocess.run(cmd, capture_output=True, check=False)
    hex_colors = _read_png_rgb_colors(pal_png, max_colors=max_colors) if pal_png.exists() else []
    return {
        "palette_image": str(pal_png.resolve()) if pal_png.exists() else None,
        "dominant_hex": hex_colors,
    }


def analyze_audio_loudness(video_path: Path, quiet: bool = False) -> dict:
    log("Measuring audio loudness & silence profile...", quiet)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-af",
        "ebur128=framelog=verbose",
        "-vn",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = proc.stderr or ""
    i_match = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", stderr)
    lra_match = re.findall(r"LRA:\s*(-?[0-9.]+)\s*LU", stderr)
    tp_match = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", stderr)
    return {
        "integrated_lufs": float(i_match[-1]) if i_match else None,
        "loudness_range_lu": float(lra_match[-1]) if lra_match else None,
        "true_peak_dbfs": float(tp_match[-1]) if tp_match else None,
    }


def transcribe_audio(
    video_path: Path,
    out_dir: Path,
    model_size: str = "base",
    language: str | None = None,
    quiet: bool = False,
) -> dict:
    wav_path = out_dir / "audio_16k.wav"
    log("Extracting 16kHz mono audio for fast speech recognition...", quiet)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not wav_path.exists():
        return {"engine": None, "language": None, "segments": [], "full_text": ""}

    try:
        from faster_whisper import WhisperModel

        device = "cpu"
        compute_type = "int8"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
                compute_type = "float16"
        except ImportError:
            pass

        log(f"Transcribing with faster-whisper (model={model_size}, device={device}, compute={compute_type})...", quiet)
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        # Decode 16kHz mono PCM WAV via wave+numpy to bypass PyAV metadata_errors incompatibility
        import wave as _wave
        import numpy as _np

        with _wave.open(str(wav_path), "rb") as _wf:
            _audio_input = (
                _np.frombuffer(_wf.readframes(_wf.getnframes()), dtype=_np.int16).astype(_np.float32) / 32768.0
            )
        seg_gen, info = model.transcribe(
            _audio_input,
            language=language,
            beam_size=5,
            vad_filter=True,
            word_timestamps=True,
        )
        segments = []
        full_parts = []
        for seg in seg_gen:
            text = seg.text.strip()
            if not text:
                continue
            words = []
            if seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": w.word.strip(),
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                        }
                    )
            segments.append(
                {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "start_formatted": fmt_ts(seg.start),
                    "end_formatted": fmt_ts(seg.end),
                    "text": text,
                    "words": words,
                }
            )
            full_parts.append(text)

        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass

        total_words = sum(len(s["text"].split()) for s in segments)
        spoken_dur = sum(max(0.0, s["end"] - s["start"]) for s in segments)
        wpm = round((total_words / (spoken_dur / 60.0)), 1) if spoken_dur > 2.0 else 0.0

        return {
            "engine": f"faster-whisper ({model_size}, {device}/{compute_type})",
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "word_count": total_words,
            "speaking_wpm": wpm,
            "segments": segments,
            "full_text": " ".join(full_parts),
        }
    except ImportError:
        pass

    try:
        import whisper

        log(f"Transcribing with openai-whisper (model={model_size})...", quiet)
        model = whisper.load_model(model_size)
        res = model.transcribe(str(wav_path), language=language)
        segments = [
            {
                "start": round(s["start"], 3),
                "end": round(s["end"], 3),
                "start_formatted": fmt_ts(s["start"]),
                "end_formatted": fmt_ts(s["end"]),
                "text": s["text"].strip(),
            }
            for s in res.get("segments", [])
            if s.get("text", "").strip()
        ]
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {
            "engine": f"openai-whisper ({model_size})",
            "language": res.get("language"),
            "segments": segments,
            "full_text": (res.get("text") or "").strip(),
        }
    except ImportError:
        log("Neither faster-whisper nor openai-whisper is installed; skipping local transcription.", quiet)
        return {"engine": None, "language": None, "segments": [], "full_text": ""}


def align_shots_and_transcript(shots: list[dict], segments: list[dict], keyframes: list[dict]) -> list[dict]:
    kf_by_shot = {kf["shot_index"]: kf["path"] for kf in keyframes}
    timeline = []
    for shot in shots:
        s0, s1 = shot["start"], shot["end"]
        overlapping_text = []
        for seg in segments:
            overlap = min(s1, seg["end"]) - max(s0, seg["start"])
            if overlap > 0.15 or (seg["start"] >= s0 and seg["start"] < s1):
                overlapping_text.append(seg["text"])
        timeline.append(
            {
                "shot": shot["shot_index"],
                "time_range": f"{fmt_short_ts(s0)} -> {fmt_short_ts(s1)}",
                "start": s0,
                "end": s1,
                "duration_sec": shot["duration"],
                "spoken_dialogue": " ".join(overlapping_text).strip(),
                "keyframe_path": kf_by_shot.get(shot["shot_index"]),
            }
        )
    return timeline


def write_markdown_report(report: dict, md_path: Path) -> None:
    m = report["metadata"]
    p = report["pacing"]
    t = report["transcript"]
    pal = report["palette"]
    aud = report["audio_loudness"]

    lines = [
        f"# Video Deep Analysis Report: `{m['file_name']}`",
        "",
        "## 1. Technical & Format Overview",
        f"- **Duration:** `{m['duration_formatted']}` ({m['duration_sec']}s)",
        f"- **Resolution & Aspect:** `{m['width']}x{m['height']}` — {m['aspect_ratio']}",
        f"- **Codec & Frame Rate:** `{m['video_codec']}` @ `{m['fps']} fps`" + (" *(Variable Frame Rate detected)*" if m["is_vfr"] else ""),
        f"- **File Size:** `{m['size_mb']} MB`",
    ]
    if report.get("proxy_video_path"):
        lines.append(f"- **Fast AI Proxy MP4:** `{report['proxy_video_path']}`")
    if aud.get("integrated_lufs") is not None:
        lines.append(
            f"- **Audio Loudness:** `{aud['integrated_lufs']} LUFS` | Range: `{aud['loudness_range_lu']} LU` | Peak: `{aud['true_peak_dbfs']} dBFS`"
        )
    if pal.get("dominant_hex"):
        lines.append(f"- **Dominant Color Palette:** {', '.join(f'`{c}`' for c in pal['dominant_hex'])}")

    lines.extend(
        [
            "",
            "## 2. Editing & Pacing Metrics",
            f"- **Pacing Classification:** **{p['pacing_style']}**",
            f"- **Total Shots / Cuts:** `{p['shot_count']}` shots (`{p['cut_count']}` hard cuts)",
            f"- **Cut Frequency:** `{p['cuts_per_minute']} cuts/min`",
            f"- **Shot Lengths:** Avg `{p['avg_shot_sec']}s` | Fastest `{p['min_shot_sec']}s` | Longest `{p['max_shot_sec']}s`",
            "",
            "## 3. Visual Artifacts for Vision Inspection",
        ]
    )
    for cs in report.get("contact_sheets", []):
        lines.append(f"- **Contact Sheet:** `{cs}`")
    if pal.get("palette_image"):
        lines.append(f"- **Palette Swatch:** `{pal['palette_image']}`")

    lines.extend(
        [
            "",
            "## 4. Speech & Transcript Summary",
            f"- **Engine:** `{t.get('engine') or 'Skipped / No Audio'}`",
            f"- **Detected Language:** `{t.get('language') or 'N/A'}` | **Words:** `{t.get('word_count', 0)}` | **Pace:** `{t.get('speaking_wpm', 0)} WPM`",
            "",
            "### Full Transcript",
            f"> {t.get('full_text') or '(No speech detected)'}",
            "",
            "## 5. Aligned Shot-by-Shot Timeline",
            "",
            "| Shot | Time | Dur (s) | Spoken Audio / Dialogue |",
            "|---:|:---|---:|:---|",
        ]
    )
    for row in report.get("aligned_timeline", [])[:80]:
        spoken = (row["spoken_dialogue"] or "—").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row['shot']} | `{row['time_range']}` | {row['duration_sec']:.2f}s | {spoken} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Comprehensive Video Analyzer for AI Vision + Transcripts")
    parser.add_argument("source", help="Local video file path OR video URL (YouTube, Reels, TikTok, X)")
    parser.add_argument("-o", "--out-dir", help="Directory for output artifacts (default: temp folder)", default=None)
    parser.add_argument("--scene-threshold", type=float, default=0.28, help="FFmpeg scene cut sensitivity (0.05-0.9, default 0.28)")
    parser.add_argument("--max-keyframes", type=int, default=12, help="Max individual shot keyframes to save (default 12)")
    parser.add_argument("--max-tiles", type=int, default=30, help="Max tiles on contact sheet (default 30)")
    parser.add_argument("--whisper-model", default="base", help="Whisper model: tiny, base, small, medium, large-v3 (default base)")
    parser.add_argument("--language", default=None, help="Optional ISO language hint (e.g. ar, en, fr)")
    parser.add_argument("--no-transcribe", action="store_true", help="Skip audio transcription")
    parser.add_argument("--make-proxy", action="store_true", help="Also generate a lightweight 720p H.264 MP4 proxy for direct LLM reading")
    parser.add_argument("--proxy-height", type=int, default=720, help="Height for proxy MP4 when --make-proxy is enabled (default 720)")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress stderr progress logs")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="video_analysis_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    url_meta = {}
    if is_url(args.source):
        video_path, url_meta = download_url(args.source, out_dir, max_height=720, quiet=args.quiet)
    else:
        video_path = Path(args.source).expanduser().resolve()
        if not video_path.exists():
            print(json.dumps({"error": f"Video file not found: {video_path}"}), file=sys.stdout)
            sys.exit(1)

    meta = probe_media(video_path)
    proxy_path = None
    if args.make_proxy or (meta["size_mb"] > 45 and meta["duration_sec"] <= 180):
        proxy_file = build_fast_proxy(video_path, out_dir, height=args.proxy_height, quiet=args.quiet)
        proxy_path = str(proxy_file.resolve())

    _, pacing = detect_scene_cuts(
        video_path,
        duration=meta["duration_sec"],
        fps=meta["fps"],
        threshold=args.scene_threshold,
        quiet=args.quiet,
    )
    contact_sheets = generate_contact_sheets(
        video_path,
        out_dir,
        duration=meta["duration_sec"],
        max_tiles=args.max_tiles,
        quiet=args.quiet,
    )
    keyframes = extract_key_frames(
        video_path,
        pacing["shots"],
        out_dir,
        max_frames=args.max_keyframes,
        quiet=args.quiet,
    )
    palette = extract_color_palette(video_path, out_dir, quiet=args.quiet)
    loudness = analyze_audio_loudness(video_path, quiet=args.quiet) if meta["has_audio"] else {}

    if meta["has_audio"] and not args.no_transcribe:
        transcript = transcribe_audio(
            video_path,
            out_dir,
            model_size=args.whisper_model,
            language=args.language,
            quiet=args.quiet,
        )
    else:
        transcript = {"engine": None, "language": None, "segments": [], "full_text": ""}

    aligned_timeline = align_shots_and_transcript(pacing["shots"], transcript.get("segments", []), keyframes)

    elapsed = round(time.time() - t0, 2)
    report = {
        "analysis_seconds": elapsed,
        "output_directory": str(out_dir),
        "source_url_metadata": url_meta or None,
        "metadata": meta,
        "proxy_video_path": proxy_path,
        "pacing": pacing,
        "palette": palette,
        "audio_loudness": loudness,
        "contact_sheets": contact_sheets,
        "keyframes": keyframes,
        "transcript": transcript,
        "aligned_timeline": aligned_timeline,
        "agent_next_steps": [
            "Call read_file on contact_sheets[0] to visually see the entire video timeline at once.",
            "Call read_file on specific keyframes[i].path or proxy_video_path when deeper motion/visual inspection is needed.",
            "Combine visual observations with aligned_timeline and pacing metrics for the final breakdown.",
        ],
    }

    json_path = out_dir / "analysis.json"
    md_path = out_dir / "summary.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, md_path)

    log(f"Done in {elapsed}s -> {md_path}", args.quiet)
    print(
        json.dumps(
            {
                "status": "ok",
                "analysis_seconds": elapsed,
                "output_directory": str(out_dir),
                "summary_markdown": str(md_path),
                "analysis_json": str(json_path),
                "proxy_video_path": proxy_path,
                "contact_sheets": contact_sheets,
                "keyframe_count": len(keyframes),
                "shot_count": pacing["shot_count"],
                "pacing_style": pacing["pacing_style"],
                "dominant_hex": palette["dominant_hex"],
                "language": transcript.get("language"),
                "word_count": transcript.get("word_count", 0),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
