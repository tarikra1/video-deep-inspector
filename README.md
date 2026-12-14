# Video Deep Inspector (`video-deep-inspector`)

[![CI](https://github.com/tarikra1/video-deep-inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/tarikra1/video-deep-inspector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/tarikra1/video-deep-inspector?include_prereleases)](https://github.com/tarikra1/video-deep-inspector/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

> Low-token multimodal video analysis CLI combining scene-cut pacing telemetry, timestamped single-image contact sheets, dominant HEX palettes, and offline faster-whisper transcripts.

---

## Why `video-deep-inspector` Exists

Feeding raw `.mp4` video streams directly into multimodal LLMs burns tens of thousands of vision tokens per minute while still missing exact frame-cut cadence, variable-frame-rate (VFR) drift, and audio loudness telemetry. `video-deep-inspector` distills any video into one lightweight `summary.md` + `analysis.json` (scene-aligned transcript, cuts/minute, shot duration distribution, dominant `#HEX` palette) plus a single timestamped contact-sheet grid image—cutting AI agent video comprehension cost by over 90%.

---

## Architecture

```mermaid
flowchart TD
    A["Local Video or Web URL"] --> B["ffprobe Stream & VFR Audit"]
    B --> C["FFmpeg Scene-Cut Detector & Pacing Metrics"]
    B --> D["Single-Grid Timestamped Contact Sheet (.jpg)"]
    B --> E["Dominant #HEX Color Palette Extractor"]
    B --> F["Offline INT8/CUDA faster-whisper Transcript"]
    C & D & E & F --> G["Scene-Aligned summary.md + analysis.json (95% Token Savings)"]
```

---

## Installation

```bash
# Core lightweight CLI & library
pip install git+https://github.com/tarikra1/video-deep-inspector.git

# Local editable development setup with test suite
git clone https://github.com/tarikra1/video-deep-inspector.git
cd video-deep-inspector
pip install -e ".[dev]"
```

Optional runtime extras (when applicable):

```bash
pip install "video-deep-inspector[whisper,download]"
```

---

## Quick Start

### Command-Line Interface (`video-inspect`)

```bash
# Inspect version and structured package diagnostics
video-inspect --version
video-inspect --info-json

# Run full offline inspection (transcript + scene cuts + palette + 1-image contact sheet)
video-inspect ./edit_v3.mp4 -o ./video_report --whisper-model base

# Fast visual & pacing audit without speech transcription
video-inspect ./broll_montage.mp4 -o ./pacing_audit --no-transcribe
```

### Python API

```python
import video_deep_inspector

print(video_deep_inspector.__version__)
```

---

## Maintainer Workflow & OpenAI Codex Automation

This repository includes an explicit [`AGENTS.md`](AGENTS.md) operational contract designed for **OpenAI Codex** and automated maintainer workflows:

- **Automated Pull Request Verification:** Multi-version Python matrix (`3.10`, `3.11`, `3.12`) executes `pytest` on every push and pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Zero-Touch Tag & Release Publishing:** Merging a version bump into `main` triggers [`.github/workflows/release.yml`](.github/workflows/release.yml) to verify tests, create an annotated Git tag, and publish official GitHub Release notes.
- **Triage & Security Guardrails:** Contributors and Codex agents follow strict zero-PII, cross-platform path portability, and deterministic unit-test coverage rules documented in [`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Running Tests

```bash
pytest
```

## License

Released under the [MIT License](LICENSE). Maintained by [@tarikra1](https://github.com/tarikra1).
