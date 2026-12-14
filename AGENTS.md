# AGENTS.md — Maintainer & OpenAI Codex Operations Guide

## Project Overview
- **Repository:** `video-deep-inspector`
- **Python Package:** `video_deep_inspector` (`src/video_deep_inspector/`)
- **CLI Entrypoint:** `video-inspect`

## Local Verification Commands
Always run the full unit test suite before opening or merging a Pull Request:

```bash
pip install -e ".[dev]"
pytest -v
video-inspect --info-json
```

## Invariants for Codex Pull Request Reviews & Automated Triage
1. **Cross-Platform CI Portability:** Heavy GPU, audio, or OS-specific desktop libraries (`torch`, `whisperx`, `faster_whisper`, `pyautogui`, `pywinauto`, `winreg`) MUST remain lazily imported or safely guarded so core parsers, validators, and unit tests pass on headless Linux CI runners.
2. **Zero Hardcoded Paths or Secrets:** Never commit machine-specific paths (`C:\Users\...`, `/Users/...`), cloud-mount paths, API tokens, or proprietary brand data.
3. **Arabic / BiDi & Encoding Safety:** Read and write all text/JSON/SRT/WebVTT files explicitly with `encoding="utf-8"` and `ensure_ascii=False`. Never inject hidden BiDi watermark characters into source code.
4. **Release Discipline:** Bump `version` in `pyproject.toml` and `src/video_deep_inspector/__init__.py`, document user-visible changes in `CHANGELOG.md`, and let `.github/workflows/release.yml` tag and publish the GitHub Release after CI passes.
