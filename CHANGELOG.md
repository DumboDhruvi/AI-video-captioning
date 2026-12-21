# Changelog

All notable changes to `AI-video-captioning` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- Offline-ready Streamlit dashboard (`app.py`) with demo scenarios, video upload, runtime capability detection, and SRT/WebVTT/TXT downloads.
- Subtitle formatting helpers (`format_timestamp_srt`, `format_timestamp_vtt`, `build_srt`, `build_vtt`).
- CLI interface (`--demo`, `--video`, `--format txt|srt|vtt`, `--output`, `--gui`).
- Deterministic offline demo fallback (`generate_demo_caption`, `caption_video`).
- Environment variable configuration (`CAPTION_MODEL_ID`, `IMAGE_PROCESSOR_ID`, `TOKENIZER_ID`) and `.env.example`.
- Offline `pytest` suite (`tests/test_captioning.py`) including Streamlit `AppTest` smoke test.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `ruff` and `pytest`.
- `README.md`, MIT `LICENSE`, `.gitignore`, `requirements.txt`, and `pyproject.toml`.

### Fixed
- Converted `av`, `numpy`, `torch`, `transformers`, and `PyQt5` to lazy optional imports.
- Fixed CUDA device mismatch bug by calling `.to(device)` on the loaded model and `.eval()`.
- Added fallback frame sampling in `extract_frames` when containers report `stream.frames == 0`.
- Added exception handling inside legacy PyQt5 `CaptionThread.run()`.
