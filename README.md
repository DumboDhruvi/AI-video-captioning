# AI Video Captioning

[![CI](https://github.com/DumboDhruvi/AI-video-captioning/actions/workflows/ci.yml/badge.svg)](https://github.com/DumboDhruvi/AI-video-captioning/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)

Generate natural-language descriptions and export **SRT / WebVTT / TXT** subtitles from videos using **TimeSformer-GPT2** (`Neleac/timesformer-gpt2-video-captioning`) with PyAV frame extraction, a modern **Streamlit dashboard**, CLI, optional legacy **PyQt5 GUI**, and an instant **offline demo mode**.

---

## Features

- **Offline Demo Mode**: Test the dashboard and subtitle exporters immediately with zero GPU, model downloads, or API keys.
- **TimeSformer-GPT2 Inference**: Automatically runs on CUDA when available (or CPU) with proper `model.to(device)` and `model.eval()`.
- **Resilient Frame Extraction**: Handles containers that report zero frame counts by falling back to full-stream sampling.
- **Multi-Format Export**: Generates valid `.srt`, `.vtt` (WebVTT), and plain `.txt` transcripts from the CLI or Streamlit UI.
- **Lazy Optional Dependencies**: Core CLI, subtitle builders, and Streamlit demo work cleanly without installing heavy ML or GUI packages.

---

## Project Structure

```text
AI-video-captioning/
├── app.py                   # Offline-ready Streamlit dashboard
├── video_caption.py         # Core engine, SRT/VTT exporters, CLI, and legacy PyQt5 GUI
├── tests/
│   └── test_captioning.py   # Offline pytest & Streamlit AppTest suite
├── requirements.txt         # Full ML + Streamlit dependencies
├── pyproject.toml           # Metadata, optional extras ([ml], [gui], [dev]), ruff/pytest config
├── .env.example             # Optional HuggingFace model ID overrides
├── CHANGELOG.md             # Release history
└── LICENSE                  # MIT License
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/DumboDhruvi/AI-video-captioning.git
cd AI-video-captioning

python3 -m venv .venv
source .venv/bin/activate

# Lightweight demo & dashboard install (no PyTorch download)
pip install -e ".[dev]"

# Full video captioning ML install (PyAV, NumPy, PyTorch, Transformers)
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

### 3. Run via CLI

```bash
# Instant offline demo (SRT output)
python video_caption.py --demo cooking --format srt

# Write WebVTT subtitles to disk
python video_caption.py --demo nature --format vtt --output caption.vtt

# Caption a local video file (requires [ml] dependencies)
python video_caption.py --video path/to/video.mp4 --format srt --output caption.srt

# Launch legacy PyQt5 GUI (requires [gui] extra)
python video_caption.py --gui
```

### 4. Run Linter & Tests

```bash
ruff check .
pytest -v
```

---

## Configuration & Environment Variables

Copy `.env.example` to override default HuggingFace model IDs:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CAPTION_MODEL_ID` | `Neleac/timesformer-gpt2-video-captioning` | HuggingFace VisionEncoderDecoderModel ID. |
| `IMAGE_PROCESSOR_ID` | `MCG-NJU/videomae-base` | HuggingFace AutoImageProcessor ID. |
| `TOKENIZER_ID` | `gpt2` | HuggingFace AutoTokenizer ID. |

---

## License

This project is licensed under the [MIT License](LICENSE).
