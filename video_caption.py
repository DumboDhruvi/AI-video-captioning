"""AI Video Captioning engine with TimeSformer-GPT2, SRT/VTT export, CLI, and offline demo fallback."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__version__ = "1.0.0"

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_MODEL_ID = os.environ.get("CAPTION_MODEL_ID", "Neleac/timesformer-gpt2-video-captioning")
DEFAULT_IMAGE_PROCESSOR_ID = os.environ.get("IMAGE_PROCESSOR_ID", "MCG-NJU/videomae-base")
DEFAULT_TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "gpt2")

DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    "cooking": {
        "title": "Chef Preparing Pasta",
        "duration_s": 12.0,
        "caption": (
            "A chef chops fresh basil and garlic on a wooden cutting board before tossing "
            "steaming pasta with tomato sauce in a stainless steel pan on a gas stove."
        ),
    },
    "nature": {
        "title": "Coastal Sunset Drone Shot",
        "duration_s": 15.0,
        "caption": (
            "An aerial drone glides slowly above turquoise ocean waves crashing against rocky "
            "cliffs as golden sunset light reflects across the horizon."
        ),
    },
    "sports": {
        "title": "Skateboarder at the Park",
        "duration_s": 9.0,
        "caption": (
            "A skateboarder accelerates down a concrete ramp, performs a kickflip over a rail, "
            "and lands cleanly while onlookers applaud in the background."
        ),
    },
}


@dataclass
class CaptionResult:
    """Structured output of a video captioning run."""

    caption: str
    duration_s: float
    backend: str
    model_id: str
    source: str
    srt: str
    vtt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_runtime_capabilities() -> dict[str, bool]:
    """Detect whether optional ML, video, and desktop GUI dependencies are installed."""
    caps = {
        "av": importlib.util.find_spec("av") is not None,
        "numpy": importlib.util.find_spec("numpy") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "pyqt5": importlib.util.find_spec("PyQt5") is not None,
        "cuda": False,
    }
    if caps["torch"]:
        try:
            import torch

            caps["cuda"] = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            caps["cuda"] = False
    return caps


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp ``HH:MM:SS.mmm``."""
    return format_timestamp_srt(seconds).replace(",", ".")


def build_srt(caption: str, duration_s: float = 10.0) -> str:
    """Build a valid single-cue SRT subtitle string."""
    clean = caption.strip()
    end_s = max(1.0, float(duration_s))
    return f"1\n{format_timestamp_srt(0.0)} --> {format_timestamp_srt(end_s)}\n{clean}\n"


def build_vtt(caption: str, duration_s: float = 10.0) -> str:
    """Build a valid WebVTT subtitle string."""
    clean = caption.strip()
    end_s = max(1.0, float(duration_s))
    return f"WEBVTT\n\n{format_timestamp_vtt(0.0)} --> {format_timestamp_vtt(end_s)}\n{clean}\n"


def generate_demo_caption(scenario: str = "cooking") -> CaptionResult:
    """Return a deterministic offline demo CaptionResult."""
    key = scenario if scenario in DEMO_SCENARIOS else "cooking"
    info = DEMO_SCENARIOS[key]
    caption = str(info["caption"])
    duration_s = float(info["duration_s"])
    return CaptionResult(
        caption=caption,
        duration_s=duration_s,
        backend="offline-demo",
        model_id="demo-fixture",
        source=str(info["title"]),
        srt=build_srt(caption, duration_s),
        vtt=build_vtt(caption, duration_s),
    )


def load_model_and_processor(
    model_id: str | None = None,
    image_processor_id: str | None = None,
    tokenizer_id: str | None = None,
) -> tuple[Any, Any, Any, str]:
    """Load the HuggingFace TimeSformer-GPT2 captioning model, processor, and tokenizer."""
    import torch
    from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

    resolved_model = model_id or DEFAULT_MODEL_ID
    resolved_processor = image_processor_id or DEFAULT_IMAGE_PROCESSOR_ID
    resolved_tokenizer = tokenizer_id or DEFAULT_TOKENIZER_ID

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_processor = AutoImageProcessor.from_pretrained(resolved_processor)
    tokenizer = AutoTokenizer.from_pretrained(resolved_tokenizer)
    model = VisionEncoderDecoderModel.from_pretrained(resolved_model).to(device)
    model.eval()
    return image_processor, tokenizer, model, device


def extract_frames(video_path: str | Path, model: Any) -> tuple[list[Any], float]:
    """Sample evenly spaced RGB frames and return ``(frames, duration_seconds)``."""
    import av
    import numpy as np

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    clip_len = int(model.config.encoder.num_frames)
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        all_frames: list[Any] = []
        seg_len = int(getattr(stream, "frames", 0) or 0)

        if seg_len > 0:
            indices = set(np.linspace(0, seg_len, num=clip_len, endpoint=False).astype(np.int64))
            container.seek(0)
            for i, frame in enumerate(container.decode(video=0)):
                if i in indices:
                    all_frames.append(frame.to_ndarray(format="rgb24"))
        else:
            decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
            if decoded:
                indices = np.linspace(0, len(decoded), num=min(clip_len, len(decoded)), endpoint=False).astype(
                    np.int64
                )
                all_frames = [decoded[idx] for idx in indices]

        if not all_frames:
            raise ValueError(f"No video frames could be decoded from: {path}")

        duration_s = 10.0
        if stream.duration and stream.time_base:
            duration_s = max(1.0, float(stream.duration * stream.time_base))
        elif container.duration:
            duration_s = max(1.0, float(container.duration / 1_000_000))

        return all_frames, duration_s
    finally:
        container.close()


def generate_caption(
    video_path: str | Path,
    model_id: str | None = None,
    min_length: int = 30,
    max_length: int = 150,
    num_beams: int = 4,
) -> CaptionResult:
    """Generate a caption and SRT/VTT subtitles for a local video file."""
    resolved_model = model_id or DEFAULT_MODEL_ID
    image_processor, tokenizer, model, device = load_model_and_processor(model_id=resolved_model)
    frames, duration_s = extract_frames(video_path, model)

    pixel_values = image_processor(frames, return_tensors="pt").pixel_values.to(device)
    tokens = model.generate(
        pixel_values,
        min_length=min_length,
        max_length=max_length,
        num_beams=num_beams,
        no_repeat_ngram_size=2,
        early_stopping=True,
    )
    caption = tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    return CaptionResult(
        caption=caption,
        duration_s=round(duration_s, 2),
        backend=f"timesformer-gpt2 ({device})",
        model_id=resolved_model,
        source=str(Path(video_path).name),
        srt=build_srt(caption, duration_s),
        vtt=build_vtt(caption, duration_s),
    )


def caption_video(
    video_path: str | Path | None = None,
    demo_scenario: str = "cooking",
    allow_fallback: bool = True,
) -> CaptionResult:
    """Run real inference when possible, optionally falling back to an offline demo caption."""
    if video_path is None:
        return generate_demo_caption(demo_scenario)

    try:
        return generate_caption(video_path)
    except Exception as exc:
        if not allow_fallback:
            raise
        logger.warning("Live captioning unavailable (%s); returning offline demo fallback.", exc)
        fallback = generate_demo_caption(demo_scenario)
        fallback.source = Path(video_path).name
        return fallback


def launch_pyqt_gui() -> None:
    """Launch the legacy PyQt5 desktop GUI (requires PyQt5 installed)."""
    from PyQt5.QtCore import QThread, pyqtSignal
    from PyQt5.QtWidgets import QApplication, QFileDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

    class CaptionThread(QThread):
        update_caption = pyqtSignal(str)

        def __init__(self, video_path: str) -> None:
            super().__init__()
            self.video_path = video_path

        def run(self) -> None:
            try:
                result = generate_caption(self.video_path)
                self.update_caption.emit(result.caption)
            except Exception as exc:  # noqa: BLE001
                self.update_caption.emit(f"Error: {exc}")

    class MainWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.caption_thread: CaptionThread | None = None
            layout = QVBoxLayout()
            self.path_entry = QLineEdit(self)
            self.path_entry.setPlaceholderText("Enter path to a video file or browse...")
            layout.addWidget(self.path_entry)

            browse_button = QPushButton("Browse", self)
            browse_button.clicked.connect(self.open_file_dialog)
            layout.addWidget(browse_button)

            self.caption_label = QLabel("Caption will appear here...", self)
            self.caption_label.setWordWrap(True)
            layout.addWidget(self.caption_label)

            generate_button = QPushButton("Generate Caption", self)
            generate_button.clicked.connect(self.start_captioning)
            layout.addWidget(generate_button)

            self.setLayout(layout)
            self.setWindowTitle("Video Caption Generator")

        def open_file_dialog(self) -> None:
            file_name, _ = QFileDialog.getOpenFileName(
                self, "Select Video", "", "Video Files (*.mp4 *.avi *.mov);;All Files (*)"
            )
            if file_name:
                self.path_entry.setText(file_name)

        def start_captioning(self) -> None:
            video_path = self.path_entry.text().strip()
            if video_path:
                self.caption_label.setText("Generating caption...")
                self.caption_thread = CaptionThread(video_path)
                self.caption_thread.update_caption.connect(self.caption_label.setText)
                self.caption_thread.start()

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for video captioning."""
    parser = argparse.ArgumentParser(description="AI Video Captioning (TimeSformer-GPT2 + SRT/VTT export)")
    parser.add_argument("--video", type=str, default=None, help="Path to input video file (.mp4, .avi, .mov)")
    parser.add_argument("--demo", choices=sorted(DEMO_SCENARIOS.keys()), default=None, help="Run offline demo scenario")
    parser.add_argument("--format", choices=["txt", "srt", "vtt"], default="txt", help="Output format")
    parser.add_argument("--output", type=str, default=None, help="Optional output file path")
    parser.add_argument("--gui", action="store_true", help="Launch legacy PyQt5 desktop GUI")
    args = parser.parse_args(argv)

    if args.gui:
        launch_pyqt_gui()
        return 0

    if args.demo is not None:
        result = generate_demo_caption(args.demo)
    elif args.video:
        result = caption_video(args.video, allow_fallback=False)
    else:
        result = generate_demo_caption("cooking")

    text = result.caption if args.format == "txt" else (result.srt if args.format == "srt" else result.vtt)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
