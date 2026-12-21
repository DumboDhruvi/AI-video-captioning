"""Offline tests for video_caption.py and Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import video_caption as vc

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_timestamp_and_subtitle_formatting():
    assert vc.format_timestamp_srt(0.0) == "00:00:00,000"
    assert vc.format_timestamp_srt(65.25) == "00:01:05,250"
    assert vc.format_timestamp_vtt(65.25) == "00:01:05.250"

    srt = vc.build_srt("Hello world", 12.5)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:12,500\nHello world")

    vtt = vc.build_vtt("Hello world", 12.5)
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:12.500\nHello world")


def test_generate_demo_caption_and_unknown_scenario():
    res = vc.generate_demo_caption("nature")
    assert res.backend == "offline-demo"
    assert "drone" in res.caption.lower()
    assert "WEBVTT" in res.vtt

    fallback = vc.generate_demo_caption("nonexistent")
    assert fallback.source == vc.DEMO_SCENARIOS["cooking"]["title"]


def test_caption_video_fallback_and_strict_mode():
    with patch("video_caption.generate_caption", side_effect=RuntimeError("no torch")):
        res = vc.caption_video("sample.mp4", allow_fallback=True)
        assert res.backend == "offline-demo"
        assert res.source == "sample.mp4"

        with pytest.raises(RuntimeError, match="no torch"):
            vc.caption_video("sample.mp4", allow_fallback=False)


def test_cli_demo_and_output_file(tmp_path, capsys):
    rc = vc.main(["--demo", "sports", "--format", "srt"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "00:00:00,000 -->" in out
    assert "skateboarder" in out.lower()

    out_file = tmp_path / "out.vtt"
    rc2 = vc.main(["--demo", "cooking", "--format", "vtt", "--output", str(out_file)])
    assert rc2 == 0
    assert out_file.read_text(encoding="utf-8").startswith("WEBVTT")


def test_runtime_capabilities_keys():
    caps = vc.get_runtime_capabilities()
    for key in ("av", "numpy", "torch", "transformers", "pyqt5", "cuda"):
        assert key in caps
        assert isinstance(caps[key], bool)


def test_streamlit_app_smoke():
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert "AI Video Captioning" in at.title[0].value

    demo_buttons = [b for b in at.button if b.label == "Generate Demo Caption"]
    assert len(demo_buttons) == 1
    demo_buttons[0].click().run()
    assert not at.exception
    assert len(at.metric) == 3
    assert len(at.success) >= 1
