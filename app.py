"""Streamlit dashboard for AI Video Captioning."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from video_caption import (
    DEMO_SCENARIOS,
    __version__,
    caption_video,
    generate_demo_caption,
    get_runtime_capabilities,
)

st.set_page_config(page_title="AI Video Captioning", page_icon="🎬", layout="wide")

st.title("🎬 AI Video Captioning")
st.caption(
    f"v{__version__} · Generate natural-language video descriptions and export SRT / WebVTT subtitles "
    "using TimeSformer-GPT2 (with an instant offline demo mode)."
)

caps = get_runtime_capabilities()
with st.sidebar:
    st.header("Runtime Status")
    for dep, ok in caps.items():
        st.write(f"{'✅' if ok else '⚠️'} `{dep}`")
    if not (caps["av"] and caps["torch"] and caps["transformers"]):
        st.info("Heavy ML packages are not installed in this environment. Use Offline Demo mode or install `requirements.txt`.")

tab_demo, tab_upload = st.tabs(["🧪 Offline Demo", "📤 Upload Video"])

with tab_demo:
    st.subheader("Try Offline Demo Scenarios")
    scenario_key = st.selectbox(
        "Choose a sample video scenario",
        options=list(DEMO_SCENARIOS.keys()),
        format_func=lambda k: DEMO_SCENARIOS[k]["title"],
        key="demo_scenario",
    )
    if st.button("Generate Demo Caption", type="primary", key="btn_demo_caption"):
        result = generate_demo_caption(scenario_key)
        st.session_state["last_result"] = result

with tab_upload:
    st.subheader("Upload a Video File")
    uploaded = st.file_uploader("Select a video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"], key="video_upload")
    allow_fallback = st.checkbox("Fall back to demo caption if ML libraries are unavailable", value=True)
    if uploaded is not None and st.button("Generate Caption", type="primary", key="btn_upload_caption"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        try:
            with st.spinner("Processing video frames and generating caption..."):
                result = caption_video(tmp_path, allow_fallback=allow_fallback)
                result.source = uploaded.name
                st.session_state["last_result"] = result
        except Exception as exc:  # noqa: BLE001
            st.error(f"Caption generation failed: {exc}")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Source", res.source)
    c2.metric("Duration", f"{res.duration_s:.1f}s")
    c3.metric("Backend", res.backend)

    st.subheader("Generated Caption")
    st.success(res.caption)

    col_srt, col_vtt = st.columns(2)
    with col_srt:
        st.text_area("SRT Subtitles", value=res.srt, height=130, key="preview_srt")
        st.download_button("📥 Download .srt", data=res.srt, file_name="caption.srt", mime="text/plain")
    with col_vtt:
        st.text_area("WebVTT Subtitles", value=res.vtt, height=130, key="preview_vtt")
        st.download_button("📥 Download .vtt", data=res.vtt, file_name="caption.vtt", mime="text/vtt")

    st.download_button("📥 Download Transcript (.txt)", data=res.caption, file_name="caption.txt", mime="text/plain")

st.divider()
st.caption("Built with Streamlit & TimeSformer-GPT2 · Licensed under MIT")
