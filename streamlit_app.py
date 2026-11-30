"""Streamlit Cloud UI for the Rupee Vision Lab analyzer.

The image-analysis implementation remains in ``backend.server``. This module
only owns presentation and passes uploaded bytes to the existing analyzer.
"""

from __future__ import annotations

import html as html_lib

import streamlit as st

from backend.server import analyze


st.set_page_config(
    page_title="Rupee Vision Lab — Currency Screening",
    page_icon="₹",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,700;1,600&display=swap');
:root { --ink:#102129; --muted:#66808a; --paper:#f6f3ec; --card:#fffdf8; --line:#dbe1dc; --teal:#007b72; --orange:#ec744d; }
html, body, [class*="css"] { font-family:Manrope,Arial,sans-serif; }
.stApp { background:var(--paper); color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"] { right:1rem; }
[data-testid="stMainBlockContainer"] { max-width:1180px; padding:1.4rem 1.75rem 4rem; }
#MainMenu, footer, [data-testid="stDecoration"] { display:none; }
.topbar { min-height:58px; display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid #dfe4df; margin-bottom:44px; }
.brand { display:flex; gap:11px; align-items:center; font-weight:800; letter-spacing:-.6px; }
.mark { width:31px; height:31px; border-radius:9px; background:var(--teal); color:white; display:grid; place-items:center; font-family:Georgia,serif; font-size:20px; }
.nav-right { display:flex; gap:18px; align-items:center; color:#526b72; font-size:13px; }
.live { display:flex; align-items:center; gap:7px; }
.dot { width:7px; height:7px; background:#61c5a7; border-radius:50%; box-shadow:0 0 0 4px #dcefe5; }
.eyebrow,.section-tag,.result-label,.step-num { font:500 11px 'DM Mono',monospace; letter-spacing:1.3px; text-transform:uppercase; }
.eyebrow { color:var(--teal); display:flex; align-items:center; gap:9px; }
.eyebrow:before { content:''; width:30px; height:1px; background:var(--teal); }
.hero-title { font:700 clamp(38px,6vw,68px)/1.03 'Playfair Display',serif; letter-spacing:-2.4px; margin:15px 0 16px; }
.hero-title em { color:var(--teal); font-weight:600; }
.intro { max-width:620px; color:#587078; font-size:16px; line-height:1.7; margin:0 0 34px; }
.section-tag { color:#5d767d; margin-bottom:13px; }
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--card); border:1px solid var(--line)!important; border-radius:18px; box-shadow:0 12px 35px rgba(23,50,51,.045); overflow:hidden; }
[data-testid="stVerticalBlockBorderWrapper"] > div { padding:0; }
[data-testid="stFileUploaderDropzone"] { min-height:270px; border:1.5px dashed #afc1bc; border-radius:13px; background:linear-gradient(145deg,#f8faf4,#f0f3eb); padding:35px 20px; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--teal); background:#eff8f3; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { font-size:16px; font-weight:700; color:var(--ink); }
[data-testid="stFileUploaderDropzoneInstructions"] > div > small { color:var(--muted); }
[data-testid="stFileUploaderDropzone"] button { background:var(--teal); color:white; border:0; border-radius:8px; font-size:12px; font-weight:700; }
.stButton > button { width:100%; border:0; border-radius:9px; background:var(--ink); color:white; font-weight:700; padding:.75rem 1rem; }
.stButton > button:hover { background:#005f59; color:white; border:0; }
[data-testid="stImage"] img { max-height:350px; object-fit:contain; border-radius:10px; }
.file-meta { color:#66808a; font-size:12px; margin:4px 0 8px; overflow-wrap:anywhere; }
.status-card { min-height:222px; padding:24px; border-radius:18px; background:#102128; color:white; position:relative; overflow:hidden; box-shadow:0 12px 35px rgba(23,50,51,.045); }
.status-card:after { content:''; width:180px; height:180px; background:#b8d56a20; border-radius:50%; position:absolute; right:-55px; top:-65px; }
.result-label { color:#abc6c1; }
.risk { display:flex; align-items:end; gap:12px; margin:16px 0 11px; }
.risk strong { font:700 54px/1 'Playfair Display',serif; }
.risk span { font-size:13px; color:#b7c7c7; padding-bottom:8px; }
.meter { height:7px; background:#35535a; border-radius:5px; overflow:hidden; }
.meter i { display:block; height:100%; border-radius:5px; background:var(--orange); }
.verdict { font-size:15px; line-height:1.5; margin:16px 0 0; color:#e1ecea; position:relative; z-index:1; }
.pending { color:#b7c7c7; }
.signal-card { padding:22px; }
.signal-card h2 { font:700 21px 'Playfair Display',serif; margin:5px 0 13px; }
.signal { display:grid; grid-template-columns:10px 1fr auto; gap:9px; align-items:center; padding:11px 0; border-top:1px solid #edf0ed; font-size:13px; }
.signal:first-of-type { border-top:0; }
.bar { width:8px; height:8px; border-radius:50%; background:var(--orange); }
.bar.ok { background:#6dbfa8; }
.score { font:500 11px 'DM Mono',monospace; color:#71858a; text-align:right; }
.explain { margin-top:20px; padding-top:26px; border-top:1px solid #dce2dc; }
.explain-header { display:flex; align-items:end; justify-content:space-between; margin-bottom:18px; gap:25px; }
.explain h2 { font:700 30px 'Playfair Display',serif; margin:8px 0 0; }
.explain-header p { max-width:420px; color:#66808a; font-size:13px; line-height:1.6; margin:0; }
.pipeline { display:grid; grid-template-columns:repeat(4,1fr); gap:11px; }
.step { padding:17px; border-radius:12px; background:#fffdf8; border:1px solid var(--line); min-height:157px; }
.step-num { color:var(--teal); font-size:10px; }
.chip { margin:16px 0 12px; width:34px; height:34px; border-radius:9px; background:#e5f0e7; color:var(--teal); display:grid; place-items:center; font-weight:800; }
.step h3 { font-size:14px; margin:0 0 7px; }
.step p { font-size:12px; line-height:1.5; margin:0; color:#6e858b; }
.bottom { display:flex; justify-content:space-between; align-items:center; margin-top:27px; padding-top:15px; border-top:1px solid #dce2dc; font-size:12px; color:#66808a; gap:12px; }
.local-pill { font:500 10px 'DM Mono',monospace; border:1px solid #cddbd5; padding:6px 9px; border-radius:20px; color:#487068; background:#f5faf5; white-space:nowrap; }
@media(max-width:780px) { [data-testid="stMainBlockContainer"] { padding-inline:1rem; } .topbar { margin-bottom:30px; } .nav-copy { display:none; } .pipeline { grid-template-columns:1fr 1fr; } .explain-header { display:block; } .explain-header p { margin-top:10px; } }
@media(max-width:440px) { .pipeline { grid-template-columns:1fr; } .hero-title { letter-spacing:-1.5px; } }
</style>
""",
    unsafe_allow_html=True,
)


def render_html(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


def status_panel(result: dict | None) -> None:
    if result is None:
        risk_value, risk_text, meter = "—", "upload to estimate", 0
        verdict = "Upload a currency image to begin the authenticity screening process."
        pending = " pending"
    else:
        raw_risk = result.get("risk")
        risk_value = "—" if raw_risk is None else f"{round(float(raw_risk))}%"
        risk_text = "comparison inconclusive" if raw_risk is None else "reference mismatch indicator"
        meter = 0 if raw_risk is None else max(0, min(100, float(raw_risk)))
        verdict = f"{result.get('classification', 'RESULT')} — {result.get('verdict', '')}"
        pending = ""
    render_html(
        f"""<div class="status-card"><div class="result-label">Screening result</div>
        <div class="risk"><strong>{risk_value}</strong><span>{risk_text}</span></div>
        <div class="meter"><i style="width:{meter}%"></i></div>
        <p class="verdict{pending}">{html_lib.escape(verdict)}</p></div>"""
    )


def signal_panel(result: dict | None) -> None:
    if result is None:
        title = "What we examine"
        signals = [
            {"name": "Watermark / portrait alignment", "value": "—", "status": "PASS"},
            {"name": "Micro-text texture", "value": "—", "status": "PASS"},
            {"name": "Print edge & ink consistency", "value": "—", "status": "REVIEW"},
        ]
    else:
        title = "Inspection evidence"
        signals = list(result.get("display_signals") or result.get("signals", [])[:3])
        while len(signals) < 3:
            signals.append({"name": "Not available", "value": "—", "status": "REVIEW"})
    rows = "".join(
        f'<div class="signal"><i class="bar {"ok" if item.get("status") == "PASS" else ""}"></i>'
        f'<span>{html_lib.escape(str(item.get("name", "—")))}</span>'
        f'<b class="score">{html_lib.escape(str(item.get("value", "—")))}</b></div>'
        for item in signals[:3]
    )
    render_html(f'<div class="signal-card"><div class="section-tag">Explainability layer</div><h2>{title}</h2>{rows}</div>')


render_html(
    """<div class="topbar"><div class="brand"><div class="mark">₹</div>Rupee Vision Lab</div>
    <div class="nav-right"><span class="nav-copy">Local image-integrity screening</span><div class="live"><i class="dot"></i>Analyzer ready</div></div></div>
    <div class="eyebrow">Computer vision × parallel systems</div>
    <div class="hero-title">Look closer.<br><em>Trust smarter.</em></div>
    <p class="intro">Upload a currency image for measured capture-quality checks and genuine-reference comparison. Every result is calculated from your upload; unsupported comparisons are reported as inconclusive.</p>"""
)

left, right = st.columns([1.1, 0.9], gap="medium")
with left:
    with st.container(border=True):
        render_html('<div class="section-tag">01 / image input</div>')
        uploaded = st.file_uploader(
            "Drop a note image here",
            type=["jpg", "jpeg", "png", "webp"],
            help="JPG, PNG or WEBP · front side works best",
        )
        if uploaded is not None:
            st.image(uploaded, width="stretch")
            safe_name = html_lib.escape(uploaded.name)
            render_html(f'<div class="file-meta">IMG &nbsp; {safe_name} · {max(1, round(uploaded.size / 1024))} KB</div>')
        else:
            render_html('<div class="file-meta">IMG &nbsp; Awaiting image input</div>')
        run = st.button("Run authenticity screening →", disabled=uploaded is None, width="stretch")
        if run and uploaded is not None:
            try:
                with st.spinner("Analyzing image…"):
                    st.session_state["analysis_result"] = analyze(uploaded.getvalue())
                    st.session_state["analysis_file"] = uploaded.name
            except ValueError as error:
                st.session_state.pop("analysis_result", None)
                st.error(str(error))

current_result = st.session_state.get("analysis_result")
if uploaded is None or st.session_state.get("analysis_file") != getattr(uploaded, "name", None):
    current_result = None

with right:
    status_panel(current_result)
    with st.container(border=True):
        signal_panel(current_result)

render_html(
    """<section class="explain"><div class="explain-header"><div><div class="section-tag">Designed for parallelism</div><h2>One note. Four workers.</h2></div>
    <p>Use the UI as a visual companion to the implementation: each stage can run independently or as a batch pipeline.</p></div>
    <div class="pipeline">
      <div class="step"><div class="step-num">01 / CPU</div><div class="chip">≋</div><h3>OpenMP</h3><p>Parallel image normalization, contrast checks and feature maps.</p></div>
      <div class="step"><div class="step-num">02 / CLUSTER</div><div class="chip">↗</div><h3>MPI</h3><p>Split uploaded image batches between ranks for throughput.</p></div>
      <div class="step"><div class="step-num">03 / GPU</div><div class="chip">◆</div><h3>CUDA</h3><p>Run the CNN inference and saliency pass on GPU kernels.</p></div>
      <div class="step"><div class="step-num">04 / OUTPUT</div><div class="chip">✓</div><h3>Explain</h3><p>Combine model confidence with readable inspection cues.</p></div>
    </div><div class="bottom"><span>Educational prototype · not a replacement for bank authentication</span><span class="local-pill">LOCAL ANALYSIS</span></div></section>"""
)
