"""
Gait Pattern Analysis — course prototype interface (EXSU 500)

Run locally:   python3 -m streamlit run app.py

Three screens: Welcome -> Input -> Results.
The model plugs in through model_slot.py (see that file). Until a trained model
is saved at model/model.joblib, the app runs in DEMO MODE with placeholder results.
"""

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from features import FEATURE_INFO, GaitFileError, compute_features, load_ts
from model_slot import THRESHOLD, load_model, load_model_info, load_reference, predict

APP_DIR = Path(__file__).parent
EXAMPLES_DIR = APP_DIR / "examples"
TOP_N = 10   # features shown in the comparison and the ranking

st.set_page_config(page_title="Gait Pattern Analysis (course prototype)", page_icon="🦶",
                   layout="wide")

# ----------------------------------------------------------------- styling --
# Palette: page #E9EDF1, sheet #FFFFFF, ink #18212B, secondary #56616E,
#          rule #CDD4DC, instrument blue #23508C, healthy band #C9DAEE, flag #A8322D
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
html, body, .stApp :is(p, h1, h2, h3, li, td, th, b, label, button, input, div, span):not([data-testid="stIconMaterial"]):not(.material-icons) {
  font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important; }
.stApp { background: #E9EDF1; color: #18212B; }
.block-container { max-width: 1040px; padding-top: 4rem; }
h1 { font-size: 2.1rem !important; font-weight: 700 !important; line-height: 1.15 !important; color: #18212B; }
h2 { font-size: 1.35rem !important; font-weight: 700 !important; color: #18212B; margin: 0 0 4px !important; padding: 0 0 4px !important; }
h3 { font-size: 1.05rem !important; font-weight: 700 !important; color: #18212B; }
p, li { line-height: 1.55; }
.notice { background: #FFF1B8; color: #3D3300; border: 1px solid #E3CF6E; border-radius: 4px;
  padding: 10px 16px; font-size: 14px; }
.topbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
  gap: 8px 24px; padding: 18px 0 22px; border-bottom: 2px solid #18212B; margin-bottom: 28px; }
.brand { font-weight: 700; font-size: 19px; }
.step { font-size: 15px; color: #56616E; }
.step b { color: #18212B; }
.sheet { background: #FFFFFF; border: 1px solid #CDD4DC; border-radius: 4px; padding: 26px 28px; margin-bottom: 20px; }
.sub { color: #56616E; font-size: 15px; }
.small { color: #56616E; font-size: 13.5px; }
.stApp .lead { font-size: 18px !important; max-width: 62ch; }
.demo { background: #FFF1B8; border: 1px solid #E3CF6E; border-radius: 4px; padding: 10px 16px;
  font-size: 14px; margin-bottom: 18px; color: #3D3300; }
.howto { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 28px; margin-top: 6px; }
.howto div b { display: block; font-size: 16px; margin-bottom: 4px; }
.howto div span { color: #56616E; font-size: 15px; line-height: 1.5; }
@media (max-width: 760px) { .howto { grid-template-columns: 1fr; } }
.stApp .verdict { font-size: 23px !important; line-height: 1.3; margin: 2px 0 18px; max-width: 34ch; }
.prob-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; }
.prob-head .num { font-size: 30px; font-weight: 700; }
.prob-track { position: relative; height: 26px; margin: 8px 0 4px; }
.prob-track .line { position: absolute; left: 0; right: 0; top: 11px; height: 4px; background: #CDD4DC; }
.prob-track .range { position: absolute; top: 7px; height: 12px; background: #9DB8DA; }
.prob-track .thr { position: absolute; left: 50%; top: 0; width: 2px; height: 26px; background: #18212B; }
.prob-track .dot { position: absolute; top: 5px; width: 16px; height: 16px; margin-left: -8px;
  border-radius: 50%; background: #18212B; border: 2px solid #fff; box-sizing: border-box; }
.scale { display: flex; justify-content: space-between; font-size: 13px; color: #56616E; }
.stats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 20px; margin: 12px 0; }
.stats div span { display: block; font-size: 13.5px; color: #56616E; }
.stats div b { font-size: 22px; }
.context { border-top: 1px solid #CDD4DC; margin-top: 14px; padding-top: 12px; font-size: 14px; color: #56616E; }
.context b { color: #18212B; }
.stApp table.cmp { width: 100%; border-collapse: collapse; table-layout: fixed; border: none !important; margin: 0; }
.stApp table.cmp th, .stApp table.cmp td { border: none !important; border-bottom: 1px solid #E1E6EB !important; background: transparent !important; }
.stApp table.cmp thead th { border-bottom: 1px solid #18212B !important; }
.cmp th { text-align: left; font-size: 13.5px; font-weight: 700; color: #56616E; padding: 0 8px 8px 0;
  border-bottom: 1px solid #18212B; }
.cmp td { padding: 10px 8px 10px 0; border-bottom: 1px solid #E1E6EB; vertical-align: middle; }
.cmp td.rank, .cmp th.rank { width: 30px; font-weight: 700; color: #56616E; }
.cmp td.name b { display: block; font-size: 15px; }
.cmp td.name span { font-size: 13px; color: #56616E; }
.cmp td.val { text-align: right; white-space: nowrap; font-size: 15px; }
.cmp td.val span { display: block; font-size: 12.5px; color: #56616E; }
.cmp td.dir { white-space: nowrap; font-size: 13.5px; }
.flag { color: #A8322D; font-weight: 700; }
.track { position: relative; height: 22px; min-width: 150px; }
.track .line { position: absolute; left: 0; right: 0; top: 10px; height: 2px; background: #CDD4DC; }
.track .band { position: absolute; top: 4px; height: 14px; background: #C9DAEE; }
.track .dot { position: absolute; top: 4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%;
  border: 2px solid #fff; box-sizing: border-box; }
.key { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13.5px; color: #56616E; margin: 6px 0 14px; }
.key i { display: inline-block; vertical-align: -2px; margin-right: 6px; }
.stButton button { border-radius: 4px; font-weight: 700; }
.stButton button[kind="primary"] { background: #23508C; border-color: #23508C; color: #fff; }
.stButton button[kind="primary"]:hover { background: #1B3F70; border-color: #1B3F70; color: #fff; }
.stButton button:focus-visible { outline: 3px solid #F2B705; outline-offset: 2px; }
</style>
""", unsafe_allow_html=True)

PAGES = ["welcome", "input", "results"]
STEP_TEXT = {"welcome": "Introduction", "input": "Provide a recording", "results": "Results"}
st.session_state.setdefault("page", "welcome")


def go(page):
    st.session_state.page = page


def chrome():
    """Prototype notice (required on every screen) and header."""
    st.markdown('<div class="notice" role="note"><b>Course prototype for research and education only.</b> '
                'Not a medical device. Not for clinical use or diagnosis.</div>', unsafe_allow_html=True)
    i = PAGES.index(st.session_state.page)
    st.markdown(f'<div class="topbar"><span class="brand">Gait Pattern Analysis</span>'
                f'<span class="step">Step {i + 1} of 3: <b>{STEP_TEXT[st.session_state.page]}</b></span></div>',
                unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


# ================================================================ WELCOME ==
def page_welcome():
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown("# Can the way someone walks reveal neurodegenerative disease?")
        st.markdown('<p class="lead">Upload a walking recording from force-sensing insoles. The app compares its '
                    'step timing with healthy adults and with people who have Parkinson’s disease, '
                    'Huntington’s disease or ALS, and shows which measurements drove the result.</p>',
                    unsafe_allow_html=True)
        st.button("Start analysis", type="primary", on_click=go, args=("input",))
    with right:
        svg = (APP_DIR / "assets" / "stride_traces.svg").read_text()
        st.markdown(f'<div class="sheet">{svg}<p class="small" style="margin:12px 0 0">Both people take '
                    'strides of about one second on average. What differs is how much each stride varies '
                    'from the last.</p></div>', unsafe_allow_html=True)

    st.markdown("## How it works")
    st.markdown("""<div class="howto">
<div><b>1. Provide a recording</b><span>Upload a stride time-series file (.ts) from force-sensing insoles,
or pick an example recording.</span></div>
<div><b>2. The walk is summarised</b><span>Hundreds of strides become 28 measurements: the typical duration and
variability of stride, swing, stance and double-support times.</span></div>
<div><b>3. Read the result</b><span>A probability with its uncertainty range, how reliable the model is,
and the measurements that mattered most.</span></div></div>""", unsafe_allow_html=True)
    st.markdown('<p class="small" style="margin-top:28px">Built on the PhysioNet Gait in Neurodegenerative '
                'Disease Database (64 participants). Uploaded files are processed in memory and never '
                'stored.</p>', unsafe_allow_html=True)


# ================================================================== INPUT ==
def analyse(raw_bytes, name):
    """Validate, compute features and store everything the results page needs."""
    try:
        df, warnings = load_ts(raw_bytes)
    except GaitFileError as e:
        st.session_state.error = str(e)
        return
    feats = compute_features(df)
    reference = load_reference()
    result = predict(get_model(), df, feats, reference)
    st.session_state.update(error=None, df=df, features=feats, warnings=warnings,
                            filename=name, result=result, page="results")


def page_input():
    st.markdown("# Provide a walking recording")
    st.markdown('<p class="sub">Upload one participant’s stride time-series, or try an example recording.</p>',
                unsafe_allow_html=True)

    col_a, col_b = st.columns([1.6, 1], gap="large")
    with col_a:
        st.markdown("### Upload a file")
        upload = st.file_uploader("Gait recording (.ts)", type=["ts", "txt"],
                                  help="Plain-text PhysioNet gait file: 13 columns, one row per stride.")
        st.markdown("""<div class="small"><b style="color:#18212B">The file needs</b><ul>
<li>13 columns per row, separated by spaces or tabs (PhysioNet gait .ts format)</li>
<li>One row per stride, and at least 50 strides</li>
<li>Times in seconds, numbers only</li>
<li>Both foot sensors working; a failed sensor is detected and reported</li></ul></div>""",
                    unsafe_allow_html=True)
    with col_b:
        st.markdown("### Or use an example")
        examples = sorted(EXAMPLES_DIR.glob("*.ts")) if EXAMPLES_DIR.exists() else []
        if examples:
            choice = st.selectbox("Example recording", ["Choose a recording"] + [p.name for p in examples])
        else:
            choice = None
            st.markdown('<p class="small">No example recordings are installed. Add held-out .ts files to the '
                        '<code>examples/</code> folder to enable this option.</p>', unsafe_allow_html=True)

    if st.session_state.get("error"):
        st.error(st.session_state.error)

    st.markdown('<p class="small">Files are processed in memory and deleted after the analysis.</p>',
                unsafe_allow_html=True)
    back, _, run = st.columns([1, 3, 1.3])
    back.button("Back", on_click=go, args=("welcome",), use_container_width=True)
    if run.button("Analyse recording", type="primary", use_container_width=True):
        with st.spinner("Analysing recording"):
            if upload is not None:
                analyse(upload.getvalue(), upload.name)
            elif choice and choice != "Choose a recording":
                analyse((EXAMPLES_DIR / choice).read_bytes(), choice)
            else:
                st.session_state.error = "Upload a file or choose an example recording first."
        st.rerun()


# ================================================================ RESULTS ==
def pct(v, lo, hi):
    return max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))


def page_results():
    if "result" not in st.session_state:
        go("input")
        st.rerun()
    res, feats = st.session_state.result, st.session_state.features
    ref = load_reference()
    info = load_model_info()

    if res["demo"]:
        st.markdown('<div class="demo" role="status"><b>Demo mode:</b> no trained model is connected, so the '
                    'probability, its range and the ranking are placeholders. The measurements are real, '
                    'computed from your file.</div>', unsafe_allow_html=True)
    for w in st.session_state.warnings:
        st.info(w)

    st.markdown(f'<p class="sub" style="margin:0">{html.escape(st.session_state.filename)}, '
                f'{len(st.session_state.df)} strides analysed</p>', unsafe_allow_html=True)
    st.markdown("# Results")

    # --- prediction + reliability -------------------------------------------
    p, lo, hi = res["prob"], res["prob_low"], res["prob_high"]
    disease = p >= THRESHOLD
    group = "the neurodegenerative disease group" if disease else "the healthy control group"
    uncertain = lo < THRESHOLD < hi
    c1, c2 = st.columns([1.55, 1], gap="medium")
    with c1:
        st.markdown(f"""<div class="sheet"><h2>Prediction</h2>
<p class="verdict">This walking pattern more closely resembles {group} in our training data.</p>
<div class="prob-head"><span>Probability of a disease-group pattern</span>
<span><span class="num">{p:.2f}</span> <span class="sub">(range {lo:.2f} to {hi:.2f})</span></span></div>
<div class="prob-track" role="img" aria-label="Probability {p:.2f}, range {lo:.2f} to {hi:.2f}, threshold {THRESHOLD:.2f}">
<div class="line"></div><div class="range" style="left:{lo*100}%;width:{max((hi-lo)*100, 0.5)}%"></div>
<div class="thr"></div><div class="dot" style="left:{p*100}%"></div></div>
<div class="scale"><span>0, healthy-like</span><span>threshold {THRESHOLD:.2f}</span><span>1, disease-like</span></div>
<p class="small" style="margin:14px 0 0">The range comes from re-analysing this recording many times, each time
resampling its strides; 95% of those estimates fell inside it.
{"<b class='flag'>The range crosses the threshold, so this result is uncertain.</b>" if uncertain else ""}</p>
</div>""", unsafe_allow_html=True)
    with c2:
        m = info or {}

        def val(k, fmt="{}"):
            return fmt.format(m[k]) if k in m and m[k] is not None else "pending"
        context = (f'<div class="context"><b>For context (AUROC)</b><br>Cross-validation on the {m["n_train"]} '
                   f'training participants: <b>{m["cv_auroc"]:.2f}</b><br>Average over '
                   f'{len(m["repeated_split_seeds"])} different test splits: '
                   f'<b>{m["repeated_split_auroc_mean"]:.2f} ± {m["repeated_split_auroc_sd"]:.2f}</b></div>'
                   if "cv_auroc" in m else "")
        st.markdown(f"""<div class="sheet"><h2>How reliable is the model?</h2>
<p class="small" style="margin:0">Tested once on participants it never saw during training.</p>
<div class="stats">
<div><span>Patients detected</span><b>{val("sensitivity_pct", "{}%")}</b></div>
<div><span>Controls correctly cleared</span><b>{val("specificity_pct", "{}%")}</b></div>
<div><span>AUROC (95% CI)</span><b style="font-size:17px">{val("auroc", "{:.2f}")} {val("auroc_ci", "({})") if info else ""}</b></div>
<div><span>Model</span><b style="font-size:15px">{html.escape(val("model_name"))}</b></div></div>
{f'<p class="small" style="margin:0">The test set has {m["n_test"]} participants ({m["n_test_controls"]} controls), so these estimates are imprecise.</p>' if "n_test" in m else ""}
{context}</div>""", unsafe_allow_html=True)

    # --- top features: comparison + ranking ----------------------------------
    drivers = res["drivers"][:TOP_N]
    top = max((abs(c) for _, c in drivers), default=1) or 1
    c3, c4 = st.columns([1.55, 1], gap="medium")
    with c3:
        rows = []
        for i, (k, _) in enumerate(drivers, 1):
            name, desc, unit, d = FEATURE_INFO[k]
            r, v = ref[k], feats[k]
            band_l, band_r = pct(r["q25"], r["axis_min"], r["axis_max"]), pct(r["q75"], r["axis_min"], r["axis_max"])
            if pd.isna(v):
                dot, val_html = "", '<span>unavailable</span>'
            else:
                outside = v < r["q25"] or v > r["q75"]
                dc = "#A8322D" if outside else "#18212B"
                dot = f'<div class="dot" style="left:{pct(v, r["axis_min"], r["axis_max"])}%;background:{dc}"></div>'
                val_html = (f'<b class="{"flag" if outside else ""}">{v:.{d}f}{unit}{", outside" if outside else ""}</b>'
                            f'<span>healthy {r["q25"]:.{d}f}–{r["q75"]:.{d}f}</span>')
            rows.append(f'<tr><td class="rank">{i}</td><td class="name" title="{desc}"><b>{name}</b></td>'
                        f'<td><div class="track" aria-hidden="true"><div class="line"></div>'
                        f'<div class="band" style="left:{band_l}%;width:{max(band_r - band_l, 1)}%"></div>{dot}</div></td>'
                        f'<td class="val">{val_html}</td></tr>')
        st.markdown(f"""<div class="sheet"><h2>How this walk compares with healthy adults</h2>
<p class="small" style="margin:0">The {len(drivers)} measurements (of {len(FEATURE_INFO)}) that influenced this prediction most, in order.</p>
<div class="key"><span><i style="width:22px;height:12px;background:#C9DAEE"></i>Middle 50% of healthy controls</span>
<span><i style="width:12px;height:12px;border-radius:50%;background:#18212B"></i>This recording, within range</span>
<span><i style="width:12px;height:12px;border-radius:50%;background:#A8322D"></i>This recording, outside range</span></div>
<table class="cmp"><colgroup><col style="width:30px"><col style="width:36%"><col><col style="width:160px"></colgroup>
<thead><tr><th class="rank"></th><th>Measurement</th><th>Healthy range</th><th style="text-align:right">Value</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>""", unsafe_allow_html=True)
    with c4:
        items = []
        for i, (k, c) in enumerate(drivers, 1):
            w = abs(c) / top * 100
            items.append(f'<tr><td class="rank">{i}</td><td class="name"><b style="font-size:14px">{FEATURE_INFO[k][0]}</b>'
                         f'<div style="height:6px;background:#E1E6EB;margin-top:6px"><div style="height:6px;width:{w}%;'
                         f'background:#23508C"></div></div></td>'
                         f'<td class="dir">{"toward disease" if c > 0 else "toward healthy"}</td></tr>')
        st.markdown(f"""<div class="sheet"><h2>What drove this result</h2>
<p class="small" style="margin:0 0 10px">Bar length: how much the prediction changed when the measurement
was set to the healthy median.</p>
<table class="cmp"><colgroup><col style="width:30px"><col><col style="width:110px"></colgroup>
<tbody>{"".join(items)}</tbody></table></div>""", unsafe_allow_html=True)

    _, b = st.columns([3, 1.3])
    b.button("Analyse another recording", on_click=go, args=("input",), use_container_width=True)


# ================================================================== ROUTER ==
chrome()
{"welcome": page_welcome, "input": page_input, "results": page_results}[st.session_state.page]()
