import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
from utils import preprocess_text, detect_spam
import io

# ─────────────────────────────────────────────
# Load model & vectorizer
# ─────────────────────────────────────────────
model      = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Legal Document Classifier",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Session state – dark mode + history
# ─────────────────────────────────────────────
if "history"   not in st.session_state: st.session_state.history   = []
if "dark_mode" not in st.session_state: st.session_state.dark_mode = False

DK = st.session_state.dark_mode   # shorthand bool

# ── colour tokens (light / dark) ──────────────
BG_APP    = "#0f1117"  if DK else "#eef1f8"
BG_CARD   = "#1a1d27"  if DK else "#ffffff"
BG_SIDE   = "#13151f"  if DK else "#ffffff"
BORDER    = "#3a3f5c"  if DK else "#d0d7e8"
TXT_MAIN  = "#f0f2ff"  if DK else "#0d1333"
TXT_SUB   = "#a0aec0"  if DK else "#4a5578"
BG_INPUT  = "#22263a"  if DK else "#f4f6fc"
INPUT_BDR = "#4a4f6e"  if DK else "#c5cde8"
BG_TAB_BD = "#2a2d3e"  if DK else "#dde2f0"
BG_ABOUT  = "#1e2133"  if DK else "#e8eeff"
BG_HOW_BL = "#1e2a4a"  if DK else "#dce8ff"
BG_HOW_GR = "#163328"  if DK else "#d4f5e5"
BG_HOW_OR = "#2e1f0a"  if DK else "#ffecd4"
BG_HOW_PU = "#221535"  if DK else "#ede6ff"
SHADOW    = "0 4px 20px rgba(0,0,0,0.5)" if DK else "0 4px 16px rgba(80,100,180,0.13)"

# badge backgrounds (dark-friendly)
BD_CONTRACT  = ("#1e2a4a","#90b4ff") if DK else ("#dce8ff","#2545c4")
BD_AGREEMENT = ("#163328","#5de8a8") if DK else ("#d4f5e5","#0d8a52")
BD_NOTICE    = ("#2e1f0a","#ffcc6b") if DK else ("#ffecd4","#b86a00")
BD_CASELAW   = ("#221535","#d090ff") if DK else ("#ede6ff","#6020c0")
BD_OTHER     = ("#22263a","#b0bac8") if DK else ("#e8ecf4","#445580")
BD_SPAM      = ("#2d1515","#ff8f8f") if DK else ("#ffe8e8","#c0201a")
BD_NOTSPAM   = ("#163328","#5de8a8") if DK else ("#d4f5e5","#0d8a52")
BD_CONF      = ("#1e2a4a","#90b4ff") if DK else ("#dce8ff","#2545c4")

# chart colors
CHART_COLORS = ["#5b7fe8","#34c77b","#a370f7","#f7a234","#94a3b8",
                "#f47575","#38bdf8","#a3e635"]

# ─────────────────────────────────────────────
# Inject CSS
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {{
    background-color: {BG_APP} !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 18px !important;
}}
[data-testid="stHeader"] {{ display: none; }}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {BG_SIDE} !important;
    border-right: 2px solid {BORDER};
    padding-top: 0 !important;
    min-width: 230px !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding-top: 0; }}

.sidebar-brand {{
    display:flex; align-items:center; gap:12px;
    padding:24px 22px 20px 22px;
    border-bottom:2px solid {BORDER}; margin-bottom:14px;
    background: {"#1a1d27" if DK else "#f0f3ff"};
}}
.sidebar-brand-icon {{
    width:44px; height:44px; background:linear-gradient(135deg,#3b5bdb,#7c3aed);
    border-radius:12px; display:flex; align-items:center;
    justify-content:center; font-size:22px;
    box-shadow: 0 4px 12px rgba(91,127,232,0.4);
}}
.sidebar-brand-text {{
    font-size:19px; font-weight:900; color:{TXT_MAIN}; line-height:1.25;
    letter-spacing:-0.2px;
}}
.sidebar-nav-label {{
    font-size:13px; font-weight:800; color:{TXT_SUB};
    padding:0 22px; text-transform:uppercase; letter-spacing:.12em;
    margin-bottom:6px;
}}
[data-testid="stSidebar"] .stRadio label {{
    display:flex; align-items:center; gap:10px;
    padding:13px 18px; border-radius:10px; font-size:17px;
    font-weight:700; color:{TXT_MAIN}; cursor:pointer; transition:all 0.18s;
    border: 1.5px solid transparent;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    background:{"#22305a" if DK else "#dce8ff"}; color:#5b7fe8;
    border-color: {"#3b5bdb" if DK else "#a0b8f0"};
}}
[data-testid="stSidebar"] .stRadio > div {{ gap:4px; }}
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] > div:first-child {{ display:none; }}
[data-testid="stSidebar"] .stRadio {{ margin-top:4px; }}

.sidebar-about {{
    margin:22px 16px 16px 16px; background:{BG_ABOUT};
    border-radius:12px; padding:16px; font-size:15px;
    color:{TXT_MAIN}; line-height:1.7; font-weight:500;
    border: 1.5px solid {"#3b4a7a" if DK else "#c0ccf0"};
}}
.sidebar-about strong {{ color:#5b7fe8; font-size:15px; font-weight:800; }}

/* ── Main area ── */
[data-testid="stMain"] {{ background:{BG_APP} !important; }}

/* ── App title banner ── */
.app-title-banner {{
    background: linear-gradient(135deg, #2d4ac8 0%, #6d28d9 60%, #8b1fc8 100%);
    border-radius:18px; padding:26px 36px; margin-bottom:22px;
    display:flex; align-items:center; justify-content:space-between;
    box-shadow: 0 8px 32px rgba(60,80,200,0.35);
}}
.app-title-text {{
    font-size:36px; font-weight:900; color:#ffffff; letter-spacing:-.4px;
    text-shadow: 0 2px 8px rgba(0,0,0,0.2);
}}
.app-title-sub {{
    font-size:17px; color:rgba(255,255,255,0.85); margin-top:5px; font-weight:600;
}}
.dark-toggle-btn {{
    background:rgba(255,255,255,0.18); border:2px solid rgba(255,255,255,0.4);
    border-radius:30px; padding:9px 22px; color:#fff;
    font-size:14px; font-weight:800; cursor:pointer;
    transition:all 0.2s; white-space:nowrap;
    box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}}
.dark-toggle-btn:hover {{ background:rgba(255,255,255,0.3); }}

/* ── Top bar ── */
.topbar {{
    display:flex; align-items:center; justify-content:space-between;
    padding:6px 0 16px 0;
}}
.topbar-title {{
    font-size:32px; font-weight:900; color:{TXT_MAIN}; letter-spacing:-.3px;
}}
.topbar-date {{ font-size:16px; color:{TXT_SUB}; font-weight:600; }}

/* ── Stat cards ── */
.stat-row {{ display:flex; gap:20px; margin-bottom:24px; }}
.stat-card {{
    flex:1; background:{BG_CARD}; border-radius:18px;
    padding:22px 24px; box-shadow:{SHADOW};
    display:flex; align-items:center; gap:18px;
    border: 2px solid {BORDER};
    transition: transform 0.15s, box-shadow 0.15s;
}}
.stat-card:hover {{
    transform: translateY(-2px);
    box-shadow: {"0 8px 32px rgba(0,0,0,0.5)" if DK else "0 8px 28px rgba(80,100,180,0.18)"};
}}
.stat-icon {{
    width:60px; height:60px; border-radius:16px;
    display:flex; align-items:center; justify-content:center;
    font-size:28px; flex-shrink:0;
}}
.stat-icon.blue   {{ background:{BG_HOW_BL}; border:2px solid {"#3b5bdb55" if DK else "#90b4ff"}; }}
.stat-icon.green  {{ background:{BG_HOW_GR}; border:2px solid {"#34c77b55" if DK else "#5de8a8"}; }}
.stat-icon.orange {{ background:{BG_HOW_OR}; border:2px solid {"#f7a23455" if DK else "#ffcc6b"}; }}
.stat-icon.purple {{ background:{BG_HOW_PU}; border:2px solid {"#a370f755" if DK else "#d090ff"}; }}
.stat-label {{ font-size:15px; color:{TXT_SUB}; margin-bottom:5px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; }}
.stat-value {{ font-size:42px; font-weight:900; color:{TXT_MAIN}; line-height:1; }}
.stat-sub   {{ font-size:15px; margin-top:6px; font-weight:700; }}
.stat-sub.green  {{ color:#34c77b; }}
.stat-sub.orange {{ color:#f79009; }}
.stat-sub.gray   {{ color:{TXT_SUB}; }}

/* ── Section cards ── */
.section-card {{
    background:{BG_CARD}; border-radius:18px;
    padding:24px 26px; box-shadow:{SHADOW};
    border: 2px solid {BORDER}; height:100%;
}}
.section-title {{
    font-size:23px; font-weight:900; color:{TXT_MAIN}; margin-bottom:20px;
    letter-spacing:-.2px;
    padding-bottom: 12px;
    border-bottom: 2px solid {BORDER};
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    gap:0; border-bottom:2.5px solid {BG_TAB_BD}; background:transparent;
}}
.stTabs [data-baseweb="tab"] {{
    padding:11px 22px; font-size:17px; font-weight:800;
    color:{TXT_SUB}; border-bottom:2.5px solid transparent;
    margin-bottom:-2.5px; background:transparent; letter-spacing:-.1px;
}}
.stTabs [aria-selected="true"] {{
    color:#5b7fe8 !important;
    border-bottom:2.5px solid #5b7fe8 !important;
    background: {"#1e2440" if DK else "#f0f4ff"} !important;
    border-radius: 8px 8px 0 0;
}}
.stTabs [data-baseweb="tab-panel"] {{ padding:22px 0 0 0; }}

/* ── Buttons ── */
.stButton > button {{
    background:linear-gradient(135deg,#2d4ac8,#5b7fe8) !important;
    color:#ffffff !important; border:none !important;
    border-radius:10px !important; padding:13px 32px !important;
    font-size:18px !important; font-weight:800 !important;
    cursor:pointer; transition:all 0.2s; letter-spacing:.03em;
    box-shadow: 0 4px 14px rgba(60,90,220,0.35) !important;
}}
.stButton > button:hover {{
    opacity:0.88 !important;
    box-shadow: 0 6px 20px rgba(60,90,220,0.5) !important;
    transform: translateY(-1px);
}}

/* ── How it works ── */
.how-step {{ display:flex; align-items:flex-start; gap:14px; margin-bottom:20px; }}
.how-icon {{
    width:40px; height:40px; border-radius:11px;
    display:flex; align-items:center; justify-content:center;
    font-size:20px; flex-shrink:0;
}}
.how-icon.blue   {{ background:{BG_HOW_BL}; border:2px solid {"#3b5bdb55" if DK else "#90b4ff"}; }}
.how-icon.green  {{ background:{BG_HOW_GR}; border:2px solid {"#34c77b55" if DK else "#5de8a8"}; }}
.how-icon.orange {{ background:{BG_HOW_OR}; border:2px solid {"#f7a23455" if DK else "#ffcc6b"}; }}
.how-icon.purple {{ background:{BG_HOW_PU}; border:2px solid {"#a370f755" if DK else "#d090ff"}; }}
.how-text {{ font-size:17px; color:{TXT_MAIN}; font-weight:700; padding-top:9px; }}

/* ── Result banner ── */
.result-banner {{
    border-radius:14px; padding:20px 26px; margin-top:20px;
    display:flex; align-items:center; gap:16px;
    border:2px solid transparent;
}}
.result-banner.legal  {{
    background:{BG_HOW_GR};
    border-left:5px solid #34c77b;
    border-color:#34c77b;
    box-shadow: 0 4px 16px rgba(52,199,123,0.2);
}}
.result-banner.spam   {{
    background:{BG_HOW_OR};
    border-left:5px solid #f79009;
    border-color:#f79009;
    box-shadow: 0 4px 16px rgba(247,144,9,0.2);
}}
.result-label {{ font-size:23px; font-weight:900; }}
.result-label.legal  {{ color:#1a9e5c; }}
.result-label.spam   {{ color:#c96a00; }}
.result-desc {{ font-size:16px; color:{TXT_MAIN}; margin-top:4px; font-weight:600; opacity:0.85; }}

/* ── Prediction table ── */
.pred-table {{ width:100%; border-collapse:collapse; font-size:16px; }}
.pred-table th {{
    text-align:left; padding:12px 14px; color:{TXT_MAIN};
    font-weight:800; border-bottom:2px solid {BORDER}; font-size:14px;
    text-transform: uppercase; letter-spacing:.06em; background:{"#1e2133" if DK else "#f0f3ff"};
}}
.pred-table td {{
    padding:14px 14px; border-bottom:1.5px solid {BORDER};
    color:{TXT_MAIN}; font-weight:600; font-size:16px;
}}
.pred-table tr:last-child td {{ border-bottom:none; }}
.pred-table tr:hover td {{ background:{"#1e2440" if DK else "#f5f8ff"}; }}

/* ── Badges ── */
.badge {{
    display:inline-block; padding:5px 14px; border-radius:20px;
    font-size:14px; font-weight:800; letter-spacing:.02em;
}}
.badge-contract  {{ background:{BD_CONTRACT[0]};  color:{BD_CONTRACT[1]};  border:1.5px solid {BD_CONTRACT[1]}44; }}
.badge-agreement {{ background:{BD_AGREEMENT[0]}; color:{BD_AGREEMENT[1]}; border:1.5px solid {BD_AGREEMENT[1]}44; }}
.badge-notice    {{ background:{BD_NOTICE[0]};    color:{BD_NOTICE[1]};    border:1.5px solid {BD_NOTICE[1]}44; }}
.badge-caselaw   {{ background:{BD_CASELAW[0]};   color:{BD_CASELAW[1]};   border:1.5px solid {BD_CASELAW[1]}44; }}
.badge-other     {{ background:{BD_OTHER[0]};     color:{BD_OTHER[1]};     border:1.5px solid {BD_OTHER[1]}44; }}
.badge-spam      {{ background:{BD_SPAM[0]};      color:{BD_SPAM[1]};      border:1.5px solid {BD_SPAM[1]}44; }}
.badge-notspam   {{ background:{BD_NOTSPAM[0]};   color:{BD_NOTSPAM[1]};   border:1.5px solid {BD_NOTSPAM[1]}44; }}
.conf-badge      {{
    background:{BD_CONF[0]}; color:{BD_CONF[1]};
    border:1.5px solid {BD_CONF[1]}44;
    padding:5px 14px; border-radius:20px; font-size:14px; font-weight:800;
}}

/* ── Analytics stat boxes ── */
.analytics-stat {{
    background:{BG_CARD}; border-radius:16px; padding:24px 22px;
    box-shadow:{SHADOW}; text-align:center; border:2px solid {BORDER};
}}
.analytics-stat .val {{ font-size:42px; font-weight:900; color:{TXT_MAIN}; }}
.analytics-stat .lbl {{ font-size:16px; color:{TXT_MAIN}; margin-top:7px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; }}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
    border:2.5px dashed {BORDER}; border-radius:14px;
    background:{BG_INPUT}; padding:14px;
}}

/* ── Text area ── */
.stTextArea textarea {{
    border-radius:12px !important; border:2px solid {INPUT_BDR} !important;
    font-size:17px !important; background:{BG_INPUT} !important;
    color:{TXT_MAIN} !important; font-weight:500 !important;
    line-height:1.6 !important;
}}
.stTextArea textarea:focus {{
    border-color:#5b7fe8 !important;
    box-shadow:0 0 0 4px rgba(91,127,232,0.18) !important;
}}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; border:2px solid {BORDER}; }}
[data-testid="stDataFrame"] * {{
    background-color:{BG_CARD} !important;
    color:{TXT_MAIN} !important;
    font-weight:600 !important;
    font-size:16px !important;
}}

/* ── Info / warning / error boxes ── */
[data-testid="stAlert"] {{
    border-radius:12px !important;
    font-size:16px !important;
    font-weight:600 !important;
    border-width:2px !important;
}}

/* ── General text visibility ── */
p, span, div, label {{
    color: {TXT_MAIN};
}}
h1, h2, h3 {{
    color: {TXT_MAIN} !important;
    font-weight: 900 !important;
}}
code {{
    background: {BG_HOW_BL} !important;
    color: #90b4ff !important;
    padding: 2px 8px !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
CONTRACT_TYPES  = {"contract","license grant","change of control","exclusivity",
                   "cap on liability","insurance","revenue-profit sharing"}
AGREEMENT_TYPES = {"agreement date","anti-assignment","renewal term",
                   "termination for convenience","post-termination services",
                   "audit rights","governing law"}
NOTICE_TYPES    = {"effective date","expiration date","document name"}
CASELAW_TYPES   = {"parties","parties-answer"}

def label_to_badge(label):
    lo = label.lower()
    if lo in CONTRACT_TYPES:  return "contract"
    if lo in AGREEMENT_TYPES: return "agreement"
    if lo in NOTICE_TYPES:    return "notice"
    if lo in CASELAW_TYPES:   return "caselaw"
    return "other"

def label_display(label):
    mapping = {
        "document name":"Document Name","parties":"Parties","parties-answer":"Parties",
        "agreement date":"Agreement","agreement date-answer":"Agreement",
        "governing law":"Case Law","expiration date":"Notice","effective date":"Notice",
        "effective date-answer":"Notice","expiration date-answer":"Notice",
        "anti-assignment":"Agreement","cap on liability":"Contract",
        "license grant":"Contract","audit rights":"Agreement",
        "termination for convenience":"Agreement","post-termination services":"Agreement",
        "exclusivity":"Contract","renewal term":"Agreement","insurance":"Contract",
        "revenue-profit sharing":"Contract","change of control":"Contract",
    }
    return mapping.get(label.lower(), label.title())

def badge_html(label):
    cat  = label_to_badge(label)
    text = label_display(label)
    cls  = {"contract":"badge-contract","agreement":"badge-agreement","notice":"badge-notice",
             "caselaw":"badge-caselaw","other":"badge-other"}.get(cat,"badge-other")
    return f'<span class="badge {cls}">{text}</span>'

def spam_badge_html(spam):
    if spam == "Spam":
        return '<span class="badge badge-spam">⚠ Spam</span>'
    return '<span class="badge badge-notspam">✓ Not Spam</span>'

def run_prediction(text):
    vec  = vectorizer.transform([preprocess_text(text)])
    pred = model.predict(vec)[0]
    spam = detect_spam(text.lower())
    conf = int(max(model.predict_proba(vec)[0]) * 100)
    return pred, spam, conf

def show_result(pred, spam, conf):
    icon = "✅" if spam == "Not Spam" else "⚠️"
    cls  = "legal" if spam == "Not Spam" else "spam"
    st.markdown(f"""
    <div class="result-banner {cls}">
        <span style="font-size:32px">{icon}</span>
        <div>
            <div class="result-label {cls}">{label_display(pred)}</div>
            <div class="result-desc">Spam Status: <strong>{spam}</strong> &nbsp;|&nbsp; Confidence: <strong>{conf}%</strong></div>
        </div>
    </div>""", unsafe_allow_html=True)

def read_file(uploaded):
    if uploaded.name.endswith(".txt"):
        return uploaded.read().decode("utf-8")
    elif uploaded.name.endswith(".pdf"):
        import pdfplumber
        with pdfplumber.open(io.BytesIO(uploaded.read())) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    elif uploaded.name.endswith(".docx"):
        import docx as _docx
        doc = _docx.Document(io.BytesIO(uploaded.read()))
        return "\n".join(p.text for p in doc.paragraphs)
    return uploaded.read().decode("utf-8", errors="ignore")

def make_pie(label_counts, total, figsize=(4,3.2)):
    labels = list(label_counts.keys())
    values = list(label_counts.values())
    colors = CHART_COLORS[:len(labels)]
    fig, ax = plt.subplots(figsize=figsize)
    bg = "#1a1d27" if DK else "white"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    _, _, autotexts = ax.pie(
        values, labels=None, autopct='%1.0f%%', colors=colors,
        startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.55, edgecolor=bg, linewidth=2.5)
    )
    for t in autotexts:
        t.set_fontsize(9); t.set_color("white"); t.set_fontweight("bold")
    patches = [mpatches.Patch(color=colors[i],
               label=f"{labels[i]}  {values[i]/total*100:.0f}% ({values[i]})")
               for i in range(len(labels))]
    ax.legend(handles=patches, loc="center left", bbox_to_anchor=(1,0.5),
              fontsize=9, frameon=False,
              labelcolor="#f0f2ff" if DK else "#0d1333")
    ax.set_aspect("equal")
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">⚖️</div>
        <div class="sidebar-brand-text">Legal Document<br>Classifier</div>
    </div>
    <div class="sidebar-nav-label">Navigation</div>
    """, unsafe_allow_html=True)

    menu = st.radio(
        "nav",
        ["🏠  Dashboard","✏️  Text Input","📂  Upload File","📊  Analytics","🕘  History"],
        label_visibility="collapsed"
    )

    st.markdown(f"""
    <div class="sidebar-about">
        <strong>About</strong><br>
        This application uses machine learning to classify legal documents and detect spam content.
    </div>""", unsafe_allow_html=True)

page = menu.split("  ")[-1]

# ─────────────────────────────────────────────
# Shared stats
# ─────────────────────────────────────────────
total_docs = len(st.session_state.history)
legal_docs = sum(1 for i in st.session_state.history if i["spam"] == "Not Spam")
spam_docs  = sum(1 for i in st.session_state.history if i["spam"] == "Spam")
now_str    = datetime.now().strftime("%b %d, %Y   %I:%M %p")

# ─────────────────────────────────────────────
# App Title Banner (ALL pages) + dark toggle
# ─────────────────────────────────────────────
moon = "☀️ Light Mode" if DK else "🌙 Dark Mode"
col_banner, col_toggle = st.columns([5, 1])

with col_banner:
    st.markdown(f"""
    <div class="app-title-banner">
        <div>
            <div class="app-title-text">⚖️ Legal Document Classifier</div>
            <div class="app-title-sub">AI-powered legal document analysis &amp; spam detection system</div>
        </div>
        <div style="font-size:14px;color:rgba(255,255,255,0.85);font-weight:700;">📅 {now_str}</div>
    </div>""", unsafe_allow_html=True)

with col_toggle:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button(moon, key="dark_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

# Page sub-title
st.markdown(f"""
<div class="topbar">
    <div class="topbar-title">{page}</div>
    <div class="topbar-date"></div>
</div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════
if page == "Dashboard":
    legal_pct = f"{legal_docs/total_docs*100:.1f}% of total" if total_docs else "—"
    spam_pct  = f"{spam_docs/total_docs*100:.1f}% of total"  if total_docs else "—"

    # ── Stat cards ──
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card">
            <div class="stat-icon blue">📄</div>
            <div>
                <div class="stat-label">Documents Analyzed</div>
                <div class="stat-value">{total_docs:,}</div>
                <div class="stat-sub green">↑ Active session</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon green">✅</div>
            <div>
                <div class="stat-label">Legal Documents</div>
                <div class="stat-value">{legal_docs:,}</div>
                <div class="stat-sub green">{legal_pct}</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon orange">⚠️</div>
            <div>
                <div class="stat-label" style="color:#f79009;font-weight:800;">Spam Detected</div>
                <div class="stat-value">{spam_docs:,}</div>
                <div class="stat-sub orange">{spam_pct}</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon purple">🎯</div>
            <div>
                <div class="stat-label">Model Accuracy</div>
                <div class="stat-value">92.4%</div>
                <div class="stat-sub gray">Overall Accuracy</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Middle row ──
    col_left, col_right = st.columns([3, 1.2])

    with col_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["✏️  Text Input", "📂  Upload File", "📊  Analytics"])

        with tab1:
            st.markdown(f"<p style='font-size:18px;font-weight:800;color:{TXT_MAIN};margin-bottom:12px'>Enter Legal Document Text</p>", unsafe_allow_html=True)
            quick_text = st.text_area("doc_text",
                placeholder="Type or paste your legal document text here...",
                height=150, label_visibility="collapsed", key="dash_text")
            if st.button("🚀  Predict", key="dash_predict"):
                if quick_text.strip():
                    pred, spam, conf = run_prediction(quick_text)
                    st.session_state.history.append({
                        "text":quick_text[:60],"label":pred,
                        "spam":spam,"conf":conf,
                        "time":datetime.now().strftime("%b %d, %Y  %I:%M %p")
                    })
                    show_result(pred, spam, conf)
                else:
                    st.warning("Please enter some text first.")

        with tab2:
            uploaded = st.file_uploader("Upload", type=["txt","pdf","docx"],
                                        label_visibility="collapsed", key="dash_upload")
            if uploaded:
                try:
                    content = read_file(uploaded)
                    st.text_area("Preview", content[:500]+("..." if len(content)>500 else ""),
                                 height=110, disabled=True)
                    if st.button("🚀  Analyze Document", key="dash_file_predict"):
                        pred, spam, conf = run_prediction(content)
                        st.session_state.history.append({
                            "text":uploaded.name[:50],"label":pred,
                            "spam":spam,"conf":conf,
                            "time":datetime.now().strftime("%b %d, %Y  %I:%M %p")
                        })
                        show_result(pred, spam, conf)
                except Exception as e:
                    st.error(f"Could not process file: {e}")

        with tab3:
            if total_docs == 0:
                st.info("No analytics yet — classify some documents first.")
            else:
                lc = {}
                for item in st.session_state.history:
                    lbl = label_display(item["label"])
                    lc[lbl] = lc.get(lbl, 0) + 1
                df_a = pd.DataFrame(lc.items(), columns=["Type","Count"])
                st.dataframe(df_a, use_container_width=True, hide_index=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown(f"""
        <div class="section-card">
            <div class="section-title">How it works?</div>
            <div class="how-step">
                <div class="how-icon blue">📝</div>
                <div class="how-text">Enter text or upload a document</div>
            </div>
            <div class="how-step">
                <div class="how-icon green">🤖</div>
                <div class="how-text">Our AI model analyzes the content</div>
            </div>
            <div class="how-step">
                <div class="how-icon orange">🛡️</div>
                <div class="how-text">Get classification and spam detection result</div>
            </div>
            <div class="how-step">
                <div class="how-icon purple">📥</div>
                <div class="how-text">View analytics and download reports</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_chart, col_preds = st.columns([1, 1.6])

    with col_chart:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Document Type Distribution</div>', unsafe_allow_html=True)
        if total_docs > 0:
            lc = {}
            for item in st.session_state.history:
                lbl = label_display(item["label"])
                lc[lbl] = lc.get(lbl, 0) + 1
            fig = make_pie(lc, total_docs)
            st.pyplot(fig, use_container_width=False)
        else:
            st.info("No data yet.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_preds:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Recent Predictions</div>', unsafe_allow_html=True)
        if total_docs == 0:
            st.info("No predictions yet.")
        else:
            recent = list(reversed(st.session_state.history))[:5]
            rows = "".join(f"""
            <tr>
                <td style="max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
                    📄 {item['text'][:40]}...
                </td>
                <td>{badge_html(item['label'])}</td>
                <td>{spam_badge_html(item['spam'])}</td>
                <td><span class="conf-badge">{item['conf']}%</span></td>
                <td style="color:{TXT_SUB};font-size:15px;white-space:nowrap;font-weight:600">{item['time']}</td>
            </tr>""" for item in recent)
            st.markdown(f"""
            <table class="pred-table">
                <thead><tr>
                    <th>Document Preview</th><th>Type</th>
                    <th>Spam Status</th><th>Confidence</th><th>Date & Time</th>
                </tr></thead>
                <tbody>{rows}</tbody>
            </table>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# TEXT INPUT
# ═══════════════════════════════════════════════
elif page == "Text Input":
    col_main, col_side = st.columns([2.5, 1])
    with col_main:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">✏️ Enter Legal Document Text</div>', unsafe_allow_html=True)
        text_in = st.text_area("t", placeholder="Type or paste your legal document text here...",
                               height=240, label_visibility="collapsed")
        if st.button("🚀  Predict", key="text_predict"):
            if text_in.strip():
                pred, spam, conf = run_prediction(text_in)
                st.session_state.history.append({
                    "text":text_in[:60],"label":pred,"spam":spam,
                    "conf":conf,"time":datetime.now().strftime("%b %d, %Y  %I:%M %p")
                })
                show_result(pred, spam, conf)
            else:
                st.warning("Please enter some text.")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_side:
        st.markdown(f"""
        <div class="section-card">
            <div class="section-title">How it works?</div>
            <div class="how-step"><div class="how-icon blue">📝</div>
                <div class="how-text">Paste your legal document text</div></div>
            <div class="how-step"><div class="how-icon green">🤖</div>
                <div class="how-text">AI model analyzes the content</div></div>
            <div class="how-step"><div class="how-icon orange">🛡️</div>
                <div class="how-text">Get type &amp; spam detection result</div></div>
            <div class="how-step"><div class="how-icon purple">📊</div>
                <div class="how-text">View full analytics in dashboard</div></div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# UPLOAD FILE
# ═══════════════════════════════════════════════
elif page == "Upload File":
    col_main, col_side = st.columns([2.5, 1])
    with col_main:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📂 Upload Legal Document</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload", type=["txt","pdf","docx"],
                                    label_visibility="collapsed", key="file_page_upload")
        if uploaded:
            try:
                content = read_file(uploaded)
                st.markdown(f"<p style='font-size:16px;font-weight:700;color:{TXT_MAIN}'>File: <code>{uploaded.name}</code> &nbsp;<span style='color:{TXT_SUB}'>({len(content):,} characters)</span></p>", unsafe_allow_html=True)
                st.text_area("Preview", content[:800]+("..." if len(content)>800 else ""),
                             height=190, disabled=True)
                if st.button("🚀  Analyze Document", key="file_predict"):
                    pred, spam, conf = run_prediction(content)
                    st.session_state.history.append({
                        "text":uploaded.name[:60],"label":pred,"spam":spam,
                        "conf":conf,"time":datetime.now().strftime("%b %d, %Y  %I:%M %p")
                    })
                    show_result(pred, spam, conf)
            except Exception as e:
                st.error(f"Could not process file: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_side:
        st.markdown(f"""
        <div class="section-card">
            <div class="section-title">Supported Formats</div>
            <div class="how-step"><div class="how-icon blue">📄</div>
                <div class="how-text"><strong>.TXT</strong> — Plain text files</div></div>
            <div class="how-step"><div class="how-icon orange">📕</div>
                <div class="how-text"><strong>.PDF</strong> — PDF documents</div></div>
            <div class="how-step"><div class="how-icon blue">📝</div>
                <div class="how-text"><strong>.DOCX</strong> — Word documents</div></div>
            <div style="margin-top:14px;font-size:16px;color:{TXT_MAIN};font-weight:600;">Max file size: 200 MB</div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# ANALYTICS
# ═══════════════════════════════════════════════
elif page == "Analytics":
    if total_docs == 0:
        st.info("No analytics available yet. Classify some documents first!")
    else:
        c1,c2,c3,c4 = st.columns(4)
        for col, val, lbl, color in [
            (c1, total_docs, "Total Documents", "#5b7fe8"),
            (c2, legal_docs, "Legal Documents", "#34c77b"),
            (c3, spam_docs,  "Spam Detected",   "#f79009"),
            (c4, "92.4%",    "Model Accuracy",  "#a370f7"),
        ]:
            with col:
                st.markdown(f"""
                <div class="analytics-stat">
                    <div class="val" style="color:{color}">{val}</div>
                    <div class="lbl">{lbl}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_pie, col_bar = st.columns(2)

        with col_pie:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Document Type Distribution</div>', unsafe_allow_html=True)
            lc = {}
            for item in st.session_state.history:
                lbl = label_display(item["label"])
                lc[lbl] = lc.get(lbl, 0) + 1
            st.pyplot(make_pie(lc, total_docs, figsize=(4,3)))
            st.markdown('</div>', unsafe_allow_html=True)

        with col_bar:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Legal vs Spam</div>', unsafe_allow_html=True)
            bg = "#1a1d27" if DK else "white"
            fig2, ax2 = plt.subplots(figsize=(4,3))
            fig2.patch.set_facecolor(bg); ax2.set_facecolor(bg)
            bars = ax2.bar(["Legal Documents","Spam"], [legal_docs, spam_docs],
                           color=["#34c77b","#f79009"], width=0.45,
                           edgecolor=bg, linewidth=1.5)
            ax2.bar_label(bars, fmt="%d", padding=5, fontsize=12,
                          fontweight="bold", color="#f0f2ff" if DK else "#0d1333")
            ax2.spines[["top","right","left"]].set_visible(False)
            ax2.tick_params(left=False, labelsize=12,
                            colors="#f0f2ff" if DK else "#0d1333")
            ax2.set_yticks([])
            plt.tight_layout(); st.pyplot(fig2)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">All Predictions</div>', unsafe_allow_html=True)
        df_full = pd.DataFrame(st.session_state.history)
        df_full.columns = ["Document Preview","Label","Spam Status","Confidence","Date & Time"]
        st.dataframe(df_full, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# HISTORY
# ═══════════════════════════════════════════════
elif page == "History":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🕘 Prediction History</div>', unsafe_allow_html=True)
    if total_docs == 0:
        st.info("No predictions yet. Go to Text Input or Upload File to classify documents.")
    else:
        rows = "".join(f"""
        <tr>
            <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
                📄 {item['text'][:55]}
            </td>
            <td>{badge_html(item['label'])}</td>
            <td>{spam_badge_html(item['spam'])}</td>
            <td><span class="conf-badge">{item['conf']}%</span></td>
            <td style="color:{TXT_SUB};font-size:15px;white-space:nowrap;font-weight:600">{item['time']}</td>
        </tr>""" for item in reversed(st.session_state.history))
        st.markdown(f"""
        <table class="pred-table">
            <thead><tr>
                <th>Document Preview</th><th>Type</th>
                <th>Spam Status</th><th>Confidence</th><th>Date & Time</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️  Clear History"):
            st.session_state.history = []
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown(f"""
<div style="margin-top:48px;text-align:center;font-size:15px;
     color:{TXT_SUB};padding-bottom:24px;font-weight:600;">
    © 2025 Legal AI System
</div>""", unsafe_allow_html=True)