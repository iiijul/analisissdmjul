import html
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="IBM HR Analytics & Attrition Risk Predictor",
    page_icon=":material/groups:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CAT_COLS = ["Department", "JobRole", "OverTime", "MaritalStatus", "BusinessTravel"]
NUM_COLS = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "TotalWorkingYears",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
]
FEATURES = CAT_COLS + NUM_COLS
THRESHOLD = 0.40
REPO_URL = "https://github.com/iiijul/analisissdmjul"
NOTEBOOK_NAME = "hr_attrition_colab_github_streamlit.ipynb"
FONT_STACK = "'Plus Jakarta Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"


# --- HIGH-CONTRAST THEME PALETTE & CSS ---
def get_theme(dark_mode: bool) -> dict:
    if dark_mode:
        return {
            "bg": "#090E1A",
            "surface": "#111A2E",
            "surface_alt": "#1E293B",
            "sidebar_bg": "#0D1526",
            "border": "#334155",
            "border_strong": "#475569",
            "text": "#F8FAFC",
            "muted": "#CBD5E1",
            "accent": "#38BDF8",
            "accent_bg": "#0C4A6E",
            "accent_text": "#E0F2FE",
            "accent_soft": "rgba(56, 189, 248, 0.20)",
            "safe": "#34D399",
            "safe_bg": "rgba(16, 185, 129, 0.18)",
            "safe_text": "#A7F3D0",
            "risk": "#F87171",
            "risk_bg": "rgba(239, 68, 68, 0.18)",
            "risk_text": "#FECACA",
            "warn": "#FBBF24",
            "purple": "#C084FC",
            "bar_neutral": "#94A3B8",
            "code_bg": "#0D1526",
            "code_text": "#F1F5F9",
            "grid": "rgba(203, 213, 225, 0.16)",
            "zero_line": "rgba(203, 213, 225, 0.45)",
            "hover_bg": "#1E293B",
            "plotly_template": "plotly_dark",
        }
    return {
        "bg": "#F1F5F9",
        "surface": "#FFFFFF",
        "surface_alt": "#E2E8F0",
        "sidebar_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "border_strong": "#94A3B8",
        "text": "#0F172A",
        "muted": "#334155",
        "accent": "#1D4ED8",
        "accent_bg": "#DBEAFE",
        "accent_text": "#1E3A8A",
        "accent_soft": "rgba(29, 78, 216, 0.12)",
        "safe": "#047857",
        "safe_bg": "#D1FAE5",
        "safe_text": "#065F46",
        "risk": "#B91C1C",
        "risk_bg": "#FEE2E2",
        "risk_text": "#991B1B",
        "warn": "#B45309",
        "purple": "#6D28D9",
        "bar_neutral": "#64748B",
        "code_bg": "#F8FAFC",
        "code_text": "#0F172A",
        "grid": "rgba(15, 23, 42, 0.10)",
        "zero_line": "rgba(15, 23, 42, 0.40)",
        "hover_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
    }


def inject_css(t: dict):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --primary-color: {t['accent']};
            --background-color: {t['bg']};
            --secondary-background-color: {t['surface']};
            --text-color: {t['text']};
        }}

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
        button, input, select, textarea {{
            font-family: {FONT_STACK} !important;
        }}
        code, pre, .stCode, [data-testid="stCode"], [data-testid="stCode"] * {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        }}

        /* App, Header, Toolbar & Sidebar Surfaces */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stHeader"], [data-testid="stToolbar"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stHeader"] button, [data-testid="stToolbar"] button {{
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
            background-color: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stIconMaterial"],
        [data-testid="stHeader"] [data-testid="stIconMaterial"],
        [data-testid="stExpander"] [data-testid="stIconMaterial"] {{
            color: {t['text']} !important;
        }}

        /* Universal High-Contrast Typography */
        h1, h2, h3, h4, h5, h6 {{
            font-family: {FONT_STACK} !important;
            color: {t['text']} !important;
            letter-spacing: -0.02em;
        }}
        p, li, label, strong, b, em, i,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {{
            color: {t['text']} !important;
        }}
        [data-testid="stCaptionContainer"] p, .stCaption {{
            color: {t['muted']} !important;
            font-weight: 500 !important;
        }}
        a {{
            color: {t['accent']} !important;
            font-weight: 600;
        }}

        /* Hero Header with Modern SVG Icon */
        .hero-wrap {{
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 6px;
        }}
        .hero-icon {{
            width: 48px;
            height: 48px;
            border-radius: 14px;
            background: linear-gradient(135deg, {t['accent']}, {t['safe']});
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 6px 16px {t['accent_soft']};
        }}
        .hero-title {{
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.15;
            color: {t['text']} !important;
            margin: 0;
            letter-spacing: -0.03em;
        }}
        .hero-sub {{
            font-size: 0.94rem;
            color: {t['muted']} !important;
            margin: 4px 0 0 0;
        }}

        /* KPI Metric Cards */
        [data-testid="stMetric"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            padding: 16px 20px !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        [data-testid="stMetric"]:hover {{
            border-color: {t['accent']} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {{
            color: {t['text']} !important;
            font-weight: 800 !important;
            font-size: 1.75rem !important;
        }}
        [data-testid="stMetricDelta"] {{
            background-color: {t['surface_alt']} !important;
            padding: 2px 8px !important;
            border-radius: 999px !important;
            width: fit-content !important;
            margin-top: 4px !important;
        }}
        [data-testid="stMetricDelta"] div, [data-testid="stMetricDelta"] span {{
            color: {t['text']} !important;
            font-weight: 600 !important;
        }}

        /* Plotly Chart Container Frame */
        [data-testid="stPlotlyChart"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            padding: 8px 8px 4px 8px !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1.5px solid {t['border']};
            padding-bottom: 4px;
            background-color: transparent !important;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: transparent !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 10px 16px !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background-color: {t['surface_alt']} !important;
        }}
        .stTabs [data-baseweb="tab"] p, .stTabs [data-baseweb="tab"] span {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
        }}
        .stTabs [aria-selected="true"] {{
            border-bottom: 3px solid {t['accent']} !important;
            background-color: {t['accent_soft']} !important;
        }}
        .stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"] span {{
            color: {t['accent']} !important;
            font-weight: 700 !important;
        }}

        /* Expanders & Code Blocks */
        [data-testid="stExpander"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            overflow: hidden !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span {{
            color: {t['text']} !important;
            font-weight: 600 !important;
            background-color: {t['surface']} !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            background-color: {t['surface_alt']} !important;
        }}
        [data-testid="stCode"], [data-testid="stCode"] pre {{
            background-color: {t['code_bg']} !important;
            color: {t['code_text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stCode"] code, [data-testid="stCode"] span {{
            color: {t['code_text']} !important;
        }}
        [data-testid="stCode"] button {{
            background-color: {t['surface_alt']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
        }}
        p code, li code {{
            background-color: {t['surface_alt']} !important;
            color: {t['accent_text']} !important;
            padding: 2px 6px !important;
            border-radius: 6px !important;
            font-size: 0.88em !important;
            font-weight: 600 !important;
        }}

        /* Inputs, Selects, Dropdowns, Sliders & Toggle */
        [data-baseweb="select"] > div, [data-baseweb="input"] > div,
        .stNumberInput input, .stNumberInput button {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border-color: {t['border_strong']} !important;
            border-radius: 10px !important;
        }}
        .stNumberInput button:hover {{
            background-color: {t['surface_alt']} !important;
            color: {t['accent']} !important;
        }}
        [data-baseweb="select"] span, [data-baseweb="select"] div, [data-baseweb="select"] input {{
            color: {t['text']} !important;
        }}
        [data-baseweb="select"] svg {{
            color: {t['text']} !important;
            fill: {t['text']} !important;
        }}
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border_strong']} !important;
        }}
        li[role="option"], li[role="option"] * {{
            color: {t['text']} !important;
            background-color: {t['surface']} !important;
        }}
        li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
            background-color: {t['surface_alt']} !important;
        }}
        [data-baseweb="tag"] {{
            background-color: {t['accent_bg']} !important;
            border: 1px solid {t['accent']} !important;
        }}
        [data-baseweb="tag"] span {{
            color: {t['accent_text']} !important;
            font-weight: 600 !important;
        }}
        [data-baseweb="tag"] svg {{
            fill: {t['accent_text']} !important;
            color: {t['accent_text']} !important;
        }}
        [data-testid="stSlider"] div,
        [data-testid="stSlider"] p,
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"] {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stThumbValue"] {{
            color: {t['accent']} !important;
            font-weight: 700 !important;
        }}

        /* Buttons & Alerts */
        .stButton > button, .stDownloadButton > button, .stLinkButton > a {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        .stButton > button p, .stDownloadButton > button p, .stLinkButton > a p,
        .stButton > button span, .stDownloadButton > button span, .stLinkButton > a span {{
            color: {t['text']} !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {{
            border-color: {t['accent']} !important;
            background-color: {t['accent_bg']} !important;
        }}
        .stButton > button:hover p, .stDownloadButton > button:hover p, .stLinkButton > a:hover p {{
            color: {t['accent_text']} !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stAlert"] * {{
            color: {t['text']} !important;
        }}

        /* Custom Cards, Badges & Clean HTML Tables */
        .insight-card {{
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent']};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
            color: {t['text']};
        }}
        .insight-card ul, .insight-card ol {{
            margin: 0;
            padding-left: 18px;
        }}
        .insight-card li {{
            margin-bottom: 8px;
            line-height: 1.65;
            color: {t['text']} !important;
        }}
        .status-card {{
            border-radius: 14px;
            padding: 16px 20px;
            min-height: 102px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
        }}
        .status-card.safe {{
            background-color: {t['safe_bg']};
            border: 1.5px solid {t['safe']};
        }}
        .status-card.risk {{
            background-color: {t['risk_bg']};
            border: 1.5px solid {t['risk']};
        }}
        .status-label {{
            font-size: 0.85rem;
            font-weight: 700;
            color: {t['muted']} !important;
            margin-bottom: 4px;
        }}
        .status-value-row {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .status-value-safe {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {t['safe']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-value-risk {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {t['risk']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-hint {{
            font-size: 0.80rem;
            font-weight: 500;
            color: {t['text']} !important;
            margin-top: 4px;
        }}
        .badge-best {{
            display: inline-block;
            background-color: {t['safe_bg']};
            color: {t['safe_text']} !important;
            border: 1px solid {t['safe']};
            border-radius: 999px;
            padding: 2px 9px;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            margin-left: 8px;
            vertical-align: middle;
        }}
        .stack-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        .stack-card {{
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 14px 16px;
        }}
        .stack-cat {{
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t['accent']} !important;
            margin-bottom: 4px;
        }}
        .stack-name {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text']} !important;
            margin-bottom: 3px;
        }}
        .stack-desc {{
            font-size: 0.84rem;
            color: {t['muted']} !important;
            line-height: 1.5;
        }}
        .clean-table {{
            width: 100%;
            border-collapse: collapse;
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            overflow: hidden;
            font-size: 0.9rem;
        }}
        .clean-table th {{
            background-color: {t['surface_alt']};
            color: {t['text']};
            font-weight: 700;
            text-align: left;
            padding: 11px 14px;
            border-bottom: 1.5px solid {t['border']};
        }}
        .clean-table td {{
            color: {t['text']};
            padding: 10px 14px;
            border-bottom: 1px solid {t['border']};
        }}
        .clean-table tr.best-row td {{
            background-color: {t['accent_soft']};
            font-weight: 600;
        }}
        .clean-table tr:last-child td {{
            border-bottom: none;
        }}
        
        /* === UNIVERSAL HIGH-CONTRAST BUTTON & DARK/LIGHT FIX === */
        /* Inline code */
        p code, li code, td code, .insight-card code {{
            background-color: {t["surface_alt"]} !important;
            color: {t["accent"]} !important;
            border: 1px solid {t["border"]} !important;
            padding: 1px 6px !important;
            border-radius: 5px !important;
        }}

        /* Primary buttons (white text on accent blue in both Light & Dark Mode) */
        [data-testid="stBaseLinkButton-primary"],
        [data-testid="stLinkButton"] a[data-testid*="primary"],
        [data-testid="stLinkButton"] a[kind="primary"],
        [data-testid="stBaseButton-primary"],
        button[kind="primary"] {{
            background-color: {t["accent"]} !important;
            border: 1px solid {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseLinkButton-primary"] *,
        [data-testid="stLinkButton"] a[data-testid*="primary"] *,
        [data-testid="stLinkButton"] a[kind="primary"] *,
        [data-testid="stBaseButton-primary"] *,
        button[kind="primary"] * {{
            color: #FFFFFF !important;
        }}

        /* Secondary buttons (link, download, regular buttons — never white-on-white in Dark Mode) */
        [data-testid="stBaseLinkButton-secondary"],
        [data-testid="stLinkButton"] a[data-testid*="secondary"],
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]),
        [data-testid="stBaseButton-secondary"],
        [data-testid="stDownloadButton"] button,
        button[kind="secondary"] {{
            background-color: {t["surface_alt"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stBaseLinkButton-secondary"] *,
        [data-testid="stLinkButton"] a[data-testid*="secondary"] *,
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]) *,
        [data-testid="stBaseButton-secondary"] *,
        [data-testid="stDownloadButton"] button *,
        button[kind="secondary"] * {{
            color: {t["text"]} !important;
        }}
        [data-testid="stBaseLinkButton-secondary"]:hover,
        [data-testid="stLinkButton"] a[data-testid*="secondary"]:hover,
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]):hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover,
        button[kind="secondary"]:hover {{
            background-color: {t["accent_bg"]} !important;
            border-color: {t["accent"]} !important;
        }}

        /* Metric delta pills */
        [data-testid="stMetricDelta"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["muted"]} !important;
            border-radius: 999px !important;
            padding: 2px 8px !important;
        }}
        [data-testid="stMetricDelta"] * {{
            color: {t["muted"]} !important;
        }}

        /* Selectbox, inputs, popovers, sliders */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] {{
            background-color: {t["surface"]} !important;
            border-color: {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-baseweb="select"] input,
        [data-baseweb="select"] [role="combobox"],
        [data-baseweb="input"] input {{
            color: {t["text"]} !important;
            -webkit-text-fill-color: {t["text"]} !important;
        }}
        /* Multiselect filter tags: high-specificity override (beats stSidebar span/svg rules) */
        [data-testid="stSidebar"] [data-baseweb="tag"],
        [data-testid="stMultiSelect"] [data-baseweb="tag"],
        [data-baseweb="tag"] {{
            background-color: #2563EB !important;
            border: 1px solid #1D4ED8 !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="tag"] *,
        [data-testid="stSidebar"] [data-baseweb="tag"] span,
        [data-testid="stSidebar"] [data-baseweb="tag"] div,
        [data-testid="stSidebar"] [data-baseweb="tag"] svg,
        [data-testid="stSidebar"] [data-baseweb="tag"] svg path,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] *,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] span,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
        [data-baseweb="tag"] *,
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }}
        [data-baseweb="popover"] [data-baseweb="menu"],
        [data-baseweb="popover"] ul {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        [data-baseweb="popover"] li {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        [data-baseweb="popover"] li:hover {{
            background-color: {t["accent_bg"]} !important;
        }}
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stThumbValue"] {{
            color: {t["text"]} !important;
        }}

        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, t: dict, title: str, subtitle: str = "", height: int = 440, show_legend: bool = True) -> go.Figure:
    full_title = f"<b>{title}</b>"
    if subtitle:
        full_title += f"<br><span style='font-size:12px;color:{t['muted']}'>{subtitle}</span>"
    fig.update_layout(
        template=t["plotly_template"],
        title=dict(
            text=full_title,
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=15, color=t["text"], family=FONT_STACK),
        ),
        font=dict(family=FONT_STACK, size=12, color=t["text"]),
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        height=height,
        margin=dict(l=24, r=32, t=108 if show_legend else 96, b=42),
        showlegend=show_legend,
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            font_size=12,
            font_family=FONT_STACK,
            font_color=t["text"],
            bordercolor=t["border_strong"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title=None,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=t["text"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=t["border_strong"],
        tickfont=dict(color=t["muted"], size=11),
        title_font=dict(color=t["text"], size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=t["grid"],
        gridwidth=1,
        zeroline=True,
        zerolinecolor=t["zero_line"],
        tickfont=dict(color=t["muted"], size=11),
        title_font=dict(color=t["text"], size=12),
    )
    return fig


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/hr_attrition.csv")
    df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(
        df["YearsAtCompany"],
        bins=[-1, 1, 3, 5, 10, 50],
        labels=["0-1 thn", "2-3 thn", "4-5 thn", "6-10 thn", ">10 thn"],
    ).astype(str)
    return df


def _make_preprocessor(scale_num: bool = False) -> ColumnTransformer:
    num_tf = StandardScaler() if scale_num else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", num_tf, NUM_COLS),
        ]
    )


def _train_and_benchmark(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["AttritionFlag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocessor", _make_preprocessor(scale_num=True)),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", _make_preprocessor(scale_num=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=180, max_depth=10, min_samples_leaf=4,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", _make_preprocessor(scale_num=False)),
            ("classifier", GradientBoostingClassifier(
                n_estimators=140, max_depth=3, learning_rate=0.05, random_state=42,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("preprocessor", _make_preprocessor(scale_num=False)),
            ("classifier", ExtraTreesClassifier(
                n_estimators=180, max_depth=12, min_samples_leaf=4,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, pipe in candidates.items():
        oof_prob = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        oof_pred = (oof_prob >= THRESHOLD).astype(int)
        cv_auc = roc_auc_score(y_train, oof_prob) * 100
        cv_acc = accuracy_score(y_train, oof_pred) * 100
        cv_rec = recall_score(y_train, oof_pred) * 100
        cv_prec = precision_score(y_train, oof_pred, zero_division=0) * 100
        cv_f1 = f1_score(y_train, oof_pred, zero_division=0) * 100
        cv_comp = 0.5 * cv_auc + 0.5 * cv_f1
        rows.append({
            "model": name,
            "cv_roc_auc": round(float(cv_auc), 2),
            "cv_accuracy": round(float(cv_acc), 2),
            "cv_recall": round(float(cv_rec), 2),
            "cv_precision": round(float(cv_prec), 2),
            "cv_f1": round(float(cv_f1), 2),
            "cv_composite": round(float(cv_comp), 2),
        })

    rows = sorted(rows, key=lambda r: r["cv_composite"], reverse=True)
    best_name = rows[0]["model"]
    best_pipe = candidates[best_name]
    best_pipe.fit(X_train, y_train)
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= THRESHOLD).astype(int)
    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_prob) * 100), 2),
        "accuracy": round(float(accuracy_score(y_test, test_pred) * 100), 2),
        "recall": round(float(recall_score(y_test, test_pred) * 100), 2),
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0) * 100), 2),
        "f1_score": round(float(f1_score(y_test, test_pred, zero_division=0) * 100), 2),
    }
    meta = {
        "selected_model": best_name,
        "selection_criterion": (
            "CV Composite HR Score tertinggi (50% CV ROC-AUC + 50% CV F1-Score Resign) "
            "dihitung murni via 5-Fold Stratified CV pada X_train tanpa menyentuh X_test"
        ),
        "threshold": THRESHOLD,
        "comparison": rows,
        "holdout_metrics": holdout_metrics,
    }
    return best_pipe, meta


@st.cache_resource
def load_or_train_model(df: pd.DataFrame):
    model_path = "models/attrition_model.joblib"
    meta_path = "models/model_comparison.json"
    if os.path.exists(model_path) and os.path.exists(meta_path):
        try:
            loaded_model = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)
            if "holdout_metrics" in loaded_meta:
                return loaded_model, loaded_meta
        except Exception:
            pass
    return _train_and_benchmark(df)


df = load_data()
model, model_meta = load_or_train_model(df)
selected_model_name = model_meta["selected_model"]
comparison_df = pd.DataFrame(model_meta["comparison"])
best_cv = comparison_df[comparison_df["model"] == selected_model_name].iloc[0]
holdout_metrics = model_meta["holdout_metrics"]

# --- SIDEBAR: THEME TOGGLE & FILTERS ---
st.sidebar.markdown("### :material/contrast: Tampilan")
dark_mode = st.sidebar.toggle("Dark Mode", value=False)
t = get_theme(dark_mode)
inject_css(t)

st.sidebar.divider()
st.sidebar.markdown("### :material/tune: Filter Dashboard")
st.sidebar.caption("Berlaku pada Tab 2 (Dashboard Analitik) dan Tab 4 (Data).")

departments = sorted(df["Department"].unique())
selected_depts = st.sidebar.multiselect("Department", departments, default=departments)

roles = sorted(df[df["Department"].isin(selected_depts)]["JobRole"].unique())
selected_roles = st.sidebar.multiselect("Job Role", roles, default=roles)

overtime_opts = sorted(df["OverTime"].unique())
selected_overtime = st.sidebar.multiselect("OverTime (Lembur)", overtime_opts, default=overtime_opts)

genders = sorted(df["Gender"].unique())
selected_genders = st.sidebar.multiselect("Gender", genders, default=genders)

filtered_df = df[
    (df["Department"].isin(selected_depts))
    & (df["JobRole"].isin(selected_roles))
    & (df["OverTime"].isin(selected_overtime))
    & (df["Gender"].isin(selected_genders))
]

st.sidebar.divider()
st.sidebar.link_button("Repository GitHub", REPO_URL, icon=":material/code:", use_container_width=True)

# --- MODERN HERO HEADER (SVG ICON) ---
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-icon">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>
                <circle cx="9" cy="7" r="4"/>
                <path d="M22 21v-2a4 4 0 0 0-3-3.87"/>
                <path d="M16 3.13a4 4 0 0 1 0 7.75"/>
            </svg>
        </div>
        <div>
            <h1 class="hero-title">IBM HR Analytics &amp; Attrition Risk Predictor</h1>
            <p class="hero-sub">End-to-end People Analytics &amp; Multi-Model Machine Learning dari Kaggle IBM HR Attrition — Google Colab &rarr; GitHub &rarr; Streamlit</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/travel_explore: 1. Ringkasan & EDA",
        ":material/monitoring: 2. Dashboard Analitik",
        ":material/neurology: 3. Modeling & Simulator",
        ":material/dataset: 4. Data & Cara Replikasi",
    ]
)

# ==================== TAB 1: RINGKASAN & EDA ====================
with tab1:
    st.subheader("1. Gambaran Dataset & Kualitas Data")
    st.write(
        "Dataset **IBM HR Analytics Employee Attrition & Performance** dari Kaggle "
        "(`pavansubhasht/ibm-hr-analytics-attrition-dataset`) memuat data profil karyawan, "
        "kompensasi, beban kerja, kepuasan, serta status *attrition* (resign vs bertahan). "
        "Tahap *Exploratory Data Analysis (EDA)* dilakukan di Google Colab sebelum membandingkan dan memilih model terbaik."
    )

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Jumlah Karyawan", f"{df.shape[0]:,}")
    q2.metric("Jumlah Kolom Asli", "35")
    q3.metric("Missing Values", f"{int(df.isna().sum().sum())}")
    q4.metric("Data Duplikat", f"{int(df.duplicated().sum())}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("2. Temuan Utama (Key Insights) dari EDA")
    st.markdown(
        """
        <div class="insight-card">
        <ul>
            <li><b>Tingkat Attrition Keseluruhan:</b> Dari <b>1.470 karyawan</b>, sebanyak <b>237 orang (16,12%)</b> tercatat resign. Tiga kolom konstan (<code>EmployeeCount</code>, <code>Over18</code>, <code>StandardHours</code>) dikeluarkan dari pemodelan.</li>
            <li><b>Faktor Lembur (OverTime):</b> Karyawan yang bekerja lembur memiliki tingkat resign <b>30,53%</b> — hampir <b>3 kali lipat</b> dibanding karyawan tanpa lembur (<b>10,44%</b>).</li>
            <li><b>Kesenjangan Kompensasi:</b> Median gaji bulanan karyawan yang resign (<b>$3.202</b>) terpaut sekitar <b>38,5% lebih rendah</b> dibanding karyawan yang bertahan (<b>$5.204</b>).</li>
            <li><b>Jabatan Paling Rentan:</b> <b>Sales Representative</b> mencatat attrition tertinggi (<b>39,76%</b>) dengan rata-rata gaji terendah ($2.626), diikuti <b>Laboratory Technician (23,94%)</b> dan <b>Human Resources (23,08%)</b>.</li>
            <li><b>Risiko Tahun Pertama (Onboarding):</b> Karyawan dengan masa kerja <b>0–1 tahun</b> memiliki tingkat resign <b>34,88%</b>, lalu turun drastis menjadi <b>18,43%</b> (2–3 tahun) dan <b>8,13%</b> (&gt;10 tahun).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Ringkasan Attrition per Department**")
        dept_tbl = (
            df.groupby("Department", as_index=False)
            .agg(
                Karyawan=("AttritionFlag", "count"),
                Resign=("AttritionFlag", "sum"),
                Attrition_Rate=("AttritionFlag", lambda s: s.mean() * 100),
                Avg_Income=("MonthlyIncome", "mean"),
            )
            .sort_values("Attrition_Rate", ascending=False)
        )
        rows_dept = "".join(
            f"<tr><td><b>{html.escape(str(r['Department']))}</b></td>"
            f"<td>{int(r['Karyawan']):,}</td>"
            f"<td>{int(r['Resign']):,}</td>"
            f"<td style='color:{t['risk'] if r['Attrition_Rate'] >= 18 else t['safe']};font-weight:700;'>{r['Attrition_Rate']:.2f}%</td>"
            f"<td>${r['Avg_Income']:,.0f}</td></tr>"
            for _, r in dept_tbl.iterrows()
        )
        st.markdown(
            f"<table class='clean-table'><thead><tr><th>Department</th><th>Karyawan</th><th>Resign</th>"
            f"<th>Attrition Rate</th><th>Avg Gaji</th></tr></thead><tbody>{rows_dept}</tbody></table>",
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown("**Top 5 Job Role dengan Attrition Rate Tertinggi**")
        role_high = (
            df.groupby("JobRole", as_index=False)
            .agg(
                Karyawan=("AttritionFlag", "count"),
                Resign=("AttritionFlag", "sum"),
                Attrition_Rate=("AttritionFlag", lambda s: s.mean() * 100),
                Avg_Income=("MonthlyIncome", "mean"),
            )
            .sort_values("Attrition_Rate", ascending=False)
            .head(5)
        )
        rows_role = "".join(
            f"<tr><td><b>{html.escape(str(r['JobRole']))}</b></td>"
            f"<td>{int(r['Karyawan']):,}</td>"
            f"<td style='color:{t['risk'] if r['Attrition_Rate'] >= 20 else t['accent']};font-weight:700;'>{r['Attrition_Rate']:.2f}%</td>"
            f"<td>${r['Avg_Income']:,.0f}</td></tr>"
            for _, r in role_high.iterrows()
        )
        st.markdown(
            f"<table class='clean-table'><thead><tr><th>Job Role</th><th>Karyawan</th>"
            f"<th>Attrition Rate</th><th>Avg Gaji</th></tr></thead><tbody>{rows_role}</tbody></table>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Lihat Kode: Download Kaggle & EDA di Google Colab", icon=":material/terminal:"):
        st.code(
            '''import os, shutil, kagglehub
import pandas as pd

# 1. Download dataset publik dari Kaggle tanpa perlu upload kaggle.json
path = kagglehub.dataset_download("pavansubhasht/ibm-hr-analytics-attrition-dataset")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
os.makedirs("data", exist_ok=True)
shutil.copy(os.path.join(path, csv_file), "data/hr_attrition.csv")

# 2. Load & buat kolom target numerik
df = pd.read_csv("data/hr_attrition.csv")
df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)

# 3. Cek kualitas data & ringkasan attrition per departemen & lembur
print("Missing:", df.isna().sum().sum(), "| Duplikat:", df.duplicated().sum())
print(df.groupby("Department")["AttritionFlag"].mean() * 100)
print(df.groupby("OverTime")["AttritionFlag"].mean() * 100)''',
            language="python",
        )

# ==================== TAB 2: DASHBOARD ANALITIK ====================
with tab2:
    if filtered_df.empty:
        st.warning("Tidak ada data karyawan yang cocok dengan filter di sidebar.")
    else:
        total_emp = len(filtered_df)
        resign_emp = int(filtered_df["AttritionFlag"].sum())
        attr_rate = (resign_emp / total_emp * 100) if total_emp > 0 else 0.0
        avg_income = filtered_df["MonthlyIncome"].mean()
        avg_tenure = filtered_df["YearsAtCompany"].mean()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Karyawan", f"{total_emp:,}")
        c2.metric("Attrition Rate", f"{attr_rate:.2f}%", f"{resign_emp:,} resign", delta_color="off")
        c3.metric("Rata-rata Gaji Bulanan", f"${avg_income:,.0f}")
        c4.metric("Rata-rata Masa Kerja", f"{avg_tenure:.1f} thn")

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Row 1: Attrition by JobRole & OverTime Impact by Department ---
        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            role_df = (
                filtered_df.groupby("JobRole", as_index=False)
                .agg(
                    Karyawan=("AttritionFlag", "count"),
                    Resign=("AttritionFlag", "sum"),
                    AttritionRate=("AttritionFlag", lambda s: s.mean() * 100),
                    AvgIncome=("MonthlyIncome", "mean"),
                )
                .sort_values("AttritionRate")
            )
            role_colors = [t["risk"] if v >= 20 else t["accent"] for v in role_df["AttritionRate"]]

            fig_role = go.Figure(
                go.Bar(
                    x=role_df["AttritionRate"],
                    y=role_df["JobRole"],
                    orientation="h",
                    marker=dict(color=role_colors, line=dict(width=0)),
                    text=role_df["AttritionRate"].apply(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color=t["text"], family=FONT_STACK),
                    customdata=np.stack([role_df["Resign"], role_df["Karyawan"], role_df["AvgIncome"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>Attrition Rate: %{x:.1f}%<br>"
                        "Resign: %{customdata[0]:.0f} dari %{customdata[1]:.0f} karyawan<br>"
                        "Rata-rata Gaji: $%{customdata[2]:,.0f}<extra></extra>"
                    ),
                )
            )
            fig_role.add_vline(
                x=attr_rate,
                line_dash="dash",
                line_color=t["muted"],
                line_width=1.5,
                annotation_text=f"Rata-rata ({attr_rate:.1f}%)",
                annotation_position="bottom right",
                annotation_font=dict(size=11, color=t["text"], family=FONT_STACK),
                annotation_bgcolor=t["surface"],
                annotation_bordercolor=t["border_strong"],
            )
            style_fig(
                fig_role,
                t,
                title="Attrition Rate per Jabatan (Job Role)",
                subtitle="Merah = risiko tinggi (>=20%) | Biru = di bawah ambang 20%",
                height=460,
                show_legend=False,
            )
            max_r = max(52, float(role_df["AttritionRate"].max()) * 1.24)
            fig_role.update_xaxes(showgrid=True, gridcolor=t["grid"], ticksuffix="%", range=[0, max_r])
            fig_role.update_yaxes(showgrid=False)
            fig_role.update_layout(margin=dict(l=24, r=52, t=98, b=36))
            st.plotly_chart(fig_role, use_container_width=True)

        with col_right:
            ot_dept = (
                filtered_df.groupby(["Department", "OverTime"], as_index=False)
                .agg(
                    Karyawan=("AttritionFlag", "count"),
                    AttritionRate=("AttritionFlag", lambda s: s.mean() * 100),
                )
            )
            fig_ot = go.Figure()
            for ot_val, label, color in [("No", "Tanpa Lembur", t["safe"]), ("Yes", "Lembur (OverTime)", t["risk"])]:
                sub = ot_dept[ot_dept["OverTime"] == ot_val]
                if not sub.empty:
                    fig_ot.add_trace(
                        go.Bar(
                            x=sub["Department"],
                            y=sub["AttritionRate"],
                            name=label,
                            marker_color=color,
                            text=sub["AttritionRate"].apply(lambda v: f"{v:.1f}%"),
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=11, color=t["text"], family=FONT_STACK),
                            customdata=sub["Karyawan"],
                            hovertemplate="<b>%{x}</b> (" + label + ")<br>Attrition: %{y:.1f}%<br>Karyawan: %{customdata:,}<extra></extra>",
                        )
                    )
            style_fig(
                fig_ot,
                t,
                title="Dampak Lembur terhadap Attrition per Departemen",
                subtitle="Lembur meningkatkan risiko resign hingga ~3x lipat di semua departemen",
                height=460,
                show_legend=True,
            )
            fig_ot.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig_ot.update_yaxes(ticksuffix="%", range=[0, max(54, float(ot_dept["AttritionRate"].max()) * 1.24)])
            st.plotly_chart(fig_ot, use_container_width=True)

        # --- Row 2: Monthly Income Distribution & Tenure Risk Curve ---
        col_left2, col_right2 = st.columns(2)

        with col_left2:
            fig_inc = go.Figure()
            for status, label, color in [("No", "Bertahan (No)", t["safe"]), ("Yes", "Resign (Yes)", t["risk"])]:
                sub = filtered_df[filtered_df["Attrition"] == status]
                if not sub.empty:
                    fig_inc.add_trace(
                        go.Box(
                            y=sub["MonthlyIncome"],
                            name=label,
                            marker_color=color,
                            line=dict(color=color, width=2),
                            boxmean=True,
                            hovertemplate="<b>" + label + "</b><br>Gaji Bulanan: $%{y:,.0f}<extra></extra>",
                        )
                    )
            style_fig(
                fig_inc,
                t,
                title="Distribusi Gaji Bulanan: Bertahan vs Resign",
                subtitle="Karyawan yang resign terkonsentrasi pada rentang gaji lebih rendah",
                height=430,
                show_legend=False,
            )
            fig_inc.update_yaxes(title_text="Monthly Income ($)", tickprefix="$", separatethousands=True)
            st.plotly_chart(fig_inc, use_container_width=True)

        with col_right2:
            tenure_order = ["0-1 thn", "2-3 thn", "4-5 thn", "6-10 thn", ">10 thn"]
            ten_df = (
                filtered_df.groupby("TenureGroup", as_index=False)
                .agg(
                    Karyawan=("AttritionFlag", "count"),
                    AttritionRate=("AttritionFlag", lambda s: s.mean() * 100),
                )
            )
            ten_df["Order"] = ten_df["TenureGroup"].apply(
                lambda x: tenure_order.index(x) if x in tenure_order else 99
            )
            ten_df = ten_df.sort_values("Order")

            fig_ten = go.Figure()
            fig_ten.add_trace(
                go.Scatter(
                    x=ten_df["TenureGroup"],
                    y=ten_df["AttritionRate"],
                    mode="lines+markers+text",
                    name="Attrition Rate",
                    line=dict(color=t["accent"], width=3),
                    marker=dict(
                        size=10,
                        color=[t["risk"] if v >= 25 else t["accent"] for v in ten_df["AttritionRate"]],
                    ),
                    text=ten_df["AttritionRate"].apply(lambda v: f"{v:.1f}%"),
                    textposition="top center",
                    cliponaxis=False,
                    textfont=dict(size=11, color=t["text"], family=FONT_STACK),
                    customdata=ten_df["Karyawan"],
                    hovertemplate="<b>Masa Kerja %{x}</b><br>Attrition Rate: %{y:.1f}%<br>Karyawan: %{customdata:,}<extra></extra>",
                )
            )
            y_ten_max = max(54, float(ten_df["AttritionRate"].max()) * 1.32)
            if "0-1 thn" in ten_df["TenureGroup"].values:
                fig_ten.add_vrect(
                    x0=-0.4,
                    x1=0.4,
                    fillcolor=t["risk_bg"],
                    line_width=0,
                )
                fig_ten.add_annotation(
                    x=0.45,
                    y=y_ten_max * 0.90,
                    xanchor="left",
                    yanchor="middle",
                    text="<b>Zona Kritis Onboarding</b>",
                    showarrow=False,
                    font=dict(size=11, color=t["risk"], family=FONT_STACK),
                    bgcolor=t["surface"],
                    bordercolor=t["risk"],
                    borderwidth=1,
                    borderpad=4,
                )
            style_fig(
                fig_ten,
                t,
                title="Risiko Attrition Berdasarkan Masa Kerja",
                subtitle="Risiko resign memuncak pada tahun pertama lalu menurun stabil",
                height=430,
                show_legend=False,
            )
            fig_ten.update_xaxes(title_text="Masa Kerja di Perusahaan")
            fig_ten.update_yaxes(
                title_text="Attrition Rate (%)",
                ticksuffix="%",
                range=[0, y_ten_max],
            )
            st.plotly_chart(fig_ten, use_container_width=True)

        with st.expander("Lihat Kode: Visualisasi Interaktif Plotly", icon=":material/terminal:"):
            st.code(
                '''import plotly.graph_objects as go

role_df = df.groupby("JobRole", as_index=False).agg(
    AttritionRate=("AttritionFlag", lambda s: s.mean() * 100)
).sort_values("AttritionRate")

colors = ["#B91C1C" if v >= 20 else "#1D4ED8" for v in role_df["AttritionRate"]]
fig = go.Figure(go.Bar(
    x=role_df["AttritionRate"], y=role_df["JobRole"], orientation="h",
    marker_color=colors,
    text=[f"{v:.1f}%" for v in role_df["AttritionRate"]],
    textposition="outside"
))
fig.add_vline(x=df["AttritionFlag"].mean() * 100, line_dash="dash")
fig.update_layout(title="Attrition Rate per Job Role", font_family="Plus Jakarta Sans, Helvetica")
fig.show()''',
                language="python",
            )

# ==================== TAB 3: MODELING & SIMULATOR ====================
with tab3:
    st.subheader("1. Perbandingan & Pemilihan Model (5-Fold CV — Bebas Test Leakage)")
    st.write(
        "Untuk memastikan pemilihan algoritma objektif dan **bebas *data leakage***, kami membandingkan **4 model klasifikasi** "
        "menggunakan **5-Fold Stratified Cross-Validation pada data latih (`X_train`, 80%) saja**. "
        "Data uji (`X_test`, 20%) tidak disentuh selama pemilihan model dan hanya dipakai sekali di akhir untuk evaluasi netral."
    )

    # Model Comparison HTML Table (5-Fold CV on X_train)
    cmp_rows_html = ""
    for _, r in comparison_df.iterrows():
        is_best = r["model"] == selected_model_name
        row_cls = " class='best-row'" if is_best else ""
        badge = "<span class='badge-best'>TERPILIH</span>" if is_best else ""
        cmp_rows_html += (
            f"<tr{row_cls}>"
            f"<td><b>{html.escape(str(r['model']))}</b>{badge}</td>"
            f"<td>{r['cv_roc_auc']:.2f}%</td>"
            f"<td>{r['cv_accuracy']:.2f}%</td>"
            f"<td>{r['cv_recall']:.2f}%</td>"
            f"<td>{r['cv_precision']:.2f}%</td>"
            f"<td>{r['cv_f1']:.2f}%</td>"
            f"<td style='color:{t['safe'] if is_best else t['text']};font-weight:800;'>{r['cv_composite']:.2f}</td>"
            f"</tr>"
        )
    st.markdown(
        "<table class='clean-table'><thead><tr>"
        "<th>Model</th><th>CV ROC-AUC</th><th>CV Accuracy</th>"
        "<th>CV Recall (Resign)</th><th>CV Precision</th><th>CV F1-Score</th><th>CV Composite Score</th>"
        f"</tr></thead><tbody>{cmp_rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Grouped Bar Chart Comparing 4 Models (5-Fold CV)
    fig_cmp = go.Figure()
    for col, label, color in [
        ("cv_roc_auc", "CV ROC-AUC", t["accent"]),
        ("cv_accuracy", "CV Accuracy", t["safe"]),
        ("cv_recall", "CV Recall (Resign)", t["warn"]),
        ("cv_f1", "CV F1-Score (Resign)", t["purple"]),
    ]:
        fig_cmp.add_trace(
            go.Bar(
                x=comparison_df["model"],
                y=comparison_df[col],
                name=label,
                marker_color=color,
                text=comparison_df[col].apply(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(size=11, color=t["text"], family=FONT_STACK),
                hovertemplate="<b>%{x}</b><br>" + label + ": %{y:.2f}%<extra></extra>",
            )
        )
    style_fig(
        fig_cmp,
        t,
        title="Perbandingan 4 Algoritma pada 5-Fold CV (X_train, Threshold 40%)",
        subtitle=f"Model terpilih: {selected_model_name} dengan CV Composite Score tertinggi ({best_cv['cv_composite']:.2f})",
        height=410,
    )
    fig_cmp.update_layout(barmode="group", bargap=0.24, bargroupgap=0.06)
    fig_cmp.update_yaxes(title_text="Skor CV (%)", ticksuffix="%", range=[0, 102])
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.markdown(
        f"""
        <div class="insight-card">
        <b>Alasan Pemilihan Model ({html.escape(selected_model_name)}) &amp; Jaminan Anti-Leakage:</b>
        <ul>
            <li><b>Kriteria Seleksi:</b> {html.escape(model_meta['selection_criterion'])}.</li>
            <li><b>Mengapa Tidak Hanya Accuracy?</b> Pada data tidak seimbang (16,1% resign), <i>Gradient Boosting</i> mencatat CV Accuracy tertinggi (86,73%), namun CV Recall Resign-nya hanya <b>38,42%</b> — lebih dari 60% karyawan yang akan resign tidak terdeteksi.</li>
            <li><b>Keseimbangan Terbaik:</b> <b>{html.escape(selected_model_name)}</b> unggul pada <b>CV Composite Score ({best_cv['cv_composite']:.2f})</b> dengan <b>CV ROC-AUC {best_cv['cv_roc_auc']:.2f}%</b>, <b>CV F1-Score tertinggi ({best_cv['cv_f1']:.2f}%)</b>, dan <b>CV Recall {best_cv['cv_recall']:.2f}%</b>.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader(f"2. Evaluasi Final Hold-Out Test Set & Feature Importance ({selected_model_name})")
    st.caption("Skor di bawah ini dievaluasi sekali pada 20% data uji (X_test) yang tidak pernah disentuh saat seleksi model.")

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Hold-Out ROC-AUC", f"{holdout_metrics['roc_auc']:.2f}%")
    e2.metric("Hold-Out Accuracy", f"{holdout_metrics['accuracy']:.2f}%")
    e3.metric("Hold-Out Recall (Resign)", f"{holdout_metrics['recall']:.2f}%")
    e4.metric("Hold-Out F1-Score", f"{holdout_metrics['f1_score']:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    clf_step = model.named_steps["classifier"]
    raw_imp = clf_step.feature_importances_ if hasattr(clf_step, "feature_importances_") else np.abs(clf_step.coef_[0])
    norm_imp = (raw_imp / raw_imp.sum()) * 100
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": norm_imp})
    fi_df["Feature"] = fi_df["Feature"].str.replace("cat__", "", regex=False).str.replace("num__", "", regex=False)
    fi_top = fi_df.sort_values("Importance", ascending=True).tail(10)
    top3_feats = set(fi_top.tail(3)["Feature"])
    fi_colors = [t["accent"] if f in top3_feats else t["bar_neutral"] for f in fi_top["Feature"]]

    fig_fi = go.Figure(
        go.Bar(
            x=fi_top["Importance"],
            y=fi_top["Feature"],
            orientation="h",
            marker=dict(color=fi_colors),
            text=fi_top["Importance"].apply(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(size=11, color=t["text"], family=FONT_STACK),
            hovertemplate="<b>%{y}</b><br>Kontribusi Fitur: %{x:.2f}%<extra></extra>",
        )
    )
    style_fig(
        fig_fi,
        t,
        title=f"Top 10 Fitur Paling Berpengaruh ({selected_model_name})",
        subtitle="Gaji bulanan, usia, pengalaman kerja, masa kerja, dan lembur menjadi pendorong utama",
        height=390,
    )
    fig_fi.update_xaxes(
        showgrid=True,
        gridcolor=t["grid"],
        ticksuffix="%",
        range=[0, max(18, float(fi_top["Importance"].max()) + 4)],
    )
    fig_fi.update_yaxes(showgrid=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("Lihat Kode: Benchmark 4 Model via 5-Fold CV (Bebas Test Leakage)", icon=":material/terminal:"):
        st.code(
            '''import json, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, f1_score

# 1. Split 80/20 — X_test TIDAK disentuh saat pemilihan model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2. Seleksi model murni via 5-Fold CV pada X_train
best_name, best_score, best_pipe = None, -1, None
for name, pipe in candidates.items():
    oof_prob = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_auc = roc_auc_score(y_train, oof_prob) * 100
    cv_f1 = f1_score(y_train, oof_prob >= 0.40) * 100
    score = 0.5 * cv_auc + 0.5 * cv_f1
    if score > best_score:
        best_name, best_score, best_pipe = name, score, pipe

# 3. Latih model terpilih pada X_train & evaluasi SEKALI pada hold-out X_test
best_pipe.fit(X_train, y_train)
test_prob = best_pipe.predict_proba(X_test)[:, 1]
joblib.dump(best_pipe, "models/attrition_model.joblib", compress=3)''',
            language="python",
        )

    st.divider()
    st.subheader("3. Simulator Prediksi Risiko Resign & Sensitivitas Gaji")
    st.write(
        f"Menggunakan model terpilih (**{selected_model_name}**). Sesuaikan profil karyawan di bawah ini "
        "untuk memprediksi probabilitas resign secara real-time:"
    )

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        in_dept = st.selectbox("Department", sorted(df["Department"].unique()))
        valid_roles = sorted(df[df["Department"] == in_dept]["JobRole"].unique())
        in_role = st.selectbox("Job Role", valid_roles)
        in_overtime = st.selectbox("OverTime (Lembur)", ["No", "Yes"], index=1)
        in_marital = st.selectbox("Marital Status", sorted(df["MaritalStatus"].unique()), index=2)
        in_travel = st.selectbox("Business Travel", sorted(df["BusinessTravel"].unique()))

    with col_in2:
        in_age = st.slider("Usia (Age)", min_value=18, max_value=60, value=29)
        in_income = st.number_input(
            "Gaji Bulanan / Monthly Income ($)", min_value=1000, max_value=20000, value=3200, step=200
        )
        in_years_co = st.slider("Masa Kerja di Perusahaan (Tahun)", min_value=0, max_value=35, value=1)
        in_total_work = st.slider(
            "Total Pengalaman Kerja (Tahun)", min_value=in_years_co, max_value=40, value=max(in_years_co, 4)
        )

    with col_in3:
        in_dist = st.slider("Jarak dari Rumah (DistanceFromHome)", min_value=1, max_value=29, value=12)
        in_job_sat = st.slider("Job Satisfaction (1=Rendah, 4=Tinggi)", min_value=1, max_value=4, value=2)
        in_env_sat = st.slider("Environment Satisfaction (1=Rendah, 4=Tinggi)", min_value=1, max_value=4, value=2)
        in_wlb = st.slider("Work-Life Balance (1=Buruk, 4=Sangat Baik)", min_value=1, max_value=4, value=2)

    input_df = pd.DataFrame(
        [
            {
                "Department": in_dept,
                "JobRole": in_role,
                "OverTime": in_overtime,
                "MaritalStatus": in_marital,
                "BusinessTravel": in_travel,
                "Age": in_age,
                "MonthlyIncome": in_income,
                "YearsAtCompany": in_years_co,
                "TotalWorkingYears": in_total_work,
                "DistanceFromHome": in_dist,
                "JobSatisfaction": in_job_sat,
                "EnvironmentSatisfaction": in_env_sat,
                "WorkLifeBalance": in_wlb,
            }
        ]
    )

    pred_prob = float(model.predict_proba(input_df)[0][1])
    pred_pct = pred_prob * 100
    is_high_risk = pred_prob >= THRESHOLD

    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilitas Resign", f"{pred_pct:.1f}%")
    m2.metric("Ambang Batas Intervensi HR", f"{THRESHOLD * 100:.0f}%")
    if not is_high_risk:
        m3.markdown(
            f"""
            <div class="status-card safe">
                <div class="status-label">Status Risiko Retensi</div>
                <div class="status-value-row">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t['safe']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>
                    </svg>
                    <span class="status-value-safe">RISIKO RENDAH</span>
                </div>
                <div class="status-hint">Profil karyawan berada di zona retensi aman</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        m3.markdown(
            f"""
            <div class="status-card risk">
                <div class="status-label">Status Risiko Retensi</div>
                <div class="status-value-row">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t['risk']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
                    </svg>
                    <span class="status-value-risk">RISIKO TINGGI</span>
                </div>
                <div class="status-hint">Evaluasi lembur, kompensasi, atau sesi 1-on-1</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    income_grid = np.arange(1500, 15500, 500)
    sim_rows = pd.DataFrame(
        [
            {
                "Department": in_dept,
                "JobRole": in_role,
                "OverTime": in_overtime,
                "MaritalStatus": in_marital,
                "BusinessTravel": in_travel,
                "Age": in_age,
                "MonthlyIncome": int(inc),
                "YearsAtCompany": in_years_co,
                "TotalWorkingYears": in_total_work,
                "DistanceFromHome": in_dist,
                "JobSatisfaction": in_job_sat,
                "EnvironmentSatisfaction": in_env_sat,
                "WorkLifeBalance": in_wlb,
            }
            for inc in income_grid
        ]
    )
    sim_probs = model.predict_proba(sim_rows)[:, 1] * 100

    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Scatter(
            x=income_grid,
            y=sim_probs,
            name="Kurva Risiko Resign",
            mode="lines+markers",
            line=dict(color=t["accent"], width=3),
            marker=dict(size=7, color=[t["risk"] if p >= THRESHOLD * 100 else t["safe"] for p in sim_probs]),
            hovertemplate="<b>Gaji $%{x:,.0f}/bln</b><br>Probabilitas Resign: %{y:.1f}%<extra></extra>",
        )
    )
    fig_sim.add_trace(
        go.Scatter(
            x=[in_income],
            y=[pred_pct],
            name="Profil Saat Ini",
            mode="markers",
            marker=dict(
                size=14,
                symbol="diamond",
                color=t["risk"] if is_high_risk else t["safe"],
                line=dict(width=2, color=t["text"]),
            ),
            hovertemplate="<b>Profil Saat Ini ($%{x:,.0f})</b><br>Probabilitas Resign: %{y:.1f}%<extra></extra>",
        )
    )
    fig_sim.add_hline(
        y=THRESHOLD * 100,
        line_dash="dash",
        line_color=t["risk"],
        line_width=1.6,
        annotation_text=f"Ambang Risiko ({THRESHOLD * 100:.0f}%)",
        annotation_font=dict(color=t["risk"], size=11, family=FONT_STACK),
        annotation_bgcolor=t["surface"],
        annotation_bordercolor=t["risk"],
    )
    fig_sim.add_vline(x=in_income, line_dash="dot", line_color=t["muted"], line_width=1.3)
    style_fig(
        fig_sim,
        t,
        title=f"Kurva Sensitivitas Gaji Bulanan — {in_role}",
        subtitle=f"Simulasi perubahan probabilitas resign (OverTime: {in_overtime}, Masa Kerja: {in_years_co} thn)",
        height=400,
    )
    fig_sim.update_xaxes(title_text="Gaji Bulanan ($)", tickprefix="$", separatethousands=True)
    fig_sim.update_yaxes(title_text="Probabilitas Resign (%)", ticksuffix="%", range=[0, 100])
    st.plotly_chart(fig_sim, use_container_width=True)

# ==================== TAB 4: DATA & CARA REPLIKASI ====================
with tab4:
    st.subheader("Data Karyawan Terfilter")
    st.write(f"Menampilkan **{len(filtered_df):,}** baris data karyawan (maks. 500 baris pada pratinjau tabel).")
    st.dataframe(filtered_df.head(500), use_container_width=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="hr_attrition_filtered.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    st.divider()
    st.subheader("Tech Stack & Arsitektur yang Digunakan")
    st.markdown(
        """
        <div class="stack-grid">
            <div class="stack-card">
                <div class="stack-cat">Data Source</div>
                <div class="stack-name">Kaggle &amp; KaggleHub</div>
                <div class="stack-desc">Dataset publik IBM HR Analytics Employee Attrition &amp; Performance (1.470 karyawan, 35 kolom).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Compute &amp; Notebook</div>
                <div class="stack-name">Google Colab (Python 3)</div>
                <div class="stack-desc">Eksplorasi data (EDA), benchmark 4 model klasifikasi, dan orkestrasi repo GitHub.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Data Processing</div>
                <div class="stack-name">Pandas &amp; NumPy</div>
                <div class="stack-desc">Data cleaning, encoding target attrition, pengelompokan masa kerja, dan agregasi KPI SDM.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Machine Learning</div>
                <div class="stack-name">Scikit-Learn &amp; Joblib</div>
                <div class="stack-desc">Benchmark 4 model (LR, RF, GB, ET) + 5-Fold CV dan penyimpanan model terpilih (~680 KB).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Visualization</div>
                <div class="stack-name">Plotly Graph Objects</div>
                <div class="stack-desc">Grafik interaktif kontras tinggi dengan hierarki judul, label langsung, zona risiko, dan tema adaptif.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Web App &amp; UI</div>
                <div class="stack-name">Streamlit + Custom CSS</div>
                <div class="stack-desc">Dark/Light Mode kontras tinggi, Plus Jakarta Sans &amp; Helvetica, Material Symbols &amp; SVG.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Version Control &amp; Security</div>
                <div class="stack-name">Git, GitHub &amp; Colab Secrets</div>
                <div class="stack-desc">Push aman via HTTP header sementara tanpa menyimpan token di .git/config.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Hosting &amp; Docs</div>
                <div class="stack-name">Streamlit Cloud &amp; ReportLab</div>
                <div class="stack-desc">Auto-deploy otomatis setiap git push + panduan replikasi PDF lengkap tanpa AI.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Cara Menduplikasi Project Ini di Google Colab (Ramah Pemula)")
    st.markdown(
        f"""
        <div class="insight-card">
        <p style="margin-top:0;"><b>Opsi Cepat — Gunakan Notebook Siap Pakai (<code>{NOTEBOOK_NAME}</code>):</b></p>
        <ol style="margin:0 0 12px 0; padding-left:18px; line-height:1.7;">
            <li>Klik tombol <b>Buka Notebook di Google Colab</b> di bawah, lalu pilih <i>File &rarr; Save a copy in Drive</i>.</li>
            <li>Buat repo kosong &amp; Personal Access Token di GitHub, lalu simpan di <b>Colab Secrets</b> dengan nama <code>GITHUB_TOKEN</code> (aktifkan toggle <i>Notebook access</i>).</li>
            <li>Ubah variabel <code>USERNAME</code> dan <code>REPO</code> pada Cell pertama &amp; Cell terakhir ke akun GitHub kamu sendiri.</li>
            <li>Jalankan semua cell secara berurutan (<i>Runtime &rarr; Run all</i>), lalu hubungkan repo kamu ke <a href="https://share.streamlit.io" target="_blank">share.streamlit.io</a>.</li>
        </ol>
        <p style="margin:0;"><b>Atau Bangun dari Nol:</b> Ikuti urutan kode di Tab 1–3 (Download Kaggle &rarr; EDA &rarr; Benchmark &amp; Pilih Model &rarr; <code>%%writefile app.py</code>) serta panduan lengkap tanpa AI di file <b>PDF Panduan Replikasi</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Lihat Kode: Push Aman dari Google Colab ke GitHub", icon=":material/terminal:"):
        st.code(
            '''import base64, subprocess
from google.colab import userdata

USERNAME = "iiijul"
REPO = "analisissdmjul"
CLEAN_URL = f"https://github.com/{USERNAME}/{REPO}.git"

# Pastikan remote origin bersih (tanpa token di .git/config)
subprocess.run(["git", "remote", "set-url", "origin", CLEAN_URL], check=True)
subprocess.run(["git", "config", "--global", "user.name", USERNAME], check=True)
subprocess.run(["git", "config", "--global", "user.email", f"{USERNAME}@users.noreply.github.com"], check=True)

subprocess.run(["git", "add", "-A"], check=True)
if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode != 0:
    subprocess.run(["git", "commit", "-m", "Update IBM HR Analytics multi-model & high-contrast theme"], check=True)
subprocess.run(["git", "branch", "-M", "main"], check=True)

# Kirim token sementara lewat HTTP header (tidak tersimpan di disk/log)
token = userdata.get("GITHUB_TOKEN")
auth_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
subprocess.run(
    ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {auth_b64}", "push", "-u", "origin", "main"],
    check=True,
)
del token, auth_b64''',
            language="python",
        )

    colab_url = f"https://colab.research.google.com/github/iiijul/analisissdmjul/blob/main/{NOTEBOOK_NAME}"
    btn_c1, btn_c2, btn_c3 = st.columns(3)
    btn_c1.link_button("Buka Notebook di Google Colab", colab_url, icon=":material/rocket_launch:", use_container_width=True)
    btn_c2.link_button(
        "Unduh Panduan Replikasi (PDF)",
        f"{REPO_URL}/blob/main/Panduan_Replikasi_Project.pdf",
        icon=":material/picture_as_pdf:",
        use_container_width=True,
    )
    btn_c3.link_button("Source Code di GitHub", REPO_URL, icon=":material/code:", use_container_width=True)
