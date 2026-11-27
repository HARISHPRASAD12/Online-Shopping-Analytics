import html
import io
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing


st.set_page_config(
    page_title="Online Shopping Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    :root {
        --ink: #172033;
        --muted: #64748B;
        --indigo: #6366F1;
        --violet: #8B5CF6;
        --teal: #14B8A6;
        --amber: #F59E0B;
        --pink: #EC4899;
        --panel: rgba(255, 255, 255, 0.88);
        --panel-border: rgba(226, 232, 240, 0.9);
    }
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 86% 6%, rgba(99, 102, 241, .14), transparent 24rem),
            radial-gradient(circle at 12% 34%, rgba(20, 184, 166, .11), transparent 22rem),
            radial-gradient(circle at 72% 82%, rgba(139, 92, 246, .09), transparent 26rem),
            radial-gradient(rgba(99, 102, 241, .055) 1px, transparent 1px),
            linear-gradient(135deg, #F6F8FD 0%, #F1F5FC 55%, #F4FAF9 100%);
        background-size: 140% 140%, 140% 140%, 140% 140%, 24px 24px, 100% 100%;
        animation: auroraShift 18s ease-in-out infinite alternate;
        color: var(--ink);
    }
    .block-container { max-width: 1450px; padding-top: 1.35rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,.97) 0%, rgba(246,248,254,.96) 100%);
        backdrop-filter: blur(14px);
        border-right: 1px solid #E4E9F4;
        box-shadow: 10px 0 34px rgba(42, 58, 91, .035);
    }
    [data-testid="stSidebar"] * { color: #263247; }
    [data-testid="stSidebar"] [data-testid="stRadio"] {
        background: linear-gradient(180deg, #F4F7FD 0%, #EEF2FB 100%);
        border: 1px solid #E5EBF7;
        border-radius: 14px;
        padding: 8px;
        box-shadow: inset 0 1px 2px rgba(30, 41, 59, .03);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 5px 8px;
        transition: background .2s ease, transform .2s ease, box-shadow .2s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(238, 242, 255, .95);
        transform: translateX(3px);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(100deg, #EEF2FF 0%, #FFFFFF 100%);
        box-shadow: inset 3.5px 0 #6366F1, 0 5px 14px rgba(79, 70, 229, .10);
        font-weight: 600;
    }
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 14px;
        border: 1.5px dashed #CBD5E1;
        background: rgba(248, 250, 255, .8);
        transition: border-color .22s ease, box-shadow .22s ease, transform .22s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #6366F1;
        box-shadow: 0 8px 22px rgba(99, 102, 241, .10);
        transform: translateY(-1px);
    }
    h1, h2, h3 { color: var(--ink) !important; font-weight: 750 !important; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMain"] h2, [data-testid="stMain"] h3 {
        position: relative;
        padding-bottom: 10px;
        margin-bottom: 14px;
    }
    [data-testid="stMain"] h2::after, [data-testid="stMain"] h3::after {
        content: ""; position: absolute; left: 0; bottom: 0;
        width: 48px; height: 3px; border-radius: 99px;
        background: linear-gradient(90deg, #6366F1, #8B5CF6, #14B8A6);
        box-shadow: 0 2px 10px rgba(99, 102, 241, .28);
    }
    .hero {
        position: relative;
        overflow: hidden;
        isolation: isolate;
        backdrop-filter: blur(16px);
        background:
            radial-gradient(circle at 90% 18%, rgba(139, 92, 246, .22), transparent 14rem),
            radial-gradient(circle at 18% 92%, rgba(20, 184, 166, .16), transparent 14rem),
            linear-gradient(118deg, rgba(255,255,255,.94) 0%, rgba(242,244,255,.92) 55%, rgba(235,253,250,.92) 100%);
        padding: 26px 32px;
        border: 1px solid rgba(208, 217, 248, .85);
        border-radius: 24px;
        margin-bottom: 22px;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .95),
            0 18px 44px rgba(64, 78, 140, .095);
        animation: heroReveal .65s cubic-bezier(.22,1,.36,1);
        transition: transform .28s ease, box-shadow .28s ease;
    }
    .hero:hover {
        transform: translateY(-2px);
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, .95),
            0 22px 52px rgba(79, 70, 229, .13);
    }
    .hero::before {
        content: ""; position: absolute; z-index: -1;
        top: -80%; left: -45%; width: 32%; height: 260%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,.72), transparent);
        transform: rotate(22deg);
        animation: heroShimmer 7.5s ease-in-out 1s infinite;
        pointer-events: none;
    }
    .hero::after {
        content: "";
        position: absolute; width: 230px; height: 230px;
        right: -85px; bottom: -145px; border-radius: 50%;
        border: 24px solid rgba(99, 102, 241, .07);
        animation: orbFloat 7s ease-in-out infinite;
        pointer-events: none;
    }
    .hero-orb {
        position: absolute; z-index: -1;
        right: 110px; top: -70px; width: 140px; height: 140px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(20, 184, 166, .16) 0%, transparent 70%);
        animation: orbFloat 9s ease-in-out 1.5s infinite reverse;
        pointer-events: none;
    }
    .hero h1 {
        margin: 0; font-size: 31px; letter-spacing: -0.02em;
        background: linear-gradient(120deg, #172033 18%, #4F46E5 62%, #0D9488 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p { margin: 7px 0 0; color: var(--muted); font-size: 14.5px; }
    .hero-row { display: flex; align-items: center; justify-content: space-between; gap: 20px; }
    .live-badge {
        position: relative; z-index: 1;
        display: inline-flex; align-items: center; gap: 8px;
        padding: 8px 14px; border: 1px solid #D5D9FC; border-radius: 999px;
        background: rgba(255,255,255,.88); color: #4338CA;
        font-size: 12px; font-weight: 700;
        box-shadow: 0 6px 16px rgba(99, 102, 241, .10);
        white-space: nowrap;
    }
    .live-badge::before {
        content: ""; width: 8px; height: 8px; border-radius: 50%;
        background: #22C55E; box-shadow: 0 0 0 rgba(34,197,94,.55);
        animation: pulseDot 1.8s infinite;
    }
    .hero-pills {
        display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px;
    }
    .hero-pill {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 5px 11px; border-radius: 999px;
        background: rgba(255, 255, 255, .74);
        border: 1px solid rgba(215, 223, 244, .9);
        color: #334155; font-size: 12px; font-weight: 600;
        backdrop-filter: blur(8px);
        transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
    }
    .hero-pill:hover {
        transform: translateY(-1px);
        border-color: #A5B4FC;
        box-shadow: 0 4px 12px rgba(99, 102, 241, .10);
    }
    [data-testid="stMetric"] {
        position: relative; overflow: hidden;
        backdrop-filter: blur(12px);
        background: linear-gradient(180deg, rgba(255,255,255,.95) 0%, rgba(249,250,255,.90) 100%);
        border: 1px solid var(--panel-border); border-radius: 18px;
        padding: 17px 19px;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.9), 0 10px 26px rgba(25, 45, 80, .05);
        transition: transform .24s cubic-bezier(.22,1,.36,1), box-shadow .24s ease, border-color .24s ease;
        animation: cardReveal .55s cubic-bezier(.22,1,.36,1) both;
    }
    [data-testid="stMetric"]::before {
        content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3.5px;
        background: linear-gradient(90deg, #6366F1, #818CF8);
        opacity: .95;
    }
    [data-testid="stMetric"]:nth-child(2)::before { background: linear-gradient(90deg, #8B5CF6, #C084FC); }
    [data-testid="stMetric"]:nth-child(3)::before { background: linear-gradient(90deg, #14B8A6, #2DD4BF); }
    [data-testid="stMetric"]:nth-child(4)::before { background: linear-gradient(90deg, #F59E0B, #FBBF24); }
    [data-testid="stMetric"]:nth-child(5)::before { background: linear-gradient(90deg, #EC4899, #F472B6); }
    [data-testid="stMetric"]:nth-child(1) { animation-delay: .04s; }
    [data-testid="stMetric"]:nth-child(2) { animation-delay: .10s; }
    [data-testid="stMetric"]:nth-child(3) { animation-delay: .16s; }
    [data-testid="stMetric"]:nth-child(4) { animation-delay: .22s; }
    [data-testid="stMetric"]:nth-child(5) { animation-delay: .28s; }
    [data-testid="stMetric"]:hover {
        transform: translateY(-6px) scale(1.012);
        border-color: #C7D2FE;
        box-shadow: 0 18px 38px rgba(79, 70, 229, .14);
    }
    [data-testid="stMetric"]:nth-child(2):hover { border-color: #DDD6FE; box-shadow: 0 18px 38px rgba(139, 92, 246, .14); }
    [data-testid="stMetric"]:nth-child(3):hover { border-color: #99F6E4; box-shadow: 0 18px 38px rgba(20, 184, 166, .14); }
    [data-testid="stMetric"]:nth-child(4):hover { border-color: #FDE68A; box-shadow: 0 18px 38px rgba(245, 158, 11, .14); }
    [data-testid="stMetric"]:nth-child(5):hover { border-color: #FBCFE8; box-shadow: 0 18px 38px rgba(236, 72, 153, .14); }
    [data-testid="stMetric"]::after {
        content: ""; position: absolute; right: -26px; bottom: -40px;
        width: 96px; height: 96px; border-radius: 50%;
        background: radial-gradient(circle, rgba(99,102,241,.11), rgba(139,92,246,.01));
        pointer-events: none;
        transition: transform .3s ease;
    }
    [data-testid="stMetric"]:hover::after { transform: scale(1.18); }
    [data-testid="stMetricLabel"] { color: #64748B; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #172033; font-weight: 800; letter-spacing: -0.02em; }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        backdrop-filter: blur(10px);
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 18px;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.85), 0 10px 28px rgba(25, 45, 80, .045);
        transition: box-shadow .26s ease, transform .26s ease, border-color .26s ease;
    }
    [data-testid="stPlotlyChart"] {
        padding: 10px;
        animation: chartReveal .72s cubic-bezier(.22,1,.36,1);
    }
    [data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {
        transform: translateY(-3px);
        border-color: #D2D9F8;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.9), 0 18px 40px rgba(79, 70, 229, .10);
    }
    .insight-card {
        display: flex; align-items: center; gap: 14px;
        background: linear-gradient(95deg, rgba(255,255,255,.96) 0%, rgba(245,247,255,.95) 100%);
        border: 1px solid #E6EBFC; border-left: 4px solid #6366F1; border-radius: 14px;
        padding: 14px 18px; margin-bottom: 12px;
        box-shadow: 0 6px 18px rgba(25, 45, 80, .04);
        transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
        animation: cardReveal .52s cubic-bezier(.22,1,.36,1) both;
    }
    .insight-card:nth-of-type(2) { animation-delay: .06s; border-left-color: #14B8A6; }
    .insight-card:nth-of-type(3) { animation-delay: .12s; border-left-color: #8B5CF6; }
    .insight-card:nth-of-type(4) { animation-delay: .18s; border-left-color: #F59E0B; }
    .insight-card:nth-of-type(5) { animation-delay: .24s; border-left-color: #EC4899; }
    .insight-card:hover {
        transform: translateX(6px);
        border-color: #C7D2FE;
        box-shadow: 0 12px 26px rgba(99, 102, 241, .12);
    }
    .insight-icon {
        flex-shrink: 0;
        width: 34px; height: 34px; border-radius: 10px;
        display: inline-flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #EEF2FF, #E0F2FE);
        font-size: 16px;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.9), 0 3px 8px rgba(99,102,241,.10);
    }
    .insight-text { color: #1E293B; font-size: 14px; line-height: 1.45; }
    .insight-text strong { color: #312E81; }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        position: relative; overflow: hidden;
        border-radius: 12px; font-weight: 700;
        border: 1px solid #D8DFF3;
        background: linear-gradient(180deg, #FFFFFF 0%, #F7F9FF 100%);
        transition: all .22s cubic-bezier(.22,1,.36,1);
        box-shadow: 0 5px 14px rgba(44, 55, 90, .05);
    }
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
        border-color: #818CF8; color: #4338CA;
        background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 100%);
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(99, 102, 241, .16);
    }
    .stButton > button:active, [data-testid="stDownloadButton"] > button:active {
        transform: translateY(0) scale(.985);
    }
    .stSlider [data-baseweb="slider"] { padding-top: 4px; }
    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
    [data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within,
    [data-testid="stDateInput"] input:focus,
    [data-testid="stNumberInput"] input:focus {
        border-color: #818CF8 !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,.16) !important;
    }
    .footer-pill {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 8px 18px; border-radius: 999px;
        background: rgba(255, 255, 255, .78);
        border: 1px solid #E2E8F0;
        color: #64748B; font-size: 12.5px; font-weight: 500;
        backdrop-filter: blur(8px);
        box-shadow: 0 4px 14px rgba(25, 45, 80, .03);
    }
    @keyframes auroraShift { 0% { background-position: 0% 0%, 100% 40%, 50% 100%, 0 0, 0 0; } 100% { background-position: 18% 12%, 82% 28%, 35% 85%, 0 0, 0 0; } }
    @keyframes heroReveal { from { opacity: 0; transform: translateY(-12px) scale(.985); } to { opacity: 1; transform: none; } }
    @keyframes cardReveal { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
    @keyframes chartReveal { from { opacity: 0; transform: translateY(10px) scale(.992); } to { opacity: 1; transform: none; } }
    @keyframes pulseDot { 0% { box-shadow: 0 0 0 0 rgba(34,197,94,.6); } 70% { box-shadow: 0 0 0 8px rgba(34,197,94,0); } 100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); } }
    @keyframes heroShimmer { 0%, 60% { left: -45%; opacity: 0; } 68% { opacity: .85; } 82%, 100% { left: 115%; opacity: 0; } }
    @keyframes orbFloat { 0%, 100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-12px) scale(1.04); } }
    @media (max-width: 700px) {
        .hero { padding: 22px 20px; }
        .hero h1 { font-size: 24px; }
        .hero-row { align-items: flex-start; flex-direction: column; gap: 14px; }
        .live-badge { font-size: 11px; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
    }
    footer, #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

COLUMN_ALIASES = {
    "invoice": "InvoiceNo",
    "invoice no": "InvoiceNo",
    "invoice number": "InvoiceNo",
    "invoiceno": "InvoiceNo",
    "stock code": "StockCode",
    "stockcode": "StockCode",
    "product": "Description",
    "product description": "Description",
    "description": "Description",
    "quantity": "Quantity",
    "invoice date": "InvoiceDate",
    "invoicedate": "InvoiceDate",
    "price": "UnitPrice",
    "unit price": "UnitPrice",
    "unitprice": "UnitPrice",
    "unitprice_inr": "UnitPrice",
    "revenue_inr": "Revenue",
    "customer id": "CustomerID",
    "customerid": "CustomerID",
    "country": "Country",
}


DEFAULT_INR_PER_GBP = 126.432  # Bank of England XUDLBK97, 21 October 2026


IDENTIFIER_COLUMNS = {"InvoiceNo", "StockCode", "CustomerID"}


def canonical_column(column):
    return COLUMN_ALIASES.get(" ".join(str(column).strip().lower().split()))


def read_csv(source):
    header = pd.read_csv(source, nrows=0)
    if hasattr(source, "seek"):
        source.seek(0)
    identifier_types = {
        column: "string"
        for column in header.columns
        if canonical_column(column) in IDENTIFIER_COLUMNS
    }
    return pd.read_csv(source, dtype=identifier_types, low_memory=False)


def parse_dataset(file_bytes, file_name):
    buffer = io.BytesIO(file_bytes)
    if file_name.lower().endswith((".xlsx", ".xls")):
        data = pd.read_excel(buffer)
    else:
        data = read_csv(buffer)
    return normalize_columns(data)


@st.cache_data(show_spinner=False)
def read_uploaded_dataset(file_bytes, file_name):
    return prepare_dataset(parse_dataset(file_bytes, file_name))


@st.cache_data(show_spinner=False)
def read_local_dataset(file_path, modified_time_ns, file_size):
    if file_path.lower().endswith((".xlsx", ".xls")):
        raw_data = pd.read_excel(file_path)
    else:
        raw_data = read_csv(file_path)
    return prepare_dataset(normalize_columns(raw_data))


def normalize_columns(data):
    rename = {}
    for column in data.columns:
        canonical = canonical_column(column)
        if canonical:
            rename[column] = canonical
    data = data.rename(columns=rename)
    duplicates = data.columns[data.columns.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(
            "Multiple input columns resolve to the same name: "
            + ", ".join(str(column) for column in duplicates)
        )
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    return data


def prepare_dataset(raw):
    data = raw.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
    if pd.api.types.is_float_dtype(data["CustomerID"]):
        data["CustomerID"] = data["CustomerID"].astype("string").str.replace(
            r"\.0$", "", regex=True
        )
    for column in ("InvoiceNo", "StockCode", "Description", "Country", "CustomerID"):
        data[column] = data[column].astype("string").str.strip()
    data = data.drop_duplicates()

    cancelled = data["InvoiceNo"].str.startswith("C", na=False)
    cancelled_count = int(cancelled.sum())
    data = data.loc[~cancelled].dropna(
        subset=[
            "InvoiceNo",
            "Description",
            "InvoiceDate",
            "Quantity",
            "UnitPrice",
            "Country",
        ]
    )
    data = data.loc[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)].copy()

    data["Revenue"] = data["Quantity"] * data["UnitPrice"]
    data["Month_Label"] = data["InvoiceDate"].dt.strftime("%Y-%m")
    data["Day"] = data["InvoiceDate"].dt.day_name()
    data["Hour"] = data["InvoiceDate"].dt.hour
    return data, cancelled_count


def money(value, symbol="₹"):
    integer, decimals = f"{abs(value):.2f}".split(".")
    groups = [integer[-3:]]
    remaining = integer[:-3]
    while remaining:
        groups.append(remaining[-2:])
        remaining = remaining[:-2]
    sign = "-" if value < 0 else ""
    return f"{sign}{symbol}{','.join(reversed(groups))}.{decimals}"


def pdf_money(value):
    return money(value, symbol="INR ")


def number(value):
    return f"{value:,.0f}"


def style_chart(fig, height=370, hovermode="closest", spikes=True):
    fig.update_layout(
        template="plotly_white",
        height=height,
        hovermode=hovermode,
        margin=dict(l=15, r=18, t=48, b=16),
        font=dict(family="Inter", color="#475569", size=12),
        colorway=["#6366F1", "#14B8A6", "#F59E0B", "#EC4899", "#8B5CF6", "#0EA5E9"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,255,0.68)",
        transition=dict(duration=550, easing="cubic-in-out"),
        title_font=dict(size=17, color="#172033", family="Inter"),
        title_x=0.02,
        legend=dict(
            bgcolor="rgba(255,255,255,.88)",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font=dict(size=12),
        ),
        hoverlabel=dict(
            bgcolor="rgba(255,255,255,0.96)",
            font_size=13,
            font_family="Inter",
            font_color="#172033",
            bordercolor="#C7D2FE",
        ),
    )
    spike_cfg = (
        dict(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikedash="dot",
            spikecolor="#A5B4FC",
        )
        if spikes
        else dict(showspikes=False)
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        gridcolor="#EDF1F7",
        ticks="outside",
        tickcolor="#D9E0EC",
        **spike_cfg,
    )
    fig.update_yaxes(
        showgrid=True,
        zeroline=False,
        gridcolor="#EDF1F7",
        ticks="outside",
        tickcolor="#D9E0EC",
        **spike_cfg,
    )
    return fig


def polish_bars(fig, orientation="v", show_values=True, hide_scale=True):
    """Apply rounded corners, crisp spacing, and optional value callouts to bar charts."""
    trace_kwargs = dict(marker_cornerradius=8, marker_line_width=0)
    if show_values:
        trace_kwargs.update(
            texttemplate="%{x:,.2s}" if orientation == "h" else "%{y:,.2s}",
            textposition="outside",
            textfont=dict(size=11, color="#475569"),
            cliponaxis=False,
        )
    fig.update_traces(**trace_kwargs)
    if hide_scale:
        fig.update_coloraxes(showscale=False)
    return fig


def show_chart(fig, alt, height=370, hovermode="closest", spikes=True):
    st.plotly_chart(
        style_chart(fig, height, hovermode=hovermode, spikes=spikes),
        width="stretch",
        alt=alt,
        config={"displaylogo": False, "displayModeBar": "hover", "responsive": True},
    )


def compute_monthly_kpis(data):
    """Aggregate monthly KPI series for sparkline trends and month-over-month deltas."""
    monthly = (
        data.groupby("Month_Label")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
            Units=("Quantity", "sum"),
        )
        .sort_index()
    )
    monthly["AOV"] = np.where(monthly["Orders"] > 0, monthly["Revenue"] / monthly["Orders"], 0.0)
    return monthly


def metric_delta(series):
    """Compute a month-over-month percentage delta string or neutral 0 when flat."""
    prev = float(series.iloc[-2])
    curr = float(series.iloc[-1])
    if prev <= 0:
        return 0
    pct = (curr - prev) / prev * 100
    if abs(pct) < 0.05:
        return 0
    return f"{pct:+.1f}%"


def render_insight_cards(insights):
    """Render automated insights as styled cards with themed icons."""
    icon_map = {
        "Best-selling product": "🏆",
        "Leading market": "🌍",
        "Peak shopping hour": "⏰",
        "Busiest shopping day": "📅",
        "Average order value": "🧾",
    }
    for insight in insights:
        label, sep, detail = insight.partition(":")
        icon = icon_map.get(label, "💡")
        if sep:
            body = f"<strong>{html.escape(label)}:</strong> {html.escape(detail.strip())}"
        else:
            body = html.escape(insight)
        st.markdown(
            f'<div class="insight-card">'
            f'<span class="insight-icon">{icon}</span>'
            f'<span class="insight-text">{body}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )


def product_catalog(data):
    names = data.dropna(subset=["StockCode"]).drop_duplicates("StockCode")
    return names.set_index("StockCode")["Description"]


def summarize_products(data, catalog):
    summary = data.groupby("StockCode", as_index=False).agg(
        Units_Sold=("Quantity", "sum"),
        Revenue=("Revenue", "sum"),
        Orders=("InvoiceNo", "nunique"),
    )
    summary.insert(1, "Description", summary["StockCode"].map(catalog))
    return summary


def generate_insights(data, catalog, format_money=money):
    if data.empty:
        return ["No transactions match the selected filters."]

    insights = []
    total_revenue = data["Revenue"].sum()
    products = summarize_products(data, catalog).nlargest(1, "Units_Sold")
    if not products.empty:
        product = products.iloc[0]
        insights.append(
            f"Best-selling product: {product['Description']} [{product['StockCode']}] "
            f"({product['Units_Sold']:,.0f} units)."
        )

    country_revenue = data.groupby("Country")["Revenue"].sum()
    if not country_revenue.empty and total_revenue > 0:
        country = country_revenue.idxmax()
        share = country_revenue.max() / total_revenue * 100
        insights.append(f"Leading market: {country} contributes {share:.1f}% of revenue.")

    hourly_orders = data.groupby("Hour")["InvoiceNo"].nunique()
    if not hourly_orders.empty:
        hour = int(hourly_orders.idxmax())
        insights.append(f"Peak shopping hour: {hour:02d}:00–{(hour + 1) % 24:02d}:00.")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily_orders = data.groupby("Day")["InvoiceNo"].nunique().reindex(day_order).dropna()
    if not daily_orders.empty:
        insights.append(f"Busiest shopping day: {daily_orders.idxmax()}.")

    order_values = data.groupby("InvoiceNo")["Revenue"].sum()
    if not order_values.empty:
        insights.append(
            f"Average order value: {format_money(order_values.mean())} "
            f"across {order_values.size:,.0f} invoices."
        )
    return insights


def build_rfm(data):
    customer_data = data.dropna(subset=["CustomerID"])
    if customer_data.empty:
        return pd.DataFrame()

    snapshot_date = customer_data["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = customer_data.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda values: (snapshot_date - values.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    rfm = rfm.replace([np.inf, -np.inf], np.nan).dropna()
    if len(rfm) < 3:
        return pd.DataFrame()

    scaled = StandardScaler().fit_transform(
        np.log1p(rfm[["Recency", "Frequency", "Monetary"]])
    )
    model = KMeans(n_clusters=min(4, len(rfm)), random_state=42, n_init=10)
    rfm["Cluster"] = model.fit_predict(scaled)

    summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    value_score = (
        summary["Frequency"].rank(pct=True)
        + summary["Monetary"].rank(pct=True)
        - summary["Recency"].rank(pct=True)
    )
    ordered = value_score.sort_values(ascending=False).index.tolist()
    names = ["Champions", "Loyal Customers", "Potential Customers", "At Risk"]
    label_map = {cluster: names[index] for index, cluster in enumerate(ordered)}
    rfm["Segment"] = rfm["Cluster"].map(label_map)
    return rfm.reset_index()


def forecast_sales(data, start_date, end_date, periods=3):
    first_month = pd.Timestamp(start_date).to_period("M")
    last_month = pd.Timestamp(end_date).to_period("M")
    if start_date != first_month.start_time.date():
        first_month += 1
    if end_date != last_month.end_time.date():
        last_month -= 1

    months = pd.period_range(first_month, last_month, freq="M").to_timestamp()
    months = pd.DatetimeIndex(months, freq="MS")
    monthly = (
        data.set_index("InvoiceDate")["Revenue"]
        .resample("MS")
        .sum()
        .reindex(months, fill_value=0)
    )
    if len(monthly) < 6:
        return monthly, None, "Select at least six complete calendar months."
    if not monthly.gt(0).any():
        return monthly, None, "No sales match the filters within the complete months."

    if len(monthly) >= 24:
        model = ExponentialSmoothing(
            monthly,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        )
    else:
        model = ExponentialSmoothing(
            monthly,
            trend="add",
            initialization_method="estimated",
        )
    fitted = model.fit(optimized=True)
    predictions = fitted.forecast(periods)
    residual_std = float((monthly - fitted.fittedvalues).std())
    if not np.isfinite(residual_std):
        residual_std = 0.0
    forecast = pd.DataFrame(
        {
            "Date": predictions.index,
            "Forecast": np.maximum(0, predictions.to_numpy()),
            "Lower": np.maximum(0, predictions.to_numpy() - 1.96 * residual_std),
            "Upper": np.maximum(0, predictions.to_numpy() + 1.96 * residual_std),
        }
    )
    return monthly, forecast, None


def add_pdf_chart(monthly):
    if monthly.empty:
        return None
    chart = VerticalBarChart()
    chart.x = 42
    chart.y = 30
    chart.width = 410
    chart.height = 135
    chart.data = [tuple(float(value) for value in monthly.values)]
    chart.categoryAxis.categoryNames = [stamp.strftime("%b %y") for stamp in monthly.index]
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 35
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(float(monthly.max()) * 1.15, 1)
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = colors.HexColor("#6366F1")
    drawing = Drawing(480, 190)
    drawing.add(chart)
    return drawing


def create_pdf_report(data, insights, rfm, forecast, catalog, currency_note):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#3730A3"),
        fontSize=20,
        spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#4338CA"),
        spaceBefore=12,
        spaceAfter=7,
    )
    story = [
        Paragraph("Online Shopping Analytics Report", title_style),
        Paragraph(
            f"Generated on {date.today().strftime('%d %B %Y')}",
            ParagraphStyle("ReportDate", parent=styles["BodyText"], alignment=TA_CENTER),
        ),
        Spacer(1, 14),
    ]

    revenue = float(data["Revenue"].sum())
    orders = int(data["InvoiceNo"].nunique())
    summary = [
        ["Metric", "Value"],
        ["Total Revenue", pdf_money(revenue)],
        ["Total Orders", number(orders)],
        ["Unique Customers", number(data["CustomerID"].nunique())],
        ["Units Sold", number(data["Quantity"].sum())],
        ["Average Order Value", pdf_money(revenue / orders if orders else 0)],
    ]
    story.extend(
        [
            Paragraph("Executive Summary", heading_style),
            Table(
                summary,
                colWidths=[8.5 * cm, 8.5 * cm],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#312E81")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3F0")),
                        ("PADDING", (0, 0), (-1, -1), 7),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                ),
            ),
        ]
    )

    monthly = data.set_index("InvoiceDate")["Revenue"].resample("MS").sum()
    chart = add_pdf_chart(monthly)
    if chart is not None:
        story.extend([Paragraph("Monthly Revenue (INR)", heading_style), chart])

    story.append(Paragraph("Automated Business Insights", heading_style))
    for insight in insights:
        story.append(Paragraph(html.escape(insight), styles["BodyText"]))
        story.append(Spacer(1, 5))

    top_products = summarize_products(data, catalog).nlargest(10, "Units_Sold")
    product_rows = [["Product", "Stock code", "Units sold"]]
    product_rows.extend(
        [
            Paragraph(html.escape(str(row.Description)), styles["BodyText"]),
            str(row.StockCode),
            number(row.Units_Sold),
        ]
        for row in top_products.itertuples(index=False)
    )
    story.extend(
        [
            Paragraph("Top Products", heading_style),
            Table(
                product_rows,
                colWidths=[11 * cm, 3 * cm, 3 * cm],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3F0")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                ),
            ),
        ]
    )

    if rfm is not None and not rfm.empty:
        segment_counts = rfm["Segment"].value_counts()
        rows = [["Customer Segment", "Customers"]]
        rows.extend([[html.escape(str(segment)), number(count)] for segment, count in segment_counts.items()])
        story.extend(
            [
                Paragraph("Customer Segmentation", heading_style),
                Table(
                    rows,
                    colWidths=[8.5 * cm, 8.5 * cm],
                    style=TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3F0")),
                            ("PADDING", (0, 0), (-1, -1), 6),
                        ]
                    ),
                ),
            ]
        )

    if forecast is not None and not forecast.empty:
        rows = [["Month", "Forecast Revenue", "Approx. Range"]]
        for _, row in forecast.iterrows():
            rows.append(
                [
                    row["Date"].strftime("%b %Y"),
                    pdf_money(row["Forecast"]),
                    f"{pdf_money(row['Lower'])} – {pdf_money(row['Upper'])}",
                ]
            )
        story.extend(
            [
                Paragraph("Revenue Forecast", heading_style),
                Table(
                    rows,
                    colWidths=[4.5 * cm, 6 * cm, 6.5 * cm],
                    style=TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3F0")),
                            ("PADDING", (0, 0), (-1, -1), 6),
                        ]
                    ),
                ),
            ]
        )

    story.extend(
        [
            Spacer(1, 14),
            Paragraph(
                html.escape(currency_note) + " "
                "Revenue is Quantity × UnitPrice for positive sales transactions. "
                "Cancelled invoices and non-positive sales lines are excluded. "
                "Forecasts use complete calendar months. Forecast intervals are approximate estimates.",
                ParagraphStyle(
                    "ReportNote",
                    parent=styles["BodyText"],
                    fontSize=8,
                    textColor=colors.grey,
                ),
            ),
        ]
    )
    doc.build(story)
    buffer.seek(0)
    return buffer


def load_source():
    uploaded_file = st.sidebar.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls"],
    )
    if uploaded_file is not None:
        return "upload", uploaded_file.getvalue(), uploaded_file.name

    default_path = str(Path(__file__).resolve().parent / "data" / "cleaned_online_retail.csv")
    if os.path.exists(default_path):
        return "local", default_path, os.path.basename(default_path)
    return None, None, None


with st.sidebar:
    st.markdown("## 🛍️ Shopping Analytics")
    st.caption("Retail business intelligence dashboard")
    source_type, source_data, file_name = load_source()

if source_type is None:
    st.title("🛍️ Online Shopping Analytics")
    st.info("Upload a CSV or Excel dataset from the sidebar, or add one to the data folder.")
    st.stop()

try:
    if source_type == "upload":
        data, cancelled_count = read_uploaded_dataset(source_data, file_name)
    else:
        file_stat = os.stat(source_data)
        data, cancelled_count = read_local_dataset(
            source_data,
            file_stat.st_mtime_ns,
            file_stat.st_size,
        )
except (ValueError, OSError, pd.errors.ParserError, ImportError) as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

if data.empty:
    st.error("No valid sales transactions were found in this dataset.")
    st.stop()

active_section = st.sidebar.radio(
    "Dashboard section",
    [
        "📊 Overview",
        "💰 Sales Analytics",
        "📦 Product Analysis",
        "👥 Customer Insights",
        "⏰ Shopping Time",
        "🔮 Forecasting",
        "📄 Reports",
    ],
)

with st.sidebar:
    st.divider()
    st.subheader("Currency")
    source_currency = "GBP"
    if source_type == "upload":
        source_currency = st.selectbox("Uploaded prices are in", ["GBP", "INR"])
    inr_per_unit = 1.0
    if source_currency == "GBP":
        inr_per_unit = st.number_input(
            "INR per GBP",
            min_value=0.0001,
            value=DEFAULT_INR_PER_GBP,
            format="%.4f",
            help="The default is the Bank of England reference rate for 21 October 2026.",
        )
    st.divider()
    st.subheader("🔎 Dashboard Filters")
    min_date = data["InvoiceDate"].min().date()
    max_date = data["InvoiceDate"].max().date()
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    countries = sorted(data["Country"].dropna().unique().tolist())
    selected_countries = st.multiselect("Countries", countries, default=countries)
    catalog = product_catalog(data)
    product_labels = {code: f"{name} [{code}]" for code, name in catalog.items()}
    selected_products = st.multiselect(
        "Products",
        options=sorted(product_labels, key=lambda code: product_labels[code].casefold()),
        format_func=product_labels.__getitem__,
        placeholder="All products",
        help="Search by product name or stock code.",
    )
    st.divider()
    st.caption(f"Source: {file_name}\n\nValid sales rows: {len(data):,}")
    st.caption(f"Cancelled sales lines excluded: {cancelled_count:,}")

end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
filtered = data.loc[
    data["InvoiceDate"].ge(pd.Timestamp(start_date))
    & data["InvoiceDate"].lt(end_exclusive)
]
if selected_countries:
    filtered = filtered.loc[filtered["Country"].isin(selected_countries)]
else:
    filtered = filtered.iloc[0:0]
if selected_products:
    filtered = filtered.loc[filtered["StockCode"].isin(selected_products)]

currency_badge = (
    f"1 GBP = {inr_per_unit:g} INR" if source_currency == "GBP" else "Currency: INR"
)
st.markdown(
    f"""
    <div class="hero">
        <span class="hero-orb"></span>
        <div class="hero-row">
            <div>
                <h1>🛍️ Online Shopping Analytics</h1>
                <p>Explore sales performance, product demand, customer patterns and future revenue.</p>
            </div>
            <span class="live-badge">Live filtered view</span>
        </div>
        <div class="hero-pills">
            <span class="hero-pill">📅 {start_date:%d %b %Y} – {end_date:%d %b %Y}</span>
            <span class="hero-pill">🌍 {len(selected_countries):,} countries</span>
            <span class="hero-pill">🧾 {len(filtered):,} sales lines</span>
            <span class="hero-pill">💱 {html.escape(currency_badge)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No transactions match the selected filters. Change your filters.")
    st.stop()

if source_currency == "GBP":
    filtered = filtered.assign(
        UnitPrice=filtered["UnitPrice"] * inr_per_unit,
        Revenue=filtered["Revenue"] * inr_per_unit,
    )
    currency_note = f"Amounts in INR at {inr_per_unit:g} INR per GBP, applied across all dates."
else:
    currency_note = "Amounts in INR, as provided in the upload."

total_revenue = float(filtered["Revenue"].sum())
total_orders = int(filtered["InvoiceNo"].nunique())
total_customers = int(filtered["CustomerID"].nunique())
total_units = float(filtered["Quantity"].sum())
average_order = (
    filtered.groupby("InvoiceNo")["Revenue"].sum().mean() if total_orders else 0
)
monthly_kpis = compute_monthly_kpis(filtered)
has_kpi_trend = len(monthly_kpis) >= 2

st.caption(currency_note)
st.subheader("Business Overview")
with st.container(horizontal=True):
    kpi_specs = [
        ("Total Revenue", money(total_revenue), ":material/payments:", "Revenue"),
        ("Total Orders", number(total_orders), ":material/shopping_bag:", "Orders"),
        ("Customers", number(total_customers), ":material/group:", "Customers"),
        ("Units Sold", number(total_units), ":material/inventory_2:", "Units"),
        ("Average Order", money(average_order), ":material/receipt_long:", "AOV"),
    ]
    for label, value, icon, column in kpi_specs:
        if has_kpi_trend:
            series = monthly_kpis[column]
            st.metric(
                label,
                value,
                delta=metric_delta(series),
                delta_description="last month",
                icon=icon,
                border=True,
                chart_data=series.tolist(),
                chart_type="area",
            )
        else:
            st.metric(label, value, icon=icon, border=True)


if active_section == "📊 Overview":
    st.subheader("Revenue Performance")
    monthly = (
        filtered.groupby("Month_Label", as_index=False)["Revenue"]
        .sum()
        .sort_values("Month_Label")
    )
    fig = px.area(
        monthly,
        x="Month_Label",
        y="Revenue",
        markers=True,
        title="Monthly Revenue Trend",
        labels={"Month_Label": "Month", "Revenue": "Revenue (₹)"},
    )
    fig.update_traces(
        line=dict(color="#6366F1", width=3.5, shape="spline", smoothing=0.65),
        fillgradient=dict(
            type="vertical",
            colorscale=[
                (0.0, "rgba(99,102,241,0.02)"),
                (0.55, "rgba(99,102,241,0.16)"),
                (1.0, "rgba(99,102,241,0.34)"),
            ],
        ),
        marker=dict(size=8, color="#6366F1", line=dict(width=2, color="white")),
    )
    show_chart(fig, "Revenue by month over the selected period", 400, hovermode="x unified")

    left, right = st.columns(2)
    with left:
        country_revenue = (
            filtered.groupby("Country", as_index=False)["Revenue"]
            .sum()
            .nlargest(10, "Revenue")
        )
        fig = px.bar(
            country_revenue,
            x="Revenue",
            y="Country",
            orientation="h",
            title="Top Countries by Revenue",
            labels={"Revenue": "Revenue (₹)"},
            color="Revenue",
            color_continuous_scale="Purples",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        polish_bars(fig, orientation="h")
        show_chart(fig, "Top countries ranked by selected revenue")
    with right:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily = (
            filtered.groupby("Day", as_index=False)["Revenue"]
            .sum()
            .set_index("Day")
            .reindex(day_order, fill_value=0)
            .reset_index()
        )
        fig = px.bar(
            daily,
            x="Day",
            y="Revenue",
            title="Revenue by Day of Week",
            labels={"Revenue": "Revenue (₹)"},
            color="Revenue",
            color_continuous_scale="Teal",
        )
        polish_bars(fig, orientation="v")
        show_chart(fig, "Revenue for each day of the week")

    st.subheader("Automated Business Insights")
    render_insight_cards(generate_insights(filtered, catalog))

elif active_section == "💰 Sales Analytics":
    st.subheader("Sales Analytics")
    monthly_sales = (
        filtered.groupby("Month_Label")
        .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"))
        .reset_index()
        .sort_values("Month_Label")
    )
    left, right = st.columns(2)
    with left:
        fig = px.line(
            monthly_sales,
            x="Month_Label",
            y="Revenue",
            markers=True,
            title="Monthly Revenue",
            labels={"Revenue": "Revenue (₹)", "Month_Label": "Month"},
            color_discrete_sequence=["#6366F1"],
        )
        fig.update_traces(
            line=dict(color="#6366F1", width=3.5, shape="spline", smoothing=0.65),
            fill="tozeroy",
            fillgradient=dict(
                type="vertical",
                colorscale=[
                    (0.0, "rgba(99,102,241,0.01)"),
                    (1.0, "rgba(99,102,241,0.20)"),
                ],
            ),
            marker=dict(size=8, color="#6366F1", line=dict(width=2, color="white")),
        )
        show_chart(fig, "Monthly revenue trend", hovermode="x unified")
    with right:
        fig = px.bar(
            monthly_sales,
            x="Month_Label",
            y="Orders",
            title="Monthly Orders",
            labels={"Month_Label": "Month"},
            color="Orders",
            color_continuous_scale="Blues",
        )
        polish_bars(fig, orientation="v")
        show_chart(fig, "Number of orders by month")

    st.subheader("Animated Cumulative Revenue")
    if len(monthly_sales) > 1:
        animation = monthly_sales.copy()
        animation["Progress"] = np.arange(1, len(animation) + 1)
        animation["Cumulative_Revenue"] = animation["Revenue"].cumsum()
        max_cum = max(1.0, float(animation["Cumulative_Revenue"].max()))
        fig = px.bar(
            animation,
            x="Month_Label",
            y="Cumulative_Revenue",
            color="Cumulative_Revenue",
            color_continuous_scale="Purp",
            range_color=[0, max_cum],
            animation_frame="Progress",
            range_y=[0, max_cum * 1.15],
            title="Cumulative Revenue Progression",
            labels={
                "Month_Label": "Month",
                "Cumulative_Revenue": "Cumulative Revenue (₹)",
                "Progress": "Progress",
            },
        )
        polish_bars(fig, orientation="v", show_values=False)
        show_chart(fig, "Cumulative revenue progression by month", 430)
    else:
        st.info("Select a wider date range to animate multiple months.")

    country_table = (
        filtered.groupby("Country")
        .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"), Units=("Quantity", "sum"))
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    st.subheader("Revenue by Country")
    max_country_rev = max(1.0, float(country_table["Revenue"].max())) if not country_table.empty else 1.0
    st.dataframe(
        country_table.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
        column_config={
            "Revenue (INR)": st.column_config.ProgressColumn(
                "Revenue (INR)",
                format="₹%,.0f",
                min_value=0,
                max_value=max_country_rev,
                color="#6366F1",
            ),
            "Orders": st.column_config.NumberColumn("Orders", format="%,d"),
            "Units": st.column_config.NumberColumn("Units", format="%,d"),
        },
        alt="Revenue, order count, and units sold by country",
    )

elif active_section == "📦 Product Analysis":
    st.subheader("Product Performance")
    product_details = summarize_products(filtered, catalog).sort_values("Revenue", ascending=False)
    ranked_products = product_details.assign(Product=product_details["StockCode"].map(product_labels))
    top_quantity = ranked_products.nlargest(10, "Units_Sold")
    top_revenue = ranked_products.head(10)
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            top_quantity,
            x="Units_Sold",
            y="Product",
            orientation="h",
            title="Top Products by Units Sold",
            labels={"Units_Sold": "Units Sold"},
            color="Units_Sold",
            color_continuous_scale="Purples",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        polish_bars(fig, orientation="h")
        show_chart(fig, "Top products ranked by units sold", 430)
    with right:
        fig = px.bar(
            top_revenue,
            x="Revenue",
            y="Product",
            orientation="h",
            title="Top Products by Revenue",
            labels={"Revenue": "Revenue (₹)"},
            color="Revenue",
            color_continuous_scale="Teal",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        polish_bars(fig, orientation="h")
        show_chart(fig, "Top products ranked by revenue", 430)

    st.subheader("Product Details")
    max_prod_rev = max(1.0, float(product_details["Revenue"].max())) if not product_details.empty else 1.0
    st.dataframe(
        product_details.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
        column_config={
            "Units_Sold": st.column_config.NumberColumn("Units Sold", format="%,d"),
            "Revenue (INR)": st.column_config.ProgressColumn(
                "Revenue (INR)",
                format="₹%,.0f",
                min_value=0,
                max_value=max_prod_rev,
                color="#14B8A6",
            ),
            "Orders": st.column_config.NumberColumn("Orders", format="%,d"),
        },
        alt="Product units sold, revenue, and order count",
    )

elif active_section == "👥 Customer Insights":
    st.subheader("Customer Segmentation")
    st.caption("RFM means Recency, Frequency and Monetary value; K-Means groups similar purchasing patterns.")
    rfm = build_rfm(filtered)
    if rfm.empty:
        st.warning("At least three customers with valid IDs are needed for segmentation.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Customers Analysed", number(len(rfm)), icon=":material/person_search:", border=True)
        c2.metric("Customer Segments", number(rfm["Segment"].nunique()), icon=":material/workspaces:", border=True)
        c3.metric("Average Spend", money(rfm["Monetary"].mean()), icon=":material/account_balance_wallet:", border=True)

        segment_palette = {
            "Champions": "#6366F1",
            "Loyal Customers": "#14B8A6",
            "Potential Customers": "#F59E0B",
            "At Risk": "#EC4899",
        }
        segment_counts = rfm["Segment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        left, right = st.columns(2)
        with left:
            fig = px.pie(
                segment_counts,
                names="Segment",
                values="Customers",
                hole=0.58,
                title="Customer Segment Distribution",
                color="Segment",
                color_discrete_map=segment_palette,
            )
            fig.update_traces(
                marker=dict(line=dict(color="white", width=3)),
                pull=[0.04 if idx == 0 else 0 for idx in range(len(segment_counts))],
                textinfo="percent",
                textfont=dict(size=12, color="white", family="Inter"),
            )
            fig.add_annotation(
                text=f"<b>{number(len(rfm))}</b><br><span style='font-size:11px;color:#64748B'>Customers</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20, color="#172033", family="Inter"),
            )
            show_chart(fig, "Customer counts by RFM segment", spikes=False)
        with right:
            fig = px.scatter(
                rfm,
                x="Frequency",
                y="Monetary",
                color="Segment",
                size="Monetary",
                hover_data=["CustomerID", "Recency"],
                title="Customer Frequency vs Spending",
                labels={"Monetary": "Spend (₹)"},
                color_discrete_map=segment_palette,
            )
            fig.update_traces(
                opacity=0.82,
                marker=dict(line=dict(width=1.4, color="white")),
            )
            show_chart(fig, "Customer purchase frequency versus monetary value")
        segment_summary = (
            rfm.groupby("Segment")
            .agg(
                Customers=("CustomerID", "count"),
                Average_Recency=("Recency", "mean"),
                Average_Frequency=("Frequency", "mean"),
                Average_Monetary=("Monetary", "mean"),
            )
            .round(2)
            .reset_index()
        )
        st.subheader("Segment Summary")
        max_seg_spend = max(1.0, float(segment_summary["Average_Monetary"].max()))
        st.dataframe(
            segment_summary.rename(columns={"Average_Monetary": "Average Spend (INR)"}),
            hide_index=True,
            column_config={
                "Customers": st.column_config.NumberColumn("Customers", format="%,d"),
                "Average_Recency": st.column_config.NumberColumn("Avg Recency (days)", format="%.1f"),
                "Average_Frequency": st.column_config.NumberColumn("Avg Orders", format="%.1f"),
                "Average Spend (INR)": st.column_config.ProgressColumn(
                    "Average Spend (INR)",
                    format="₹%,.0f",
                    min_value=0,
                    max_value=max_seg_spend,
                    color="#8B5CF6",
                ),
            },
            alt="Average RFM measures and customer counts by segment",
        )
        st.subheader("Customer-Level RFM Data")
        max_rfm_spend = max(1.0, float(rfm["Monetary"].max()))
        st.dataframe(
            rfm.sort_values("Monetary", ascending=False).rename(columns={"Monetary": "Spend (INR)"}),
            hide_index=True,
            column_config={
                "Recency": st.column_config.NumberColumn("Recency (days)", format="%,d"),
                "Frequency": st.column_config.NumberColumn("Orders", format="%,d"),
                "Spend (INR)": st.column_config.ProgressColumn(
                    "Spend (INR)",
                    format="₹%,.0f",
                    min_value=0,
                    max_value=max_rfm_spend,
                    color="#6366F1",
                ),
            },
            alt="Customer recency, frequency, monetary value, and segment",
        )
        st.download_button(
            "⬇️ Download Customer Segmentation CSV",
            data=rfm.rename(columns={"Monetary": "Monetary_INR"}).to_csv(index=False).encode("utf-8"),
            file_name="customer_segmentation.csv",
            mime="text/csv",
        )

elif active_section == "⏰ Shopping Time":
    st.subheader("When Do Customers Shop?")
    hourly = (
        filtered.groupby("Hour")["InvoiceNo"]
        .nunique()
        .reindex(range(24), fill_value=0)
        .rename("Orders")
        .rename_axis("Hour")
        .reset_index()
    )
    fig = px.bar(
        hourly,
        x="Hour",
        y="Orders",
        title="Orders by Hour of Day",
        color="Orders",
        color_continuous_scale="Purples",
    )
    polish_bars(fig, orientation="v")
    show_chart(fig, "Order counts by hour of day")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_hour = (
        filtered.groupby(["Day", "Hour"])["InvoiceNo"]
        .nunique()
        .reset_index(name="Orders")
    )
    heatmap = (
        day_hour.pivot(index="Day", columns="Hour", values="Orders")
        .reindex(index=day_order, columns=range(24))
        .fillna(0)
    )
    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale="Purples",
        title="Shopping Activity: Day vs Hour",
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Orders"},
    )
    fig.update_traces(xgap=3, ygap=3)
    show_chart(fig, "Order activity by weekday and hour", 430, spikes=False)

    day_summary = (
        filtered.groupby("Day")
        .agg(Orders=("InvoiceNo", "nunique"), Revenue=("Revenue", "sum"), Units=("Quantity", "sum"))
        .reindex(day_order)
        .reset_index()
    )
    st.subheader("Shopping Activity by Day")
    max_day_rev = max(1.0, float(day_summary["Revenue"].fillna(0).max()))
    st.dataframe(
        day_summary.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
        column_config={
            "Orders": st.column_config.NumberColumn("Orders", format="%,d"),
            "Revenue (INR)": st.column_config.ProgressColumn(
                "Revenue (INR)",
                format="₹%,.0f",
                min_value=0,
                max_value=max_day_rev,
                color="#14B8A6",
            ),
            "Units": st.column_config.NumberColumn("Units", format="%,d"),
        },
        alt="Order counts, revenue, and units sold by weekday",
    )

elif active_section == "🔮 Forecasting":
    st.subheader("Sales Forecasting")
    st.caption("The forecast uses complete calendar months in the selected date range. A forecast may begin in the partially observed month.")
    periods = st.select_slider("Months to forecast", options=[1, 2, 3, 4, 5, 6], value=3)
    try:
        monthly_history, forecast, forecast_error = forecast_sales(filtered, start_date, end_date, periods)
    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as error:
        monthly_history, forecast, forecast_error = None, None, f"Forecast could not be calculated: {error}"

    if forecast_error:
        st.warning(forecast_error)
    elif forecast is not None:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly_history.index,
                y=monthly_history.values,
                name="Historical Revenue",
                mode="lines+markers",
                line=dict(color="#6366F1", width=3.5, shape="spline", smoothing=0.6),
                fill="tozeroy",
                fillgradient=dict(
                    type="vertical",
                    colorscale=[
                        (0.0, "rgba(99,102,241,0.01)"),
                        (1.0, "rgba(99,102,241,0.18)"),
                    ],
                ),
                marker=dict(size=8, color="#6366F1", line=dict(width=2, color="white")),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["Date"],
                y=forecast["Forecast"],
                name="Forecast Revenue",
                mode="lines+markers",
                line=dict(color="#0D9488", width=3.5, dash="dash", shape="spline", smoothing=0.6),
                marker=dict(size=9, color="#0D9488", symbol="diamond", line=dict(width=2, color="white")),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(forecast["Date"]) + list(forecast["Date"][::-1]),
                y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                fill="toself",
                fillcolor="rgba(13,148,136,0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Approx. 95% interval",
            )
        )
        forecast_start = forecast["Date"].iloc[0]
        fig.add_vline(x=forecast_start, line_dash="dot", line_color="#0D9488", line_width=1.5)
        fig.add_annotation(
            x=forecast_start,
            y=1.04,
            yref="paper",
            text="Forecast horizon →",
            showarrow=False,
            xanchor="left",
            font=dict(size=11, color="#0D9488", family="Inter"),
        )
        fig.update_layout(title="Historical and Forecast Monthly Revenue", xaxis_title="Month", yaxis_title="Revenue (₹)")
        show_chart(fig, "Monthly historical revenue with forecast and approximate interval", 430, hovermode="x unified")
        display_forecast = forecast.copy()
        display_forecast["Date"] = display_forecast["Date"].dt.strftime("%b %Y")
        for column in ("Forecast", "Lower", "Upper"):
            display_forecast[column] = display_forecast[column].map(money)
        st.dataframe(
            display_forecast,
            hide_index=True,
            alt="Monthly revenue forecast and approximate lower and upper range",
        )
        st.info("The shaded range is an approximate residual-based interval, not a calibrated prediction guarantee.")

elif active_section == "📄 Reports":
    st.subheader("Download Analytics Report")
    st.write("The report reflects the currently selected date, country and product filters.")
    current_insights = generate_insights(filtered, catalog, format_money=pdf_money)
    current_rfm = build_rfm(filtered)
    try:
        _, current_forecast, report_forecast_error = forecast_sales(filtered, start_date, end_date)
    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as error:
        current_forecast, report_forecast_error = None, str(error)
    if report_forecast_error:
        st.caption("A forecast will not be included: " + report_forecast_error)

    preview = st.columns(3)
    preview[0].metric("Revenue", money(total_revenue), icon=":material/payments:", border=True)
    preview[1].metric("Orders", number(total_orders), icon=":material/shopping_bag:", border=True)
    preview[2].metric("Customers", number(total_customers), icon=":material/group:", border=True)
    st.markdown("#### Included sections")
    st.markdown(
        "- KPI summary and monthly revenue chart\n"
        "- Automated business insights and top products\n"
        "- Customer segmentation, when available\n"
        "- Sales forecast, when sufficient history is available"
    )
    pdf_file = create_pdf_report(
        filtered, current_insights, current_rfm, current_forecast, catalog, currency_note
    )
    st.download_button(
        "📄 Download PDF Report",
        data=pdf_file,
        file_name="online_shopping_analytics_report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    export = filtered.rename(columns={"UnitPrice": "UnitPrice_INR", "Revenue": "Revenue_INR"})
    st.download_button(
        "⬇️ Download Filtered Transactions CSV",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="filtered_online_retail.csv",
        mime="text/csv",
        width="stretch",
    )

st.divider()
st.markdown(
    '<div style="text-align:center;padding:8px 0;">'
    '<span class="footer-pill">🛍️ Online Shopping Analytics · Python, Pandas, Plotly &amp; Streamlit</span>'
    "</div>",
    unsafe_allow_html=True,
)
