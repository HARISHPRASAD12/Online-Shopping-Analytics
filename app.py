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
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp { background: #F5F7FB; color: #172033; }
    .block-container { max-width: 1450px; padding-top: 1.8rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E8ECF3; }
    [data-testid="stSidebar"] * { color: #263247; }
    h1, h2, h3 { color: #172033 !important; font-weight: 750 !important; }
    .hero {
        background: linear-gradient(115deg, #FFFFFF, #EEF2FF);
        padding: 28px 32px; border: 1px solid #E4E9F5; border-radius: 20px;
        margin-bottom: 24px; box-shadow: 0 8px 30px rgba(30, 50, 90, .04);
        animation: fadeIn .7s ease-in-out;
    }
    .hero h1 { margin: 0; font-size: 30px; color: #172033; }
    .hero p { margin: 8px 0 0; color: #64748B; font-size: 14px; }
    [data-testid="stMetric"] {
        background: #FFF; border: 1px solid #E8ECF3; border-radius: 16px;
        padding: 17px 19px; box-shadow: 0 5px 20px rgba(25, 45, 80, .04);
        transition: transform .2s ease, box-shadow .2s ease;
        animation: fadeIn .6s ease-in-out;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-4px); box-shadow: 0 12px 28px rgba(79, 70, 229, .1);
    }
    [data-testid="stMetricLabel"] { color: #718096; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #172033; font-weight: 800; }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        background: #FFF; border: 1px solid #E8ECF3; border-radius: 15px;
        box-shadow: 0 5px 20px rgba(25, 45, 80, .03);
    }
    [data-testid="stPlotlyChart"] { padding: 8px; animation: fadeIn .7s ease-in-out; }
    .insight-card {
        background: #FFF; border-left: 4px solid #6366F1; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 12px;
        box-shadow: 0 4px 15px rgba(25, 45, 80, .035);
    }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        border-radius: 10px; font-weight: 600;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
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


def style_chart(fig, height=370):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=45, b=15),
        font=dict(family="Inter", color="#475569"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        transition_duration=500,
        hoverlabel=dict(bgcolor="white", font_size=13, font_family="Inter"),
    )
    return fig


def show_chart(fig, alt, height=370):
    st.plotly_chart(
        style_chart(fig, height),
        width="stretch",
        alt=alt,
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

st.markdown(
    """
    <div class="hero">
        <h1>🛍️ Online Shopping Analytics</h1>
        <p>Explore sales performance, product demand, customer patterns and future revenue.</p>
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

st.caption(
    f"{start_date:%d %b %Y} to {end_date:%d %b %Y} · "
    f"{len(selected_countries):,} countries selected · "
    f"{len(filtered):,} sales lines"
)
st.caption(currency_note)
st.subheader("Business Overview")
with st.container(horizontal=True):
    st.metric("Total Revenue", money(total_revenue))
    st.metric("Total Orders", number(total_orders))
    st.metric("Customers", number(total_customers))
    st.metric("Units Sold", number(total_units))
    st.metric("Average Order", money(average_order))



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
        line=dict(color="#6366F1", width=3),
        fillcolor="rgba(99,102,241,0.15)",
        marker=dict(size=7),
    )
    show_chart(fig, "Revenue by month over the selected period", 400)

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
        show_chart(fig, "Revenue for each day of the week")

    st.subheader("Automated Business Insights")
    for insight in generate_insights(filtered, catalog):
        st.markdown(f'<div class="insight-card">💡 {html.escape(insight)}</div>', unsafe_allow_html=True)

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
            labels={"Revenue": "Revenue (₹)"},
            color_discrete_sequence=["#6366F1"],
        )
        show_chart(fig, "Monthly revenue trend")
    with right:
        fig = px.bar(
            monthly_sales,
            x="Month_Label",
            y="Orders",
            title="Monthly Orders",
            color="Orders",
            color_continuous_scale="Blues",
        )
        show_chart(fig, "Number of orders by month")

    st.subheader("Animated Cumulative Revenue")
    if len(monthly_sales) > 1:
        animation = monthly_sales.copy()
        animation["Progress"] = np.arange(1, len(animation) + 1)
        animation["Cumulative_Revenue"] = animation["Revenue"].cumsum()
        fig = px.bar(
            animation,
            x="Month_Label",
            y="Cumulative_Revenue",
            animation_frame="Progress",
            range_y=[0, max(1, animation["Cumulative_Revenue"].max() * 1.15)],
            title="Cumulative Revenue Progression",
            labels={
                "Month_Label": "Month",
                "Cumulative_Revenue": "Cumulative Revenue (₹)",
                "Progress": "Progress",
            },
            color_discrete_sequence=["#8B5CF6"],
        )
        fig.update_layout(transition_duration=500)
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
    st.dataframe(
        country_table.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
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
            color="Units_Sold",
            color_continuous_scale="Purples",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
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
        show_chart(fig, "Top products ranked by revenue", 430)

    st.subheader("Product Details")
    st.dataframe(
        product_details.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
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
        c1.metric("Customers Analysed", number(len(rfm)))
        c2.metric("Customer Segments", number(rfm["Segment"].nunique()))
        c3.metric("Average Spend", money(rfm["Monetary"].mean()))
        segment_counts = rfm["Segment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        left, right = st.columns(2)
        with left:
            fig = px.pie(
                segment_counts,
                names="Segment",
                values="Customers",
                hole=0.55,
                title="Customer Segment Distribution",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            show_chart(fig, "Customer counts by RFM segment")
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
                color_discrete_sequence=px.colors.qualitative.Set2,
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
        st.dataframe(
            segment_summary.rename(columns={"Average_Monetary": "Average Spend (INR)"}),
            hide_index=True,
            alt="Average RFM measures and customer counts by segment",
        )
        st.subheader("Customer-Level RFM Data")
        st.dataframe(
            rfm.sort_values("Monetary", ascending=False).rename(columns={"Monetary": "Spend (INR)"}),
            hide_index=True,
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
    show_chart(fig, "Order activity by weekday and hour", 430)

    day_summary = (
        filtered.groupby("Day")
        .agg(Orders=("InvoiceNo", "nunique"), Revenue=("Revenue", "sum"), Units=("Quantity", "sum"))
        .reindex(day_order)
        .reset_index()
    )
    st.subheader("Shopping Activity by Day")
    st.dataframe(
        day_summary.rename(columns={"Revenue": "Revenue (INR)"}),
        hide_index=True,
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
                line=dict(color="#6366F1", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["Date"],
                y=forecast["Forecast"],
                name="Forecast Revenue",
                mode="lines+markers",
                line=dict(color="#0D9488", width=3, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(forecast["Date"]) + list(forecast["Date"][::-1]),
                y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                fill="toself",
                fillcolor="rgba(13,148,136,0.13)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Approx. 95% interval",
            )
        )
        fig.update_layout(title="Historical and Forecast Monthly Revenue", xaxis_title="Month", yaxis_title="Revenue (₹)")
        show_chart(fig, "Monthly historical revenue with forecast and approximate interval", 430)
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
    preview[0].metric("Revenue", money(total_revenue))
    preview[1].metric("Orders", number(total_orders))
    preview[2].metric("Customers", number(total_customers))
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
    '<div style="text-align:center;padding:12px;color:#94A3B8;">'
    "Online Shopping Analytics · Python, Pandas, Plotly and Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
