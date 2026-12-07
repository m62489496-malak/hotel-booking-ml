import json

import numpy as np
import pandas as pd
import streamlit as st

import inference as inf

st.set_page_config(page_title="Hotel Booking Intelligence", page_icon="🏨",
                   layout="wide", initial_sidebar_state="expanded")

PALETTE = {
    "__BG__": "#CFE6EB",
    "__SIDEBAR__": "#BEDCE3",
    "__CARD__": "#EAF4F7",
    "__BLUE__": "#2F6FE4",
    "__TEAL__": "#14B8A6",
    "__NAVY__": "#16384B",
    "__MUTED__": "#5B7A89",
    "__BORDER__": "#A9CBD3",
    "__RED__": "#E5484D",
}
BLUE, TEAL, NAVY, MUTED, RED = (PALETTE["__BLUE__"], PALETTE["__TEAL__"],
                                PALETTE["__NAVY__"], PALETTE["__MUTED__"],
                                PALETTE["__RED__"])

CSS = """
<style>
.stApp {background: __BG__;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stHeader"] * {color: __NAVY__ !important;}
.block-container {padding-top: 2rem; max-width: 1250px;}

[data-testid="stSidebar"] {background: __SIDEBAR__; border-right: 1px solid __BORDER__;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] .stCheckbox * {color: __NAVY__ !important;}
[data-testid="stForm"] {background: __CARD__; border: 1px solid __BORDER__; border-radius: 16px;}
.side-title {font-size: 1.35rem; font-weight: 700; color: __NAVY__; margin: .2rem 0 .8rem 0;}

div[data-baseweb="input"], div[data-baseweb="base-input"], [data-testid="stNumberInputContainer"] {
    background: #FFFFFF !important; border-color: __BORDER__ !important; border-radius: 10px !important;}
div[data-baseweb="input"] input, [data-testid="stNumberInput"] input {
    color: __NAVY__ !important; -webkit-text-fill-color: __NAVY__ !important;}
[data-testid="stNumberInput"] button {background: #E1F0F3 !important; color: __NAVY__ !important; border: none !important;}
[data-testid="stNumberInput"] button svg {fill: __NAVY__ !important;}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div:first-child {
    background-color: #FFFFFF !important; border: 1px solid __BORDER__ !important; border-radius: 10px !important;}
[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: __NAVY__ !important; -webkit-text-fill-color: __NAVY__ !important;}
div[data-baseweb="select"] svg {fill: __NAVY__ !important;}
div[data-baseweb="popover"] div[data-baseweb="menu"], div[data-baseweb="popover"] ul {
    background: #FFFFFF !important;}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * {
    color: __NAVY__ !important; -webkit-text-fill-color: __NAVY__ !important;}
div[data-baseweb="popover"] li:hover {background: #E1F0F3 !important;}

[data-baseweb="checkbox"] > div:first-child {background-color: #FFFFFF !important; border-color: __BLUE__ !important;}
[data-baseweb="checkbox"] span {border-color: __BLUE__ !important;}
[data-baseweb="checkbox"] input:checked + div {background-color: __BLUE__ !important;}

[data-testid="stFormSubmitButton"] > button {
    background: __BLUE__; border: 0; border-radius: 10px; font-weight: 600; padding: .6rem 1rem;}
[data-testid="stFormSubmitButton"] > button:hover {background: #1F57C2;}
[data-testid="stFormSubmitButton"] > button p {color: #FFFFFF !important;}

button[data-baseweb="tab"] {background: transparent;}
button[role="tab"] *, [data-testid="stTab"] * {
    color: __MUTED__ !important; -webkit-text-fill-color: __MUTED__ !important; font-weight: 600;}
button[role="tab"][aria-selected="true"] *, [data-testid="stTab"][aria-selected="true"] * {
    color: __BLUE__ !important; -webkit-text-fill-color: __BLUE__ !important;}
[data-baseweb="tab-highlight"] {background-color: __BLUE__ !important;}
[data-baseweb="tab-border"] {background-color: __BORDER__ !important;}

[data-testid="stFileUploaderDropzone"] {background: __CARD__; border: 1.5px dashed __BLUE__; border-radius: 14px;}
[data-testid="stFileUploaderDropzone"] * {color: __NAVY__ !important;}
[data-testid="stFileUploaderDropzone"] button {background: #FFFFFF !important; border: 1px solid __BORDER__ !important;}
[data-testid="stFileUploader"] small {color: __MUTED__ !important;}
[data-testid="stDownloadButton"] > button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] {
    background: __BLUE__; border: 0; border-radius: 10px; font-weight: 600;}
[data-testid="stDownloadButton"] > button p, [data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;}

.hero {background: linear-gradient(90deg, __NAVY__, __BLUE__); color: #FFFFFF; border-radius: 18px;
        padding: 1.4rem 1.8rem; margin-bottom: 1.1rem;}
.hero-title {font-size: 2rem; font-weight: 800; color: #FFFFFF;}
.hero-sub {font-size: .95rem; opacity: .92; color: #FFFFFF; margin-top: .2rem;}
.card {background: __CARD__; color: __NAVY__; border: 1px solid __BORDER__; border-radius: 16px;
        padding: 1rem 1.2rem; margin-bottom: .9rem;}
.card-title {font-weight: 700; font-size: 1rem; color: __NAVY__; margin-bottom: .6rem;}
.kpi {background: #FFFFFF; border-radius: 14px; padding: .9rem 1.1rem; border: 1px solid __BORDER__;
       border-top: 4px solid __BLUE__; margin-bottom: .9rem;}
.kpi-label {font-size: .8rem; color: __MUTED__; font-weight: 600;}
.kpi-value {font-size: 1.9rem; font-weight: 800; color: __NAVY__; line-height: 1.25;}
.kpi-sub {font-size: .78rem; color: __MUTED__;}
.sec {font-size: 1.15rem; font-weight: 700; color: __NAVY__; margin: .6rem 0 .6rem 0;}
.note {font-size: .82rem; color: __MUTED__; margin: -.3rem 0 .9rem 0;}
.pbar {background: #FFFFFF; border: 1px solid __BORDER__; border-radius: 999px; height: 16px; overflow: hidden;}
.pbar-fill {height: 100%; border-radius: 999px;}
.msg {border-radius: 14px; padding: .8rem 1.1rem; font-weight: 600; margin: .8rem 0 1rem 0;}
.hb-row {display: flex; align-items: center; margin: .45rem 0;}
.hb-label {width: 150px; font-size: .85rem; color: __NAVY__;}
.hb-track {flex: 1; background: #FFFFFF; border-radius: 6px; height: 20px; margin: 0 .7rem; overflow: hidden;}
.hb-fill {height: 100%; border-radius: 6px;}
.hb-val {width: 70px; text-align: right; font-size: .85rem; font-weight: 700; color: __NAVY__;}
.tbl-wrap {overflow-x: auto;}
.tbl {width: 100%; border-collapse: collapse; font-size: .88rem; background: #FFFFFF; border-radius: 12px; overflow: hidden;}
.tbl th {background: #DCEDF1; color: __NAVY__; text-align: right; padding: .55rem .7rem; font-weight: 700;}
.tbl td {color: __NAVY__; text-align: right; padding: .5rem .7rem; border-top: 1px solid #E3EEF1;}
.tbl th:first-child, .tbl td:first-child {text-align: left;}
.tbl tr.cur td {background: __TEAL__; color: #FFFFFF; font-weight: 700;}
.card ul {margin: 0; padding-left: 1.2rem;}
.card li {color: __NAVY__; margin: .25rem 0; font-size: .9rem;}
</style>
"""
for token, value in PALETTE.items():
    CSS = CSS.replace(token, value)
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


OPT = load_json("models/options.json")
MET = load_json("models/metrics.json")
OPTIONS, RANGES = OPT["options"], OPT["ranges"]

MONTHS = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
          7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}

MONTH_NUM = {name: num for num, name in MONTHS.items()}

SEGMENT_NOTES = {
    "Early Planners": "Book far in advance for long stays at a regular price. The largest group and a high cancellation risk.",
    "Resort Drivers": "Mostly Resort Hotel guests who request parking. They almost never cancel.",
    "Premium Groups": "Larger groups with the highest price per night and many special requests. High cancellation risk.",
    "Frequent Modifiers": "Book early and change their booking often. Lower cancellation than other early bookers.",
    "Last-Minute Stays": "Book days before arrival for short stays. The lowest cancellation among the big groups.",
}

MAX_ROWS = 3000

REQUIRED = [
    "hotel", "arrival_month_num", "is_weekend_arrival", "lead_time",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "country", "market_segment", "distribution_channel",
    "customer_type", "reserved_room_type", "deposit_type", "agent",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "required_car_parking_spaces",
    "total_of_special_requests",
]

COUNT_COLS = [
    "is_weekend_arrival", "lead_time", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "required_car_parking_spaces",
    "total_of_special_requests",
]

MUST_EXIST = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
              "adults", "arrival_month_num"]

CAT_COLS = ["hotel", "meal", "country", "market_segment",
            "distribution_channel", "customer_type", "reserved_room_type",
            "deposit_type"]


def pick(label, key, default=None):
    opts = OPTIONS[key]
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=idx)


def num(label, key, default=0, min_value=0, cap=None):
    hi = RANGES[key][1] if cap is None else min(cap, RANGES[key][1])
    return int(st.number_input(label, min_value=min_value, max_value=hi, value=default, step=1))


def kpi(label, value, sub="", accent=None):
    border = f"border-top-color:{accent};" if accent else ""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi" style="{border}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>{sub_html}</div>')


def kpi_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def hbar_chart(title, df, col, fmt, current):
    vmax = max(float(df[col].max()), 1e-9)
    rows = ""
    for _, r in df.sort_values(col, ascending=False).iterrows():
        pct = float(r[col]) / vmax * 100
        color = TEAL if r["cluster_name"] == current else BLUE
        rows += (f'<div class="hb-row"><div class="hb-label">{r["cluster_name"]}</div>'
                 f'<div class="hb-track"><div class="hb-fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
                 f'<div class="hb-val">{fmt(r[col])}</div></div>')
    return f'<div class="card"><div class="card-title">{title}</div>{rows}</div>'


def table_html(df, current):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        cls = ' class="cur"' if r["Segment"] == current else ""
        cells = (f'<td>{r["Segment"]}</td><td>{r["Bookings"]:,.0f}</td><td>{r["Share %"]:.1f}</td>'
                 f'<td>{r["Avg lead time"]:.1f}</td><td>{r["Avg ADR"]:.2f}</td><td>{r["Avg nights"]:.2f}</td>'
                 f'<td>{r["Avg guests"]:.2f}</td><td>{r["Avg requests"]:.2f}</td><td>{r["Cancel rate"]:.0%}</td>')
        body += f"<tr{cls}>{cells}</tr>"
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def template_frame():
    rows = [
        dict(hotel="City Hotel", arrival_month_num=7, is_weekend_arrival=0,
             lead_time=250, stays_in_weekend_nights=1, stays_in_week_nights=2,
             adults=2, children=0, babies=0, meal="BB", country="PRT",
             market_segment="Online TA", distribution_channel="TA/TO",
             customer_type="Transient", reserved_room_type="A",
             deposit_type="No Deposit", agent="9", is_repeated_guest=0,
             previous_cancellations=1, previous_bookings_not_canceled=0,
             booking_changes=0, days_in_waiting_list=0,
             required_car_parking_spaces=0, total_of_special_requests=0,
             is_canceled=1),
        dict(hotel="City Hotel", arrival_month_num=7, is_weekend_arrival=0,
             lead_time=5, stays_in_weekend_nights=1, stays_in_week_nights=2,
             adults=2, children=0, babies=0, meal="BB", country="GBR",
             market_segment="Direct", distribution_channel="Direct",
             customer_type="Transient", reserved_room_type="A",
             deposit_type="No Deposit", agent="0", is_repeated_guest=0,
             previous_cancellations=0, previous_bookings_not_canceled=0,
             booking_changes=0, days_in_waiting_list=0,
             required_car_parking_spaces=1, total_of_special_requests=2,
             is_canceled=0),
        dict(hotel="City Hotel", arrival_month_num=7, is_weekend_arrival=0,
             lead_time=10, stays_in_weekend_nights=1, stays_in_week_nights=2,
             adults=2, children=0, babies=0, meal="BB", country="DEU",
             market_segment="Online TA", distribution_channel="TA/TO",
             customer_type="Transient", reserved_room_type="A",
             deposit_type="No Deposit", agent="0", is_repeated_guest=1,
             previous_cancellations=0, previous_bookings_not_canceled=3,
             booking_changes=0, days_in_waiting_list=0,
             required_car_parking_spaces=0, total_of_special_requests=1,
             is_canceled=0),
    ]
    return pd.DataFrame(rows)


def read_upload(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


def normalize(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "arrival_month_num" not in df.columns and "arrival_date_month" in df.columns:
        df["arrival_month_num"] = (
            df["arrival_date_month"].astype(str).str.strip().str.title().map(MONTH_NUM))

    date_cols = {"arrival_date_year", "arrival_date_day_of_month", "arrival_month_num"}
    if "is_weekend_arrival" not in df.columns and date_cols <= set(df.columns):
        dates = pd.to_datetime(
            pd.DataFrame({"year": pd.to_numeric(df["arrival_date_year"], errors="coerce"),
                          "month": pd.to_numeric(df["arrival_month_num"], errors="coerce"),
                          "day": pd.to_numeric(df["arrival_date_day_of_month"], errors="coerce")}),
            errors="coerce")
        df["is_weekend_arrival"] = (dates.dt.weekday >= 5).astype(int)

    missing = [c for c in REQUIRED if c not in df.columns]
    return df, missing


def clean(df):
    df = df.copy()

    for c in COUNT_COLS + ["arrival_month_num"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    bad = df[MUST_EXIST].isna().any(axis=1)

    for c in COUNT_COLS:
        df[c] = df[c].fillna(0)

    df["agent"] = (pd.to_numeric(df["agent"], errors="coerce")
                   .fillna(0).astype(int).astype(str))

    for c in CAT_COLS:
        df[c] = df[c].fillna("Unknown").astype(str).str.strip()

    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    guests = df["adults"] + df["children"] + df["babies"]
    bad = bad | (nights <= 0) | (guests <= 0)

    good = df.loc[~bad].copy()
    good["arrival_month_num"] = good["arrival_month_num"].astype(int)
    for c in COUNT_COLS:
        good[c] = good[c].astype(int)

    return good, int(bad.sum())


def run_predictions(df, use_adr):
    cols = REQUIRED + (["adr"] if use_adr else [])
    records = df[cols].to_dict(orient="records")
    results = []
    bar = st.progress(0.0)
    total = len(records)
    for i, rec in enumerate(records):
        results.append(inf.predict_booking(rec))
        if i % 25 == 0 or i == total - 1:
            bar.progress((i + 1) / total)
    bar.empty()

    out = df.copy()
    out["cancel_probability"] = [round(r["cancel_probability"], 4) for r in results]
    out["predicted_cancel"] = [r["will_cancel"] for r in results]
    out["predicted_status"] = out["predicted_cancel"].map({0: "Stayed", 1: "Canceled"})
    out["predicted_adr"] = [round(r["predicted_adr"], 2) for r in results]
    out["cluster"] = [r["cluster"] for r in results]
    out["segment"] = [r["cluster_name"] for r in results]
    return out


def evaluate(out):
    metrics = {}
    if "is_canceled" in out.columns:
        actual = pd.to_numeric(out["is_canceled"], errors="coerce")
        keep = actual.notna()
        y = actual[keep].astype(int).values
        p = out.loc[keep, "predicted_cancel"].astype(int).values
        if len(y) > 0:
            tp = int(((y == 1) & (p == 1)).sum())
            tn = int(((y == 0) & (p == 0)).sum())
            fp = int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            acc = (tp + tn) / len(y)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            metrics["cls"] = dict(n=len(y), acc=acc, prec=prec, rec=rec, f1=f1,
                                  tp=tp, tn=tn, fp=fp, fn=fn)
    if "adr" in out.columns:
        actual = pd.to_numeric(out["adr"], errors="coerce")
        keep = actual.notna()
        if keep.any():
            diff = out.loc[keep, "predicted_adr"].values - actual[keep].values
            metrics["adr"] = dict(n=int(keep.sum()),
                                  mae=float(np.abs(diff).mean()),
                                  rmse=float(np.sqrt((diff ** 2).mean())))
    return metrics


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def render_row_entry():
    st.markdown('<div class="sec">Enter rows manually</div>', unsafe_allow_html=True)
    st.markdown('<div class="note">Edit the row below or add more rows with the + at the bottom, '
                'then press Predict rows to see the cluster of each booking.</div>',
                unsafe_allow_html=True)

    start = template_frame().drop(columns=["is_canceled"]).head(1)
    config = {}
    for key in ["hotel", "meal", "country", "market_segment", "distribution_channel",
                "customer_type", "reserved_room_type", "deposit_type", "agent"]:
        config[key] = st.column_config.SelectboxColumn(key, options=OPTIONS[key], required=True)
    config["arrival_month_num"] = st.column_config.SelectboxColumn(
        "arrival_month_num", options=[int(m) for m in OPTIONS["arrival_month_num"]], required=True)

    edited = st.data_editor(start, column_config=config, num_rows="dynamic",
                            key="row_editor")

    if st.button("Predict rows", key="row_run"):
        rows = edited.dropna(how="all")
        if len(rows) == 0:
            st.error("Add at least one row.")
        else:
            good, skipped = clean(rows)
            if len(good) == 0:
                st.session_state.pop("row_out", None)
                st.error("Each row needs at least 1 night and 1 guest.")
            else:
                st.session_state["row_out"] = run_predictions(good, False)
                st.session_state["row_skipped"] = skipped

    row_out = st.session_state.get("row_out")
    if row_out is not None:
        if st.session_state.get("row_skipped", 0):
            st.warning(f"{st.session_state['row_skipped']} invalid rows were skipped.")
        for i, (_, r) in enumerate(row_out.iterrows(), start=1):
            risky = int(r["predicted_cancel"]) == 1
            color = RED if risky else TEAL
            note = SEGMENT_NOTES.get(r["segment"], "")
            st.markdown(
                f'<div class="card" style="border-left:6px solid {color};">'
                f'<div class="card-title">Row {i}: Cluster {int(r["cluster"])} - {r["segment"]}</div>'
                f'<div>{note}</div>'
                f'<div class="note" style="margin:.5rem 0 0 0;">Cancellation probability '
                f'{r["cancel_probability"]:.1%} ({r["predicted_status"]}) | Predicted ADR {r["predicted_adr"]:.2f}</div>'
                f'</div>', unsafe_allow_html=True)


def render_batch_tab():
    render_row_entry()
    st.markdown('<div class="sec">Upload new bookings and predict</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">Upload a CSV or Excel file with one booking per row. '
        f'The file needs the same {len(REQUIRED)} columns as the sidebar form. '
        f'Optional columns: <b>is_canceled</b> (to check the cancellation model) and '
        f'<b>adr</b> (to check the price model). Up to {MAX_ROWS:,} rows per run.</div>',
        unsafe_allow_html=True)

    st.download_button("Download template (CSV)", data=to_csv_bytes(template_frame()),
                       file_name="bookings_template.csv", mime="text/csv")

    file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"], key="batch_file")

    use_adr = False
    if file is not None:
        try:
            raw_df = read_upload(file)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return

        df, missing = normalize(raw_df)

        if missing:
            st.error("Missing columns: " + ", ".join(missing))
            return

        st.markdown(f'<div class="note">{len(df):,} rows loaded.</div>', unsafe_allow_html=True)

        if "adr" in df.columns:
            use_adr = st.checkbox("Use the ADR column from the file for the K-Means segment",
                                  key="batch_use_adr")

        if st.button("Run prediction", key="batch_run"):
            if len(df) > MAX_ROWS:
                st.warning(f"Only the first {MAX_ROWS:,} rows are used.")
                df = df.head(MAX_ROWS)

            good, skipped = clean(df)

            if len(good) == 0:
                st.session_state.pop("batch_out", None)
                st.error("No valid rows found. Each row needs at least 1 night and 1 guest, "
                         "and numeric values in the number columns.")
            else:
                out = run_predictions(good, use_adr)
                st.session_state["batch_out"] = out
                st.session_state["batch_skipped"] = skipped
                st.session_state["batch_metrics"] = evaluate(out)

    out = st.session_state.get("batch_out")
    if out is None:
        return

    skipped = st.session_state.get("batch_skipped", 0)
    metrics = st.session_state.get("batch_metrics", {})

    st.markdown('<div class="sec">Results</div>', unsafe_allow_html=True)

    n = len(out)
    cancel_n = int(out["predicted_cancel"].sum())
    top_segment = out["segment"].value_counts().idxmax()

    kpi_row([
        ("Bookings predicted", f"{n:,}", f"{skipped:,} rows skipped" if skipped else ""),
        ("Predicted cancellations", f"{cancel_n:,}", f"{cancel_n / n:.1%} of bookings"),
        ("Avg predicted ADR", f"{out['predicted_adr'].mean():.2f}", "price per night"),
        ("Most common segment", top_segment, ""),
    ])

    if "cls" in metrics:
        m = metrics["cls"]
        st.markdown(f'<div class="sec">Cancellation model vs actual ({m["n"]:,} rows)</div>',
                    unsafe_allow_html=True)
        kpi_row([
            ("Accuracy", f"{m['acc']:.3f}"),
            ("Precision", f"{m['prec']:.3f}"),
            ("Recall", f"{m['rec']:.3f}"),
            ("F1", f"{m['f1']:.3f}"),
        ])
        cm = pd.DataFrame(
            [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
            index=["Actual: Stayed", "Actual: Canceled"],
            columns=["Predicted: Stayed", "Predicted: Canceled"])
        st.dataframe(cm)

    if "adr" in metrics:
        m = metrics["adr"]
        st.markdown(f'<div class="sec">ADR model vs actual ({m["n"]:,} rows)</div>',
                    unsafe_allow_html=True)
        kpi_row([("MAE", f"{m['mae']:.2f}"), ("RMSE", f"{m['rmse']:.2f}")])

    seg = out["segment"].value_counts().rename_axis("Segment").reset_index(name="Bookings")
    seg["Share %"] = (seg["Bookings"] / n * 100).round(1)

    st.markdown('<div class="sec">Segments in this file</div>', unsafe_allow_html=True)
    st.dataframe(seg, hide_index=True)

    st.markdown('<div class="sec">Predictions</div>', unsafe_allow_html=True)
    front = ["cluster", "segment", "predicted_status", "cancel_probability", "predicted_adr"]
    rest = [c for c in out.columns if c not in front]
    st.dataframe(out[front + rest].head(200), hide_index=True)
    if n > 200:
        st.markdown(f'<div class="note">Showing the first 200 of {n:,} rows. '
                    f'The download has all of them.</div>', unsafe_allow_html=True)

    st.download_button("Download predictions (CSV)", data=to_csv_bytes(out[front + rest]),
                       file_name="booking_predictions.csv", mime="text/csv",
                       key="batch_download")


st.sidebar.markdown('<div class="side-title">🏨 New Booking</div>', unsafe_allow_html=True)

with st.sidebar.form("booking_form"):
    hotel = pick("Hotel", "hotel", "City Hotel")
    month = st.selectbox("Arrival month", OPTIONS["arrival_month_num"],
                         index=6, format_func=lambda m: MONTHS.get(int(m), str(m)))
    is_weekend_arrival = int(st.checkbox("Arrival on a weekend"))

    lead_time = num("Lead time (days before arrival)", "lead_time", 60, cap=700)
    weekend_nights = num("Weekend nights", "stays_in_weekend_nights", 1, cap=10)
    week_nights = num("Week nights", "stays_in_week_nights", 2, cap=20)

    adults = num("Adults", "adults", 2, cap=10)
    children = num("Children", "children", 0, cap=10)
    babies = num("Babies", "babies", 0, cap=5)

    meal = pick("Meal", "meal", "BB")
    country = pick("Country", "country", "PRT")
    market_segment = pick("Market segment", "market_segment", "Online TA")
    distribution_channel = pick("Distribution channel", "distribution_channel", "TA/TO")
    customer_type = pick("Customer type", "customer_type", "Transient")
    reserved_room_type = pick("Reserved room type", "reserved_room_type", "A")
    deposit_type = pick("Deposit type", "deposit_type", "No Deposit")
    agent = pick("Agent", "agent", "9")

    is_repeated_guest = int(st.checkbox("Repeated guest"))
    previous_cancellations = num("Previous cancellations", "previous_cancellations", 0, cap=20)
    previous_ok = num("Previous bookings not canceled", "previous_bookings_not_canceled", 0, cap=50)
    booking_changes = num("Booking changes", "booking_changes", 0, cap=10)
    waiting = num("Days in waiting list", "days_in_waiting_list", 0, cap=400)
    parking = num("Required car parking spaces", "required_car_parking_spaces", 0, cap=5)
    requests = num("Total special requests", "total_of_special_requests", 0, cap=5)

    st.markdown("---")
    own_adr = st.checkbox("I know the ADR (use it for the K-Means segment)")
    adr_value = st.number_input("ADR", min_value=0.0, max_value=600.0, value=100.0, step=1.0)

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    raw = {
        "hotel": hotel, "arrival_month_num": int(month), "is_weekend_arrival": is_weekend_arrival,
        "lead_time": lead_time, "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights, "adults": adults, "children": children, "babies": babies,
        "meal": meal, "country": country, "market_segment": market_segment,
        "distribution_channel": distribution_channel, "customer_type": customer_type,
        "reserved_room_type": reserved_room_type, "deposit_type": deposit_type, "agent": agent,
        "is_repeated_guest": is_repeated_guest, "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_ok, "booking_changes": booking_changes,
        "days_in_waiting_list": waiting, "required_car_parking_spaces": parking,
        "total_of_special_requests": requests,
    }
    if own_adr:
        raw["adr"] = float(adr_value)

    if weekend_nights + week_nights == 0 or adults + children + babies == 0:
        st.session_state.pop("result", None)
        st.sidebar.error("Please enter at least 1 night and 1 guest.")
    else:
        st.session_state["result"] = inf.predict_booking(raw)
        st.session_state["used_own_adr"] = own_adr

res = st.session_state.get("result")

st.markdown(
    '<div class="hero"><div class="hero-title">Hotel Booking Intelligence</div>'
    '<div class="hero-sub">Predict ADR (Linear Regression), cancellation risk (Logistic Regression) '
    'and booking segment (K-Means) for a new booking.</div></div>',
    unsafe_allow_html=True)

if res is None:
    st.markdown('<div class="card" style="border-left:6px solid ' + BLUE + ';">'
                'Fill in the booking details in the sidebar and press <b>Predict</b>.</div>',
                unsafe_allow_html=True)
else:
    st.markdown('<div class="card" style="border-left:6px solid ' + TEAL + ';">'
                f'<div class="card-title">This booking belongs to Cluster {res["cluster"]}: {res["cluster_name"]}</div>'
                f'<div>{SEGMENT_NOTES.get(res["cluster_name"], "")}</div></div>',
                unsafe_allow_html=True)

tab_lin, tab_log, tab_km, tab_batch = st.tabs(
    ["💰 Linear: ADR", "❌ Logistic: Cancellation", "👥 K-Means: Segment", "📂 Upload & Predict"])

with tab_lin:
    m = MET["linear"]
    st.markdown('<div class="sec">Predicted price per night (ADR)</div>', unsafe_allow_html=True)
    if res:
        st.markdown(kpi("Predicted ADR", f"{res['predicted_adr']:.2f}", "price per night", TEAL),
                    unsafe_allow_html=True)
    st.markdown('<div class="sec">Model performance (test set)</div>', unsafe_allow_html=True)
    kpi_row([("Test R²", f"{m['test_r2']:.3f}"), ("Train R²", f"{m['train_r2']:.3f}"),
             ("RMSE", f"{m['rmse']:.2f}"), ("MAE", f"{m['mae']:.2f}")])
    st.markdown('<div class="note">Train and test R² are very close, so the model does not overfit.</div>',
                unsafe_allow_html=True)

with tab_log:
    m = MET["logistic"]
    st.markdown('<div class="sec">Cancellation risk</div>', unsafe_allow_html=True)
    if res:
        p = res["cancel_probability"]
        risky = bool(res["will_cancel"])
        color = RED if risky else TEAL
        c1, c2 = st.columns(2)
        c1.markdown(kpi("Cancellation probability", f"{p:.1%}", "", color), unsafe_allow_html=True)
        c2.markdown(kpi(f"Decision (threshold = {m['threshold']:.2f})",
                        "Likely to cancel" if risky else "Likely to stay", "", color),
                    unsafe_allow_html=True)
        st.markdown(f'<div class="pbar"><div class="pbar-fill" style="width:{min(max(p, 0), 1) * 100:.1f}%;'
                    f'background:{color}"></div></div>', unsafe_allow_html=True)
        if risky:
            st.markdown(f'<div class="msg" style="background:#FDECEC;color:#9B2C2C;border:1px solid {RED};">'
                        'High risk: consider a deposit policy or a reminder call.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="msg" style="background:#DDF5F1;color:#0B6B60;border:1px solid {TEAL};">'
                        'Low risk of cancellation.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sec">Model performance (test set, threshold = {m["threshold"]:.2f})</div>',
                unsafe_allow_html=True)
    kpi_row([("Accuracy", f"{m['accuracy']:.3f}"), ("Precision", f"{m['precision']:.3f}"),
             ("Recall", f"{m['recall']:.3f}"), ("F1", f"{m['f1']:.3f}"), ("ROC-AUC", f"{m['roc_auc']:.3f}")])
    st.markdown(f'<div class="note">Baseline accuracy (always predict "not canceled"): {m["baseline"]:.3f}. '
                f'The threshold was lowered from 0.50 to {m["threshold"]:.2f} to catch more cancellations '
                f'(higher recall).</div>', unsafe_allow_html=True)

with tab_km:
    m = MET["kmeans"]
    prof = pd.DataFrame(m["profile"])
    current = res["cluster_name"] if res else None

    st.markdown('<div class="sec">Booking segment</div>', unsafe_allow_html=True)
    if res:
        desc = SEGMENT_NOTES.get(current, "")
        st.markdown(kpi("Segment", f"Cluster {res['cluster']}: {current}", desc, TEAL), unsafe_allow_html=True)
        if not st.session_state.get("used_own_adr"):
            st.markdown('<div class="note">ADR was taken from the Linear model prediction.</div>',
                        unsafe_allow_html=True)

    st.markdown(f'<div class="sec">Segment profiles (k = {m["k"]}, silhouette = {m["silhouette"]:.3f})</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown(hbar_chart("Cancellation rate by segment", prof, "cancel_rate",
                           lambda v: f"{v:.0%}", current), unsafe_allow_html=True)
    c2.markdown(hbar_chart("Average ADR by segment", prof, "avg_adr",
                           lambda v: f"{v:.0f}", current), unsafe_allow_html=True)

    show = prof[["cluster_name", "bookings", "share_pct", "avg_lead_time", "avg_adr",
                 "avg_nights", "avg_guests", "avg_requests", "cancel_rate"]].rename(columns={
        "cluster_name": "Segment", "bookings": "Bookings", "share_pct": "Share %",
        "avg_lead_time": "Avg lead time", "avg_adr": "Avg ADR", "avg_nights": "Avg nights",
        "avg_guests": "Avg guests", "avg_requests": "Avg requests", "cancel_rate": "Cancel rate"})
    st.markdown(table_html(show, current), unsafe_allow_html=True)
    st.markdown('<div class="note" style="margin-top:.6rem;">Silhouette is below 0.25, so segments overlap a little: '
                'treat them as descriptive booking types, not sharply separated groups.</div>',
                unsafe_allow_html=True)

with tab_batch:
    render_batch_tab()

st.markdown(
    '<div class="card"><div class="card-title">Notes &amp; limitations</div><ul>'
    '<li><b>required_car_parking_spaces</b> is usually recorded at arrival, and <b>booking_changes</b> happens '
    'after booking, so both are only partly known at booking time.</li>'
    '<li><b>deposit_type = Non Refund</b> shows a very high cancellation rate in this dataset '
    '(a known data artifact).</li>'
    '<li>K-Means segments overlap (silhouette ≈ 0.2).</li>'
    '<li>Predictions are statistical estimates, and the model is sensitive to country, agent and special requests.</li>'
    '</ul></div>', unsafe_allow_html=True)