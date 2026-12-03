from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import hashlib
import hmac
import os

# -------------------------------------------------------------------------
# Login Gate (Username & Password)
# -------------------------------------------------------------------------
# Set credentials via environment variables or Streamlit secrets, with a fallback for local dev
AUTH_USERNAME = os.environ.get("APP_USERNAME", "admin")
_DEFAULT_PASS_HASH = hashlib.sha256("czechbank123".encode("utf-8")).hexdigest()
AUTH_PASSWORD_HASH = os.environ.get("APP_PASSWORD_HASH", _DEFAULT_PASS_HASH)


def _hash_password(plain: str) -> str:
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def _verify_credentials(user_in: str, pass_in: str) -> bool:
    user_ok = hmac.compare_digest(user_in.strip(), AUTH_USERNAME)
    pass_ok = hmac.compare_digest(_hash_password(pass_in), AUTH_PASSWORD_HASH)
    return user_ok and pass_ok


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "auth_user" not in st.session_state:
    st.session_state.auth_user = ""

if not st.session_state.authenticated:
    st.markdown(
        """
        <style>
        .login-card {
            max-width: 420px;
            margin: 60px auto 12px auto;
            background: rgba(20, 27, 45, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 28px 28px 20px 28px;
        }
        .login-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 6px;
        }
        .login-sub {
            font-size: 0.9rem;
            color: #94a3b8;
            margin-bottom: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([1, 1.3, 1])
    with mid_col:
        st.markdown(
            """
            <div class="login-card">
                <div class="login-title">🔐 Sign In</div>
                <div class="login-sub">Enter your username and password to access Czech Bank Analytics.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            username_input = st.text_input("Username", placeholder="Enter username", key="login_user_input")
            password_input = st.text_input("Password", type="password", placeholder="Enter password", key="login_pass_input")
            submitted = st.form_submit_button("Log In", type="primary", use_container_width=True)

        if submitted:
            if _verify_credentials(username_input, password_input):
                st.session_state.authenticated = True
                st.session_state.auth_user = username_input.strip()
                st.rerun()
            else:
                st.error("Invalid username or password.")

    st.stop()

# Optional logout button in sidebar once signed in
with st.sidebar:
    st.caption(f"Signed in as **{st.session_state.auth_user}**")
    if st.button("Log Out", key="logout_btn", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.auth_user = ""
        st.rerun()

st.set_page_config(
    page_title="Czech Bank Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"


@st.cache_data(show_spinner="Loading Parquet tables...")
def load_parquet_data(data_path: Path) -> dict[str, pd.DataFrame]:
    names = ["accounts", "districts", "loans", "client", "trans", "disp", "orders", "card", "rfm"]
    loaded: dict[str, pd.DataFrame] = {}
    for name in names:
        fp = data_path / f"{name}.parquet"
        if fp.exists():
            loaded[name] = pd.read_parquet(fp)
    return loaded


def parse_any_date(series: pd.Series) -> pd.Series:
    """Parse date columns cleanly whether datetime, string, or YYMMDD."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().sum() == 0:
        dt = pd.to_datetime(series.astype(str).str.strip(), format="%y%m%d", errors="coerce")
    return dt


def parse_account_month(series: pd.Series) -> pd.Series:
    """Return full month names from ACCOUNT_DATE."""
    return parse_any_date(series).dt.month_name()


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name (case-insensitive) from candidates."""
    upper_map = {c.upper(): c for c in df.columns}
    for cand in candidates:
        if cand.upper() in upper_map:
            return upper_map[cand.upper()]
    return None


def format_k(val: float, decimals: int = 2) -> str:
    if pd.isna(val):
        return "0"
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.{decimals}f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.{decimals}f}K"
    return f"{val:,.{decimals}f}"


def style_chart(fig, height: int = 400, x_title: str | None = None, y_title: str | None = None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(t=45, b=45, l=45, r=35),
        font=dict(size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title, showgrid=False)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


# ---------------------------------------------------------
# Left Sidebar: Dashboard Switcher Only
# ---------------------------------------------------------
st.sidebar.markdown("## 🏦 CZECH")
st.sidebar.markdown("### Dashboards")

PAGES = [
    "Account Overview & District Analysis",
    "RFM Segmentation & Loan Analysis",
    "Standing orders Analysis",
    "Transactions & Credit cards Analysis",
    "Default Predictor",
    "EWS default warning system"
]

selected_page = st.sidebar.radio(
    "Dashboard Pages",
    PAGES,
    key="active_dashboard_page",
)
tables = load_parquet_data(DATA_DIR)
accounts = tables.get("accounts", pd.DataFrame()).copy()
districts = tables.get("districts", pd.DataFrame()).copy()

if accounts.empty or districts.empty:
    st.error(f"Could not find `accounts.parquet` and `districts.parquet` in `{DATA_DIR}`.")
    st.stop()

acc_df = accounts.merge(
    districts,
    on="DISTRICT_ID",
    how="left",
    suffixes=("", "_DIST"),
)
acc_df["_MONTH_NAME"] = parse_account_month(acc_df["ACCOUNT_DATE"])

months_order = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

if "month_slicer" not in st.session_state:
    st.session_state["month_slicer"] = []
if "rfm_month_slicer" not in st.session_state:
    st.session_state["rfm_month_slicer"] = []


def clear_all_slicers():
    st.session_state["month_slicer"] = []
    st.session_state["rfm_month_slicer"] = []


# ---------------------------------------------------------
# Page 1: Account Overview & District Analysis
# ---------------------------------------------------------
if selected_page == "Account Overview & District Analysis":
    top_title, top_slicer, top_clear = st.columns([4.2, 4.3, 1.5], vertical_alignment="center")
    with top_title:
        st.markdown("## Account Overview & District Analysis")
    with top_slicer:
        chosen_months = st.multiselect(
            "Month",
            options=months_order,
            key="month_slicer",
            placeholder="All Months",
        )
    with top_clear:
        st.button("Clear all slicers", use_container_width=True, on_click=clear_all_slicers)

    st.divider()

    filter_sig = "_".join(chosen_months) if chosen_months else "ALL"

    filtered_acc = acc_df.copy()
    if chosen_months:
        filtered_acc = filtered_acc[filtered_acc["_MONTH_NAME"].isin(chosen_months)]

    # KPI Row
    k1, k2 = st.columns(2)
    total_accounts_val = filtered_acc["ACCOUNT_ID"].nunique()
    total_districts_val = (
        filtered_acc["DISTRICT_ID"].nunique()
        if chosen_months
        else districts["DISTRICT_ID"].nunique()
    )
    k1.metric("Total Accounts", f"{total_accounts_val:,}")
    k2.metric("Total Districts", f"{total_districts_val:,}")

    st.divider()

    # Row 1: Recorded crimes per region in 1995 & 1996
    st.subheader("Recorded crimes per region in 1995 & 1996")
    crime_df = (
        districts.groupby("REGION_NAME", as_index=False)[
            ["CRIMES_COMMITTED_1995", "CRIMES_COMMITTED_1996"]
        ]
        .sum()
        .sort_values("CRIMES_COMMITTED_1996", ascending=False)
    )
    crime_long = crime_df.melt(
        id_vars="REGION_NAME",
        value_vars=["CRIMES_COMMITTED_1995", "CRIMES_COMMITTED_1996"],
        var_name="Year",
        value_name="Crimes",
    )
    crime_long["Year"] = crime_long["Year"].replace({
        "CRIMES_COMMITTED_1995": "Crimes committed 1995",
        "CRIMES_COMMITTED_1996": "Crimes committed 1996",
    })
    fig_crime = px.bar(
        crime_long,
        x="REGION_NAME",
        y="Crimes",
        color="Year",
        barmode="group",
        text="Crimes",
        color_discrete_map={
            "Crimes committed 1995": "#0088ff",
            "Crimes committed 1996": "#0b2c7a",
        },
    )
    fig_crime.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
    fig_crime = style_chart(fig_crime, height=400, x_title="Region", y_title="Total Recorded Crimes")
    st.plotly_chart(fig_crime, use_container_width=True, key=f"crime_{filter_sig}")

    st.divider()

    # Row 2: Municipalities count by Region
    st.subheader("Municipalities count by Region")
    muni_cols = [
        "MUNICIPALITIES_UNDER_499",
        "MUNICIPALITIES_500_TO_1999",
        "MUNICIPALITIES_2000_TO_9999",
        "MUNICIPALITIES_OVER_10000",
    ]
    muni_grp = districts.groupby("REGION_NAME", as_index=False)[muni_cols].sum()
    muni_grp["_TOTAL"] = muni_grp[muni_cols].sum(axis=1)
    muni_grp = muni_grp.sort_values("_TOTAL", ascending=True)

    muni_long = muni_grp.melt(
        id_vars=["REGION_NAME", "_TOTAL"],
        value_vars=muni_cols,
        var_name="Size Bracket",
        value_name="Municipalities",
    )
    muni_long["Size Bracket"] = muni_long["Size Bracket"].replace({
        "MUNICIPALITIES_UNDER_499": "Under 499",
        "MUNICIPALITIES_500_TO_1999": "500 to 1999",
        "MUNICIPALITIES_2000_TO_9999": "2000 to 9999",
        "MUNICIPALITIES_OVER_10000": "Above 10000",
    })
    muni_long["SEG_LABEL"] = muni_long["Municipalities"].apply(
        lambda v: f"{int(v):,}" if v >= 45 else ""
    )

    fig_muni = px.bar(
        muni_long,
        x="Municipalities",
        y="REGION_NAME",
        color="Size Bracket",
        orientation="h",
        barmode="stack",
        text="SEG_LABEL",
        custom_data=["Size Bracket", "Municipalities", "_TOTAL"],
        color_discrete_sequence=["#0088ff", "#0b2c7a", "#f26522", "#8b5cf6"],
    )
    fig_muni.update_traces(
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{y}</b><br>%{customdata[0]}: %{customdata[1]:,}<br>Region Total: %{customdata[2]:,}<extra></extra>",
    )

    for _, row in muni_grp.iterrows():
        tot_val = int(row["_TOTAL"])
        fig_muni.add_annotation(
            x=tot_val,
            y=row["REGION_NAME"],
            text=f"  <b>{tot_val:,}</b>",
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font=dict(size=12, color="#e2e8f0"),
        )

    max_muni_x = int(muni_grp["_TOTAL"].max()) if not muni_grp.empty else 1500
    fig_muni = style_chart(fig_muni, height=430, x_title="Municipality Count", y_title="Region")
    fig_muni.update_xaxes(showgrid=True, gridcolor="#334155", range=[0, max_muni_x * 1.08])
    st.plotly_chart(fig_muni, use_container_width=True, key=f"muni_{filter_sig}")

    st.divider()

    # Row 3: Total Accounts by Statement Issuance Frequency (Month-filtered)
    st.subheader("Total Accounts by Statement Issuance Frequency")
    if filtered_acc.empty:
        st.info("No accounts match the selected month(s).")
    else:
        freq_df = (
            filtered_acc["FREQUENCY_ENGLISH"]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
            .reset_index()
        )
        freq_df.columns = ["Frequency", "Accounts"]
        fig_donut = px.pie(
            freq_df,
            names="Frequency",
            values="Accounts",
            hole=0.55,
            color_discrete_sequence=["#0088ff", "#0b2c7a", "#f26522", "#60a5fa"],
        )
        fig_donut.update_traces(
            texttemplate="%{label}<br>%{value:,} (%{percent})",
            textposition="outside",
            sort=False,
            direction="clockwise",
            rotation=90,
            pull=[0, 0.02, 0.05] if len(freq_df) >= 3 else 0,
        )
        fig_donut.update_layout(
            template="plotly_white",
            height=450,
            margin=dict(t=40, b=70, l=80, r=80),
            font=dict(size=12),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.12,
                xanchor="center",
                x=0.5,
                title_text="",
            ),
        )
        st.plotly_chart(fig_donut, use_container_width=True, key=f"freq_{filter_sig}")

    st.divider()

    # Row 4: Total accounts by District (Top 15) (Month-filtered)
    st.subheader("Total accounts by District (Top 15)")
    if filtered_acc.empty:
        st.info("No accounts match the selected month(s).")
    else:
        top_dist = (
            filtered_acc.groupby("DISTRICT_NAME", as_index=False)["ACCOUNT_ID"]
            .count()
            .rename(columns={"ACCOUNT_ID": "Accounts"})
            .sort_values("Accounts", ascending=False)
            .head(15)
        )
        fig_top_d = px.bar(
            top_dist,
            x="DISTRICT_NAME",
            y="Accounts",
            text="Accounts",
            color_discrete_sequence=["#0088ff"],
        )
        fig_top_d.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        fig_top_d = style_chart(fig_top_d, height=420, x_title="District", y_title="Total Accounts")
        fig_top_d.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_top_d, use_container_width=True, key=f"top_dist_{filter_sig}")

    st.divider()

    # Row 5: Total Accounts by Region (Month-filtered)
    st.subheader("Total Accounts by Region")
    if filtered_acc.empty:
        st.info("No accounts match the selected month(s).")
    else:
        reg_acc = (
            filtered_acc.groupby("REGION_NAME", as_index=False)["ACCOUNT_ID"]
            .count()
            .rename(columns={"ACCOUNT_ID": "Accounts"})
            .sort_values("Accounts", ascending=True)
        )
        fig_reg_a = px.bar(
            reg_acc,
            x="Accounts",
            y="REGION_NAME",
            orientation="h",
            text="Accounts",
            color_discrete_sequence=["#0088ff"],
        )
        fig_reg_a.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        fig_reg_a = style_chart(fig_reg_a, height=400, x_title="Total Accounts", y_title="Region")
        fig_reg_a.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
        st.plotly_chart(fig_reg_a, use_container_width=True, key=f"reg_acc_{filter_sig}")

    st.divider()

    # Row 6 (Split): Average Salary per District (Top 15) | Average Entrepreneurs per 1000 by Region
    left_half, right_half = st.columns([1, 1], gap="large")

    with left_half:
        st.subheader("Average Salary per District (Top 15)")
        if "DISTRICT_NAME" in districts.columns and "AVERAGE_SALARY" in districts.columns:
            sal_df = (
                districts.assign(_SAL=pd.to_numeric(districts["AVERAGE_SALARY"], errors="coerce"))
                .dropna(subset=["_SAL"])
                .groupby("DISTRICT_NAME", as_index=False)["_SAL"]
                .mean()
                .sort_values("_SAL", ascending=False)
                .head(15)
            )
            sal_df["SAL_K"] = sal_df["_SAL"].apply(lambda v: f"{v / 1000:.1f}K")

            fig_sal_d = px.bar(
                sal_df,
                x="DISTRICT_NAME",
                y="_SAL",
                text="SAL_K",
                color_discrete_sequence=["#0088ff"],
            )
            fig_sal_d.update_traces(
                texttemplate="%{text}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Average Salary: %{y:,.0f} (%{text})<extra></extra>",
            )
            max_sal = float(sal_df["_SAL"].max()) if not sal_df.empty else 15000.0
            fig_sal_d = style_chart(
                fig_sal_d,
                height=420,
                x_title="District",
                y_title="Average Salary",
            )
            fig_sal_d.update_xaxes(tickangle=-35)
            fig_sal_d.update_yaxes(range=[0, max_sal * 1.15])
            st.plotly_chart(fig_sal_d, use_container_width=True, key=f"sal_top15_{filter_sig}")
        else:
            st.info("`DISTRICT_NAME` or `AVERAGE_SALARY` not found in `districts.parquet`.")

    with right_half:
        st.subheader("Average Entrepreneurs per 1000 by Region")
        if "REGION_NAME" in districts.columns and "NUMBER_OF_ENTREPRENEURS_PER_1000" in districts.columns:
            ent_df = (
                districts.assign(
                    _ENT=pd.to_numeric(districts["NUMBER_OF_ENTREPRENEURS_PER_1000"], errors="coerce")
                )
                .dropna(subset=["_ENT"])
                .groupby("REGION_NAME", as_index=False)["_ENT"]
                .mean()
                .sort_values("_ENT", ascending=True)
            )
            ent_df["ENT_FMT"] = ent_df["_ENT"].apply(lambda v: f"{v:.2f}")

            fig_ent_r = px.bar(
                ent_df,
                x="_ENT",
                y="REGION_NAME",
                orientation="h",
                text="ENT_FMT",
                color_discrete_sequence=["#0088ff"],
            )
            fig_ent_r.update_traces(
                texttemplate="%{text}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Average Entrepreneurs per 1000: %{x:.2f}<extra></extra>",
            )
            max_ent = float(ent_df["_ENT"].max()) if not ent_df.empty else 200.0
            fig_ent_r = style_chart(
                fig_ent_r,
                height=420,
                x_title="Average Entrepreneurs per 1000",
                y_title="Region",
            )
            fig_ent_r.update_xaxes(showgrid=True, gridcolor="#334155", range=[0, max_ent * 1.15])
            st.plotly_chart(fig_ent_r, use_container_width=True, key=f"ent_reg_{filter_sig}")
        else:
            st.info("`REGION_NAME` or `NUMBER_OF_ENTREPRENEURS_PER_1000` not found in `districts.parquet`.")

    st.divider()

    # Row 7 (Split): Unemployment Rate (1995 & 1996) | Average Salary by Region (Funnel)
    unemp_left, unemp_right = st.columns([1, 1], gap="large")

    with unemp_left:
        st.subheader("Unemployment Rate (1995 & 1996)")
        if "UNEMPLOYMENT_RATE_1995" in districts.columns and "UNEMPLOYMENT_RATE_1996" in districts.columns:
            u95 = pd.to_numeric(districts["UNEMPLOYMENT_RATE_1995"], errors="coerce").dropna().sum()
            u96 = pd.to_numeric(districts["UNEMPLOYMENT_RATE_1996"], errors="coerce").dropna().sum()
            unemp_df = pd.DataFrame({
                "Year": ["1995", "1996"],
                "UnemploymentRate": [u95, u96],
            })

            fig_unemp = px.pie(
                unemp_df,
                names="Year",
                values="UnemploymentRate",
                color="Year",
                color_discrete_map={
                    "1995": "#0088ff",
                    "1996": "#0b2c7a",
                },
            )
            fig_unemp.update_traces(
                texttemplate="%{percent:.2%}",
                textposition="outside",
                sort=False,
                direction="clockwise",
                rotation=0,
                marker=dict(line=dict(color="#64748b", width=1.5)),
                hovertemplate="<b>Year %{label}</b><br>Share: %{percent:.2%}<br>Sum of District Rates: %{value:.2f}<extra></extra>",
            )
            fig_unemp.update_layout(
                template="plotly_white",
                height=440,
                margin=dict(t=40, b=75, l=90, r=90),
                font=dict(size=12),
                legend=dict(
                    title_text="Year",
                    orientation="h",
                    yanchor="top",
                    y=-0.12,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_unemp, use_container_width=True, key=f"unemp_1995_1996_{filter_sig}")
        else:
            st.info("`UNEMPLOYMENT_RATE_1995` or `UNEMPLOYMENT_RATE_1996` not found in `districts.parquet`.")

    with unemp_right:
        st.subheader("Average Salary by Region")
        if "REGION_NAME" in districts.columns and "AVERAGE_SALARY" in districts.columns:
            sal_reg_df = (
                districts.assign(_SAL=pd.to_numeric(districts["AVERAGE_SALARY"], errors="coerce"))
                .dropna(subset=["_SAL"])
                .groupby("REGION_NAME", as_index=False)["_SAL"]
                .mean()
                .sort_values("_SAL", ascending=False)
                .reset_index(drop=True)
            )
            sal_reg_df["SAL_K"] = sal_reg_df["_SAL"].apply(lambda v: f"{v / 1000:.2f}K")

            fig_sal_r = px.funnel(
                sal_reg_df,
                x="_SAL",
                y="REGION_NAME",
                text="SAL_K",
                color_discrete_sequence=["#0088ff"],
            )
            fig_sal_r.update_traces(
                texttemplate="%{text}",
                textposition="inside",
                textfont=dict(color="white", size=12),
                marker=dict(line=dict(color="#38bdf8", width=1)),
                hovertemplate="<b>%{y}</b><br>Average Salary: %{x:,.0f} (%{text})<extra></extra>",
            )
            fig_sal_r = style_chart(
                fig_sal_r,
                height=440,
                x_title="Average Salary",
                y_title="Region",
            )
            fig_sal_r.update_xaxes(showticklabels=False, showgrid=False)
            fig_sal_r.update_yaxes(showgrid=False)
            st.plotly_chart(fig_sal_r, use_container_width=True, key=f"sal_reg_{filter_sig}")
        else:
            st.info("`REGION_NAME` or `AVERAGE_SALARY` not found in `districts.parquet`.")

    st.divider()

    # Row 8: Customer Acquisition per month (Month-filtered)
    st.subheader("Customer Acquisition per month")
    if filtered_acc.empty:
        st.info("No accounts match the selected month(s).")
    else:
        acq_dt = parse_any_date(filtered_acc["ACCOUNT_DATE"])
        acq_df = (
            filtered_acc.assign(_YM=acq_dt.dt.to_period("M"))
            .dropna(subset=["_YM"])
            .groupby("_YM", as_index=False)["ACCOUNT_ID"]
            .count()
            .rename(columns={"ACCOUNT_ID": "Accounts"})
            .sort_values("_YM")
        )
        acq_df["_DATE"] = acq_df["_YM"].dt.to_timestamp()
        acq_df["_YM_STR"] = acq_df["_YM"].astype(str)

        n_pts = len(acq_df)
        labels = []
        for idx, val in enumerate(acq_df["Accounts"]):
            is_extrema = (
                (
                    idx > 0
                    and idx < n_pts - 1
                    and (
                        (val >= acq_df["Accounts"].iloc[idx - 1] and val > acq_df["Accounts"].iloc[idx + 1])
                        or (val <= acq_df["Accounts"].iloc[idx - 1] and val < acq_df["Accounts"].iloc[idx + 1])
                    )
                )
                and (
                    idx % 3 == 0
                    or val >= acq_df["Accounts"].quantile(0.85)
                    or val <= acq_df["Accounts"].quantile(0.15)
                )
            )
            if idx in (0, n_pts - 1) or is_extrema:
                labels.append(f"{int(val):,}")
            else:
                labels.append("")
        acq_df["_LABEL"] = labels

        fig_acq = px.line(
            acq_df,
            x="_DATE",
            y="Accounts",
            markers=True,
            text="_LABEL",
            custom_data=["_YM_STR", "Accounts"],
            color_discrete_sequence=["#0088ff"],
        )
        fig_acq.update_traces(
            line=dict(width=2.5, color="#0088ff"),
            marker=dict(size=7, color="#0088ff", line=dict(color="#1e293b", width=1.2)),
            textposition="top center",
            textfont=dict(size=11, color="#cbd5e1"),
            cliponaxis=False,
            hovertemplate="<b>%{customdata[0]}</b><br>Accounts: %{customdata[1]:,}<extra></extra>",
        )
        max_acq = float(acq_df["Accounts"].max()) if not acq_df.empty else 150.0
        fig_acq = style_chart(
            fig_acq,
            height=420,
            x_title="Year",
            y_title="Accounts",
        )
        fig_acq.update_xaxes(
            dtick="M12",
            tickformat="%Y",
            showgrid=True,
            gridcolor="#334155",
            griddash="dot",
        )
        fig_acq.update_yaxes(
            showgrid=True,
            gridcolor="#334155",
            griddash="dot",
            range=[0, max_acq * 1.15],
        )
        st.plotly_chart(fig_acq, use_container_width=True, key=f"cust_acq_{filter_sig}")

    st.divider()

    # Row 9: YoY Crime % Change (1996 vs 1995) by Region Name
    st.subheader("YoY Crime % Change (1996 vs 1995) by Region Name")
    if (
        "REGION_NAME" in districts.columns
        and "CRIMES_COMMITTED_1995" in districts.columns
        and "CRIMES_COMMITTED_1996" in districts.columns
    ):
        yoy_df = districts.groupby("REGION_NAME", as_index=False)[
            ["CRIMES_COMMITTED_1995", "CRIMES_COMMITTED_1996"]
        ].sum()
        yoy_df["YOY_CHANGE"] = (
            (yoy_df["CRIMES_COMMITTED_1996"] - yoy_df["CRIMES_COMMITTED_1995"])
            / yoy_df["CRIMES_COMMITTED_1995"].replace(0, pd.NA)
        )
        yoy_df = yoy_df.dropna(subset=["YOY_CHANGE"]).sort_values("YOY_CHANGE", ascending=True)
        yoy_df["YOY_FMT"] = yoy_df["YOY_CHANGE"].apply(lambda v: f"{v:.2f}")

        fig_yoy = px.bar(
            yoy_df,
            x="YOY_CHANGE",
            y="REGION_NAME",
            orientation="h",
            text="YOY_FMT",
            custom_data=["CRIMES_COMMITTED_1995", "CRIMES_COMMITTED_1996", "YOY_FMT"],
            color_discrete_sequence=["#0088ff"],
        )
        fig_yoy.update_traces(
            texttemplate="%{text}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "1995 Crimes: %{customdata[0]:,.0f}<br>"
                "1996 Crimes: %{customdata[1]:,.0f}<br>"
                "YoY Change: %{customdata[2]}<extra></extra>"
            ),
        )
        min_yoy = float(yoy_df["YOY_CHANGE"].min()) if not yoy_df.empty else -0.1
        max_yoy = float(yoy_df["YOY_CHANGE"].max()) if not yoy_df.empty else 0.2
        pad_x = max(abs(min_yoy), abs(max_yoy)) * 0.25

        fig_yoy = style_chart(
            fig_yoy,
            height=420,
            x_title="YoY Crime % Change (1996 vs 1995)",
            y_title="Region Name",
        )
        fig_yoy.update_xaxes(
            tickformat=".2f",
            showgrid=True,
            gridcolor="#334155",
            griddash="dot",
            zeroline=True,
            zerolinecolor="#64748b",
            range=[min_yoy - pad_x, max_yoy + pad_x],
        )
        fig_yoy.update_yaxes(showgrid=False)
        st.plotly_chart(fig_yoy, use_container_width=True, key=f"yoy_crime_{filter_sig}")
    else:
        st.info("Required crime or region columns not found in `districts.parquet`.")


# ---------------------------------------------------------
# Page 2: RFM Segmentation & Loan Analysis 1 (Slicers & KPIs)
# ---------------------------------------------------------
elif selected_page == "RFM Segmentation & Loan Analysis":
    top_title, top_slicer, top_clear = st.columns([4.2, 4.3, 1.5], vertical_alignment="center")
    with top_title:
        st.markdown("## RFM Segmentation & Loan Analysis")
    with top_slicer:
        chosen_rfm_months = st.multiselect(
            "Month",
            options=months_order,
            key="rfm_month_slicer",
            placeholder="All Months",
        )
    with top_clear:
        st.button("Clear all slicers", use_container_width=True, on_click=clear_all_slicers)

    st.divider()

    loans_df = tables.get("loans", pd.DataFrame()).copy()
    trans_df = tables.get("trans", pd.DataFrame()).copy()

    filtered_loans = loans_df.copy()
    if chosen_rfm_months and "DATE" in filtered_loans.columns:
        loan_months = parse_any_date(filtered_loans["DATE"]).dt.month_name()
        filtered_loans = filtered_loans[loan_months.isin(chosen_rfm_months)]

    filtered_trans = trans_df.copy()
    if chosen_rfm_months and "DATE" in filtered_trans.columns:
        trans_months = parse_any_date(filtered_trans["DATE"]).dt.month_name()
        filtered_trans = filtered_trans[trans_months.isin(chosen_rfm_months)]

    # KPI 1: Average monthly payment
    avg_monthly_pmt = (
        pd.to_numeric(filtered_loans["MONTHLY_PAYMENTS"], errors="coerce").dropna().mean()
        if not filtered_loans.empty and "MONTHLY_PAYMENTS" in filtered_loans.columns
        else 0.0
    )

    # KPI 2: Average Balance (from transactions)
    avg_balance = (
        pd.to_numeric(filtered_trans["BALANCE"], errors="coerce").dropna().mean()
        if not filtered_trans.empty and "BALANCE" in filtered_trans.columns
        else 0.0
    )

    # KPI 3: Average loan amount
    avg_loan_amt = (
        pd.to_numeric(filtered_loans["AMOUNT"], errors="coerce").dropna().mean()
        if not filtered_loans.empty and "AMOUNT" in filtered_loans.columns
        else 0.0
    )

    # KPI 4: Total defaults (from IS_DEFAULT_OR_DEBT_FLAG)
    if not filtered_loans.empty and "IS_DEFAULT_OR_DEBT_FLAG" in filtered_loans.columns:
        flag_series = filtered_loans["IS_DEFAULT_OR_DEBT_FLAG"]
        flag_num = pd.to_numeric(flag_series, errors="coerce")
        if flag_num.notna().any():
            total_defaults = int((flag_num.fillna(0) != 0).sum())
        else:
            flag_str = flag_series.astype(str).str.strip().str.upper()
            total_defaults = int(flag_str.isin(["1", "TRUE", "YES", "Y", "DEFAULT", "DEBT"]).sum())
    else:
        total_defaults = 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average monthly payment", format_k(float(avg_monthly_pmt or 0.0), decimals=2))
    k2.metric("Average Balance", format_k(float(avg_balance or 0.0), decimals=2))
    k3.metric("Average loan amount", format_k(float(avg_loan_amt or 0.0), decimals=2))
    k4.metric("Total defaults", f"{total_defaults:,}")


    st.divider()

    rfm_filter_sig = "_".join(chosen_rfm_months) if chosen_rfm_months else "ALL"
    rfm_df = tables.get("rfm", pd.DataFrame()).copy()

    rfm_acc_col = find_col(rfm_df, ["ACCOUNT_ID"]) if not rfm_df.empty else None
    rfm_seg_col = find_col(rfm_df, ["rfm_segment", "RFM_SEGMENT"]) if not rfm_df.empty else None
    rfm_mon_col = find_col(rfm_df, ["monetary", "MONETARY"]) if not rfm_df.empty else None
    rfm_dt_col = find_col(rfm_df, ["last_txn_date", "LAST_TXN_DATE"]) if not rfm_df.empty else None

    rfm_mon_df = rfm_df.copy()
    if chosen_rfm_months and not rfm_mon_df.empty and rfm_dt_col:
        rfm_months = parse_any_date(rfm_mon_df[rfm_dt_col]).dt.month_name()
        sub_mon = rfm_mon_df[rfm_months.isin(chosen_rfm_months)].copy()
        if not sub_mon.empty:
            rfm_mon_df = sub_mon

    loans_acc_col = find_col(filtered_loans, ["ACCOUNT_ID"]) if not filtered_loans.empty else None
    loans_amt_col = find_col(filtered_loans, ["AMOUNT"]) if not filtered_loans.empty else None

    loans_with_rfm = filtered_loans.copy()
    if (
        not loans_with_rfm.empty
        and not rfm_df.empty
        and loans_acc_col
        and rfm_acc_col
        and rfm_seg_col
    ):
        loans_with_rfm["_JOIN_ACC"] = loans_with_rfm[loans_acc_col].astype(str).str.strip()
        seg_lookup = (
            rfm_df[[rfm_acc_col, rfm_seg_col]]
            .dropna(subset=[rfm_acc_col])
            .assign(_JOIN_ACC=lambda d: d[rfm_acc_col].astype(str).str.strip())
            .drop_duplicates("_JOIN_ACC")[["_JOIN_ACC", rfm_seg_col]]
            .rename(columns={rfm_seg_col: "_RFM_SEG"})
        )
        loans_with_rfm = loans_with_rfm.merge(seg_lookup, on="_JOIN_ACC", how="left")

    rfm_row1_left, rfm_row1_right = st.columns([1, 1], gap="large")

    with rfm_row1_left:
        st.subheader("Average loan amount by RFM Segment")
        if "_RFM_SEG" in loans_with_rfm.columns and loans_amt_col:
            loan_seg_df = loans_with_rfm.assign(
                _SEG=loans_with_rfm["_RFM_SEG"].astype(str).str.strip(),
                _AMT=pd.to_numeric(loans_with_rfm[loans_amt_col], errors="coerce"),
            ).dropna(subset=["_AMT"])
            loan_seg_df = loan_seg_df[
                loan_seg_df["_SEG"].notna()
                & (loan_seg_df["_SEG"] != "")
                & (loan_seg_df["_SEG"].str.lower() != "nan")
            ]
            if loan_seg_df.empty:
                st.info("No matched RFM segment loan records for the current filter.")
            else:
                loan_seg_agg = (
                    loan_seg_df.groupby("_SEG", as_index=False)["_AMT"]
                    .mean()
                    .sort_values("_AMT", ascending=False)
                )
                loan_seg_agg["AMT_K"] = loan_seg_agg["_AMT"].apply(lambda v: f"{v / 1000:.0f}K")

                fig_loan_seg = px.bar(
                    loan_seg_agg,
                    x="_SEG",
                    y="_AMT",
                    text="AMT_K",
                    color_discrete_sequence=["#0088ff"],
                )
                fig_loan_seg.update_traces(
                    texttemplate="%{text}",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{x}</b><br>Average Loan Amount: %{y:,.0f} (%{text})<extra></extra>",
                )
                max_lseg = float(loan_seg_agg["_AMT"].max())
                fig_loan_seg = style_chart(
                    fig_loan_seg,
                    height=430,
                    x_title="RFM Segment",
                    y_title="Average loan amount",
                )
                fig_loan_seg.update_yaxes(showgrid=True, gridcolor="#334155", range=[0, max_lseg * 1.16])
                st.plotly_chart(fig_loan_seg, use_container_width=True, key=f"rfm_avg_loan_{rfm_filter_sig}")
        else:
            st.info("Could not join `rfm_segment` with `loans` on `ACCOUNT_ID`.")

    with rfm_row1_right:
        st.subheader("Average of monetary by rfm_segment")
        if not rfm_mon_df.empty and rfm_seg_col and rfm_mon_col:
            mon_df = rfm_mon_df.assign(
                _SEG=rfm_mon_df[rfm_seg_col].astype(str).str.strip(),
                _MON=pd.to_numeric(rfm_mon_df[rfm_mon_col], errors="coerce"),
            ).dropna(subset=["_MON"])
            mon_df = mon_df[
                mon_df["_SEG"].notna()
                & (mon_df["_SEG"] != "")
                & (mon_df["_SEG"].str.lower() != "nan")
            ]
            if mon_df.empty:
                st.info("No monetary records available for the current filter.")
            else:
                mon_agg = (
                    mon_df.groupby("_SEG", as_index=False)["_MON"]
                    .mean()
                    .sort_values("_MON", ascending=False)
                    .reset_index(drop=True)
                )
                mon_agg["MON_FMT"] = mon_agg["_MON"].apply(lambda v: format_k(float(v), decimals=2))

                fig_mon_funnel = px.funnel(
                    mon_agg,
                    x="_MON",
                    y="_SEG",
                    text="MON_FMT",
                    color_discrete_sequence=["#0088ff"],
                )
                fig_mon_funnel.update_traces(
                    texttemplate="%{text}",
                    textposition="inside",
                    textfont=dict(color="white", size=12),
                    marker=dict(line=dict(color="#38bdf8", width=1)),
                    hovertemplate="<b>%{y}</b><br>Average Monetary: %{x:,.2f} (%{text})<extra></extra>",
                )
                fig_mon_funnel = style_chart(
                    fig_mon_funnel,
                    height=430,
                    x_title="",
                    y_title="",
                )
                fig_mon_funnel.update_xaxes(showticklabels=False, showgrid=False)
                fig_mon_funnel.update_yaxes(showgrid=False)
                st.plotly_chart(fig_mon_funnel, use_container_width=True, key=f"rfm_mon_funnel_{rfm_filter_sig}")
        else:
            st.info("`rfm.parquet` is missing or does not contain `rfm_segment` and `monetary`.")


    st.divider()

    # Second Chart Row: Avg Standing Orders by RFM Segment | Average of frequency by rfm_segment
    rfm_row2_left, rfm_row2_right = st.columns([1, 1], gap="large")

    with rfm_row2_left:
        st.subheader("Avg Standing Orders by RFM Segment")
        orders_df = tables.get("orders", pd.DataFrame()).copy()
        orders_acc_col = find_col(orders_df, ["ACCOUNT_ID"]) if not orders_df.empty else None
        order_id_col = (
            find_col(orders_df, ["ORDER_ID", "STANDING_ORDER_ID", "ID"])
            if not orders_df.empty
            else None
        )

        if not orders_df.empty and not rfm_df.empty and orders_acc_col and rfm_acc_col and rfm_seg_col:
            # Count standing orders per account (include 0-order accounts from rfm_df)
            if order_id_col:
                ord_counts = (
                    orders_df.dropna(subset=[orders_acc_col])
                    .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                    .groupby("_ACC", as_index=False)[order_id_col]
                    .nunique()
                    .rename(columns={order_id_col: "_ORD_CNT"})
                )
            else:
                ord_counts = (
                    orders_df.dropna(subset=[orders_acc_col])
                    .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                    .groupby("_ACC", as_index=False)
                    .size()
                    .rename(columns={"size": "_ORD_CNT"})
                )

            acc_seg_df = (
                rfm_df[[rfm_acc_col, rfm_seg_col]]
                .dropna(subset=[rfm_acc_col, rfm_seg_col])
                .assign(
                    _ACC=lambda d: d[rfm_acc_col].astype(str).str.strip(),
                    _SEG=lambda d: d[rfm_seg_col].astype(str).str.strip(),
                )
            )
            acc_seg_df = acc_seg_df[
                acc_seg_df["_SEG"].notna()
                & (acc_seg_df["_SEG"] != "")
                & (acc_seg_df["_SEG"].str.lower() != "nan")
            ].drop_duplicates("_ACC")

            ord_seg_df = acc_seg_df.merge(ord_counts, on="_ACC", how="left")
            ord_seg_df["_ORD_CNT"] = pd.to_numeric(ord_seg_df["_ORD_CNT"], errors="coerce").fillna(0.0)

            ord_seg_agg = (
                ord_seg_df.groupby("_SEG", as_index=False)["_ORD_CNT"]
                .mean()
                .sort_values("_ORD_CNT", ascending=True)
            )
            ord_seg_agg["ORD_FMT"] = ord_seg_agg["_ORD_CNT"].apply(lambda v: f"{v:.1f}")

            fig_ord_seg = px.bar(
                ord_seg_agg,
                x="_ORD_CNT",
                y="_SEG",
                orientation="h",
                text="ORD_FMT",
                color_discrete_sequence=["#0088ff"],
            )
            fig_ord_seg.update_traces(
                texttemplate="%{text}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Avg Standing Orders: %{x:.2f}<extra></extra>",
            )
            max_ord = float(ord_seg_agg["_ORD_CNT"].max()) if not ord_seg_agg.empty else 2.5
            fig_ord_seg = style_chart(
                fig_ord_seg,
                height=430,
                x_title="Avg Standing Orders",
                y_title="RFM Segment",
            )
            fig_ord_seg.update_xaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                range=[0, max_ord * 1.16],
            )
            fig_ord_seg.update_yaxes(showgrid=False)
            st.plotly_chart(fig_ord_seg, use_container_width=True, key=f"rfm_avg_orders_{rfm_filter_sig}")
        else:
            st.info("Could not join `orders.parquet` with `rfm.parquet` on `ACCOUNT_ID`.")

    with rfm_row2_right:
        st.subheader("Average of frequency by rfm segment")
        rfm_freq_col = find_col(rfm_df, ["frequency", "FREQUENCY"]) if not rfm_df.empty else None
        if not rfm_mon_df.empty and rfm_seg_col and rfm_freq_col:
            freq_df = rfm_mon_df.assign(
                _SEG=rfm_mon_df[rfm_seg_col].astype(str).str.strip(),
                _FREQ=pd.to_numeric(rfm_mon_df[rfm_freq_col], errors="coerce"),
            ).dropna(subset=["_FREQ"])
            freq_df = freq_df[
                freq_df["_SEG"].notna()
                & (freq_df["_SEG"] != "")
                & (freq_df["_SEG"].str.lower() != "nan")
            ]
            if freq_df.empty:
                st.info("No frequency records available for the current filter.")
            else:
                freq_agg = (
                    freq_df.groupby("_SEG", as_index=False)["_FREQ"]
                    .mean()
                    .sort_values("_FREQ", ascending=False)
                )
                freq_agg["FREQ_FMT"] = freq_agg["_FREQ"].apply(lambda v: f"{v:.2f}")

                fig_freq_seg = px.bar(
                    freq_agg,
                    x="_SEG",
                    y="_FREQ",
                    text="FREQ_FMT",
                    color_discrete_sequence=["#0088ff"],
                )
                fig_freq_seg.update_traces(
                    texttemplate="%{text}",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{x}</b><br>Average Frequency: %{y:.2f}<extra></extra>",
                )
                max_freq = float(freq_agg["_FREQ"].max()) if not freq_agg.empty else 200.0
                fig_freq_seg = style_chart(
                    fig_freq_seg,
                    height=430,
                    x_title="rfm_segment",
                    y_title="Average of frequency",
                )
                fig_freq_seg.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    range=[0, max_freq * 1.16],
                )
                st.plotly_chart(fig_freq_seg, use_container_width=True, key=f"rfm_avg_freq_{rfm_filter_sig}")
        else:
            st.info("`rfm.parquet` is missing or does not contain `rfm_segment` and `frequency`.")


    st.divider()

    # Third Chart Row: Loan Count and Loan Amount by Status (Left) | Next Chart (Right)
    rfm_row3_left, rfm_row3_right = st.columns([1, 1], gap="large")

    with rfm_row3_left:
        st.subheader("Loan Count and Loan Amount by Status")
        status_desc_col = find_col(filtered_loans, ["STATUS_DESCRIPTION", "STATUS_DESC", "STATUS"]) if not filtered_loans.empty else None
        status_code_col = find_col(filtered_loans, ["STATUS_CODE"]) if not filtered_loans.empty else None
        loan_id_col = find_col(filtered_loans, ["LOAN_ID"]) if not filtered_loans.empty else None

        if not filtered_loans.empty and loans_amt_col and (status_desc_col or status_code_col):
            st_df = filtered_loans.copy()
            if status_desc_col and status_code_col:
                st_df["_STATUS"] = (
                    st_df[status_desc_col]
                    .fillna(st_df[status_code_col])
                    .astype(str)
                    .str.strip()
                )
            elif status_desc_col:
                st_df["_STATUS"] = st_df[status_desc_col].astype(str).str.strip()
            else:
                st_df["_STATUS"] = st_df[status_code_col].astype(str).str.strip()

            st_df["_AMT"] = pd.to_numeric(st_df[loans_amt_col], errors="coerce").fillna(0.0)
            st_df = st_df[st_df["_STATUS"] != ""]

            if st_df.empty:
                st.info("No loan status records available for the current filter.")
            else:
                if loan_id_col:
                    status_agg = st_df.groupby("_STATUS", as_index=False).agg(
                        **{
                            "Loan Count": (loan_id_col, "nunique"),
                            "Loan Amount": ("_AMT", "sum"),
                        }
                    )
                else:
                    status_agg = st_df.groupby("_STATUS", as_index=False).agg(
                        **{
                            "Loan Count": ("_AMT", "count"),
                            "Loan Amount": ("_AMT", "sum"),
                        }
                    )

                status_agg = status_agg.sort_values("Loan Amount", ascending=False)
                status_long = status_agg.melt(
                    id_vars="_STATUS",
                    value_vars=["Loan Count", "Loan Amount"],
                    var_name="Metric",
                    value_name="Value",
                )
                status_long["_VAL_PLOT"] = status_long["Value"].where(status_long["Value"] > 0, 1)
                status_long["_VAL_LBL"] = status_long["Value"].apply(lambda v: f"{int(round(v)):d}")

                fig_loan_status = px.bar(
                    status_long,
                    x="_STATUS",
                    y="_VAL_PLOT",
                    color="Metric",
                    barmode="group",
                    text="_VAL_LBL",
                    custom_data=["Metric", "Value"],
                    color_discrete_map={
                        "Loan Count": "#0088ff",
                        "Loan Amount": "#0b2c7a",
                    },
                )
                fig_loan_status.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{x}</b><br>%{customdata[0]}: %{customdata[1]:,.0f}<extra></extra>",
                )
                fig_loan_status = style_chart(
                    fig_loan_status,
                    height=440,
                    x_title="Status",
                    y_title="Loan Count & Amount",
                )
                fig_loan_status.update_yaxes(
                    type="log",
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                )
                st.plotly_chart(
                    fig_loan_status,
                    use_container_width=True,
                    key=f"rfm_loan_status_{rfm_filter_sig}",
                )
        else:
            st.info("Could not find status or loan amount columns in `loans.parquet`.")

    with rfm_row3_right:
        st.subheader("Loan Penetration Rate by Segments")
        if not rfm_df.empty and rfm_acc_col and rfm_seg_col and not filtered_loans.empty and loans_acc_col:
            seg_acc_df = (
                rfm_df[[rfm_acc_col, rfm_seg_col]]
                .dropna(subset=[rfm_acc_col, rfm_seg_col])
                .assign(
                    _ACC=lambda d: d[rfm_acc_col].astype(str).str.strip(),
                    _SEG=lambda d: d[rfm_seg_col].astype(str).str.strip(),
                )
            )
            seg_acc_df = seg_acc_df[
                seg_acc_df["_SEG"].notna()
                & (seg_acc_df["_SEG"] != "")
                & (seg_acc_df["_SEG"].str.lower() != "nan")
            ].drop_duplicates("_ACC")

            loan_accs = set(
                filtered_loans[loans_acc_col].dropna().astype(str).str.strip()
            )
            seg_acc_df["_HAS_LOAN"] = seg_acc_df["_ACC"].isin(loan_accs).astype(int)

            pen_agg = seg_acc_df.groupby("_SEG", as_index=False).agg(
                **{
                    "Total Accounts": ("_ACC", "count"),
                    "Loan Accounts": ("_HAS_LOAN", "sum"),
                }
            )
            pen_agg["Penetration"] = pen_agg["Loan Accounts"] / pen_agg["Total Accounts"].replace(0, pd.NA)
            pen_agg = pen_agg.dropna(subset=["Penetration"]).sort_values("Penetration", ascending=True)

            if pen_agg.empty:
                st.info("No segment penetration data available for the current filter.")
            else:
                pen_agg["PCT_LBL"] = pen_agg["Penetration"].apply(lambda v: f"{v * 100:.2f}%")
                pen_agg["_POS"] = pen_agg["Penetration"].apply(
                    lambda v: "inside" if v >= 0.30 else "outside"
                )
                pen_agg["_COLOR"] = pen_agg["Penetration"].apply(
                    lambda v: "#ffffff" if v >= 0.30 else "#e2e8f0"
                )

                fig_pen = px.bar(
                    pen_agg,
                    x="Penetration",
                    y="_SEG",
                    orientation="h",
                    text="PCT_LBL",
                    custom_data=["Loan Accounts", "Total Accounts", "PCT_LBL"],
                    color_discrete_sequence=["#0088ff"],
                )
                fig_pen.update_traces(
                    textposition=pen_agg["_POS"].tolist(),
                    textfont=dict(size=12, color=pen_agg["_COLOR"].tolist()),
                    cliponaxis=False,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Loan Penetration Rate: %{customdata[2]}<br>"
                        "Accounts with Loan: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
                    ),
                )
                max_pen = float(pen_agg["Penetration"].max())
                fig_pen = style_chart(
                    fig_pen,
                    height=440,
                    x_title="Loan Penetration Rate",
                    y_title="Segments",
                )
                fig_pen.update_xaxes(
                    tickformat=".0%",
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    range=[0, max(max_pen * 1.16, 0.35)],
                )
                fig_pen.update_yaxes(showgrid=False)
                st.plotly_chart(
                    fig_pen,
                    use_container_width=True,
                    key=f"rfm_loan_penetration_{rfm_filter_sig}",
                )
        else:
            st.info("Could not compute loan penetration rate from `rfm.parquet` and `loans.parquet`.")



    st.divider()

    # Fourth Chart Row (Full Width): Loan Default Rate by Loan Duration (Months)
    st.subheader("Loan Default Rate by Loan Duration (Months)")
    dur_col = (
        find_col(filtered_loans, ["DURATION_MONTHS", "DURATION", "LOAN_DURATION"])
        if not filtered_loans.empty
        else None
    )
    def_flag_col = (
        find_col(filtered_loans, ["IS_DEFAULT_OR_DEBT_FLAG", "IS_DEFAULT", "DEFAULT_FLAG"])
        if not filtered_loans.empty
        else None
    )

    if not filtered_loans.empty and dur_col and def_flag_col:
        dur_df = filtered_loans[[dur_col, def_flag_col]].copy()
        dur_df["_DUR"] = pd.to_numeric(dur_df[dur_col], errors="coerce")

        flag_num = pd.to_numeric(dur_df[def_flag_col], errors="coerce")
        if flag_num.notna().any():
            dur_df["_IS_DEF"] = (flag_num.fillna(0) != 0).astype(float)
        else:
            flag_str = dur_df[def_flag_col].astype(str).str.strip().str.upper()
            dur_df["_IS_DEF"] = flag_str.isin(["1", "TRUE", "YES", "Y", "DEFAULT", "DEBT"]).astype(float)

        dur_df = dur_df.dropna(subset=["_DUR", "_IS_DEF"])
        if dur_df.empty:
            st.info("No loan duration default records available for the current filter.")
        else:
            dur_agg = (
                dur_df.groupby("_DUR", as_index=False)
                .agg(
                    **{
                        "Default Rate": ("_IS_DEF", "mean"),
                        "Defaults": ("_IS_DEF", "sum"),
                        "Total Loans": ("_IS_DEF", "count"),
                    }
                )
                .sort_values("_DUR", ascending=True)
            )
            dur_agg["_DUR_LBL"] = dur_agg["_DUR"].apply(
                lambda v: str(int(v)) if float(v).is_integer() else f"{v:g}"
            )
            dur_agg["RATE_LBL"] = dur_agg["Default Rate"].apply(lambda v: f"{v:.3f}")
            dur_agg["_LBL_POS"] = dur_agg["Default Rate"].apply(
                lambda v: "bottom center" if abs(v - 0.115) < 0.002 else "top center"
            )

            fig_dur_def = go.Figure()
            fig_dur_def.add_trace(
                go.Scatter(
                    x=dur_agg["_DUR"],
                    y=dur_agg["Default Rate"],
                    mode="lines+markers+text",
                    text=dur_agg["RATE_LBL"],
                    textposition=dur_agg["_LBL_POS"].tolist(),
                    textfont=dict(size=12, color="#cbd5e1"),
                    line=dict(color="#0088ff", width=3),
                    marker=dict(
                        size=9,
                        color="#0088ff",
                        line=dict(color="#334155", width=1.5),
                    ),
                    customdata=dur_agg[["_DUR_LBL", "Defaults", "Total Loans", "RATE_LBL"]].to_numpy(),
                    hovertemplate=(
                        "<b>Duration: %{customdata[0]} Months</b><br>"
                        "Loan Default Rate: %{customdata[3]}<br>"
                        "Defaults: %{customdata[1]:.0f} / %{customdata[2]:.0f}<extra></extra>"
                    ),
                )
            )

            min_rate = float(dur_agg["Default Rate"].min())
            max_rate = float(dur_agg["Default Rate"].max())
            pad_low = max(0.0, min_rate - 0.025)
            pad_high = max_rate + 0.025

            fig_dur_def = style_chart(
                fig_dur_def,
                height=420,
                x_title="Loan Duration (Months)",
                y_title="Loan Default Rate",
            )
            fig_dur_def.update_xaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                dtick=20,
            )
            fig_dur_def.update_yaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                range=[pad_low, pad_high],
                tickformat=".2f",
            )
            st.plotly_chart(
                fig_dur_def,
                use_container_width=True,
                key=f"rfm_default_by_duration_{rfm_filter_sig}",
            )
    else:
        st.info("Could not find `DURATION_MONTHS` or `IS_DEFAULT_OR_DEBT_FLAG` in `loans.parquet`.")

    st.divider()

    # Fifth Chart Row (Full Width): Loan Default Rate by Year
    st.subheader("Loan Default Rate by Year")
    loan_date_col = (
        find_col(filtered_loans, ["DATE", "LOAN_DATE", "ISSUE_DATE"])
        if not filtered_loans.empty
        else None
    )

    if not filtered_loans.empty and loan_date_col and def_flag_col:
        yr_df = filtered_loans[[loan_date_col, def_flag_col]].copy()
        parsed_loan_dt = parse_any_date(yr_df[loan_date_col])
        yr_df["_YEAR"] = parsed_loan_dt.dt.year

        flag_num_yr = pd.to_numeric(yr_df[def_flag_col], errors="coerce")
        if flag_num_yr.notna().any():
            yr_df["_IS_DEF"] = (flag_num_yr.fillna(0) != 0).astype(float)
        else:
            flag_str_yr = yr_df[def_flag_col].astype(str).str.strip().str.upper()
            yr_df["_IS_DEF"] = flag_str_yr.isin(["1", "TRUE", "YES", "Y", "DEFAULT", "DEBT"]).astype(float)

        yr_df = yr_df.dropna(subset=["_YEAR", "_IS_DEF"])
        yr_df["_YEAR"] = yr_df["_YEAR"].astype(int)

        if yr_df.empty:
            st.info("No yearly loan default records available for the current filter.")
        else:
            yr_agg = (
                yr_df.groupby("_YEAR", as_index=False)
                .agg(
                    **{
                        "Default Rate": ("_IS_DEF", "mean"),
                        "Defaults": ("_IS_DEF", "sum"),
                        "Total Loans": ("_IS_DEF", "count"),
                    }
                )
                .sort_values("_YEAR", ascending=True)
            )
            yr_agg["RATE_LBL"] = yr_agg["Default Rate"].apply(lambda v: f"{v:.3f}")
            yr_agg["_LBL_POS"] = yr_agg.apply(
                lambda r: "bottom center"
                if (abs(r["Default Rate"] - 0.133) < 0.002 and r["_YEAR"] == 1995)
                or r["Default Rate"] < 0.05
                else "top center",
                axis=1,
            )

            fig_yr_def = go.Figure()
            fig_yr_def.add_trace(
                go.Scatter(
                    x=yr_agg["_YEAR"],
                    y=yr_agg["Default Rate"],
                    mode="lines+markers+text",
                    text=yr_agg["RATE_LBL"],
                    textposition=yr_agg["_LBL_POS"].tolist(),
                    textfont=dict(size=12, color="#cbd5e1"),
                    line=dict(color="#0088ff", width=3),
                    marker=dict(
                        size=9,
                        color="#0088ff",
                        line=dict(color="#334155", width=1.5),
                    ),
                    customdata=yr_agg[["_YEAR", "Defaults", "Total Loans", "RATE_LBL"]].to_numpy(),
                    hovertemplate=(
                        "<b>Year: %{customdata[0]}</b><br>"
                        "Loan Default Rate: %{customdata[3]}<br>"
                        "Defaults: %{customdata[1]:.0f} / %{customdata[2]:.0f}<extra></extra>"
                    ),
                )
            )

            fig_yr_def = style_chart(
                fig_yr_def,
                height=420,
                x_title="Year",
                y_title="Loan Default Rate",
            )
            fig_yr_def.update_xaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                dtick=1,
                tickformat="d",
            )
            fig_yr_def.update_yaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                range=[0.0, 0.225],
                dtick=0.05,
                tickformat=".2f",
            )
            st.plotly_chart(
                fig_yr_def,
                use_container_width=True,
                key=f"rfm_default_by_year_{rfm_filter_sig}",
            )
    else:
        st.info("Could not find `DATE` or `IS_DEFAULT_OR_DEBT_FLAG` in `loans.parquet`.")

# ------------------------------------------------------------------
# Page 3: Standing orders Analysis
# ------------------------------------------------------------------
elif selected_page == "Standing orders Analysis":
    top_title, top_slicer, top_clear = st.columns([4.2, 4.3, 1.5], vertical_alignment="center")
    with top_title:
        st.markdown("## Standing orders Analysis")
    with top_slicer:
        chosen_ord_months = st.multiselect(
            "Month",
            options=months_order,
            key="ord_month_slicer",
            placeholder="All Months",
        )
    with top_clear:
        st.button("Clear all slicers", use_container_width=True, on_click=clear_all_slicers)

    st.divider()

    orders_df = tables.get("orders", pd.DataFrame()).copy()
    ord_date_col = (
        find_col(orders_df, ["DATE", "ORDER_DATE", "CREATED_DATE"])
        if not orders_df.empty
        else None
    )

    filtered_orders = orders_df.copy()
    if chosen_ord_months and not filtered_orders.empty and ord_date_col:
        ord_months = parse_any_date(filtered_orders[ord_date_col]).dt.month_name()
        filtered_orders = filtered_orders[ord_months.isin(chosen_ord_months)]

    ord_id_col = (
        find_col(filtered_orders, ["ORDER_ID", "STANDING_ORDER_ID", "ID"])
        if not filtered_orders.empty
        else None
    )
    if filtered_orders.empty:
        total_standing_orders = 0
    elif ord_id_col:
        total_standing_orders = int(filtered_orders[ord_id_col].nunique(dropna=True))
    else:
        total_standing_orders = int(len(filtered_orders))

    ord_amt_col = (
        find_col(filtered_orders, ["AMOUNT", "ORDER_AMOUNT", "PAYMENT_AMOUNT"])
        if not filtered_orders.empty
        else None
    )
    if not filtered_orders.empty and ord_amt_col:
        total_orders_amount = float(
            pd.to_numeric(filtered_orders[ord_amt_col], errors="coerce").dropna().sum()
        )
    else:
        total_orders_amount = 0.0

    ok1, ok2 = st.columns(2, gap="large")
    ok1.metric("Total standing orders", f"{total_standing_orders:d}")
    ok2.metric("Total Orders Amount", format_k(total_orders_amount, decimals=2))


    st.divider()

    ord_filter_sig = "_".join(chosen_ord_months) if chosen_ord_months else "ALL"
    ord_row1_left, ord_row1_right = st.columns([1, 1], gap="large")

    # Left Chart: Count of Standing Orders Sort by Standing Orders Label (Donut)
    with ord_row1_left:
        st.subheader("Count of Standing Orders Sort by Standing Orders Label")

        label_col = (
            find_col(
                filtered_orders,
                ["STANDING_ORDERS_LABEL", "STANDING_ORDER_LABEL", "ORDERS_LABEL", "ORDER_LABEL"],
            )
            if not filtered_orders.empty
            else None
        )
        orders_acc_col = (
            find_col(filtered_orders, ["ACCOUNT_ID"])
            if not filtered_orders.empty
            else None
        )
        accounts_df = tables.get("accounts", pd.DataFrame()).copy()
        acc_id_col = (
            find_col(accounts_df, ["ACCOUNT_ID"])
            if not accounts_df.empty
            else None
        )

        ord_label_order = [
            "0 Order(s)",
            "1 Order(s)",
            "2 Order(s)",
            "3 Order(s)",
            "4 Order(s)",
            "5 Order(s)",
        ]
        ord_label_colors = {
            "0 Order(s)": "#0088ff",
            "1 Order(s)": "#0b2c7a",
            "2 Order(s)": "#e66c2c",
            "3 Order(s)": "#6b1d7a",
            "4 Order(s)": "#e84393",
            "5 Order(s)": "#4c3b6e",
        }

        if not filtered_orders.empty and label_col:
            lbl_df = filtered_orders[[label_col]].copy()
            lbl_df["_LBL"] = lbl_df[label_col].astype(str).str.strip()
            lbl_df = lbl_df[
                lbl_df["_LBL"].notna()
                & (lbl_df["_LBL"] != "")
                & (lbl_df["_LBL"].str.lower() != "nan")
            ]
            lbl_counts = lbl_df.groupby("_LBL", as_index=False).size().rename(columns={"size": "Count"})
        elif not filtered_orders.empty and orders_acc_col:
            if ord_id_col:
                per_acc = (
                    filtered_orders.dropna(subset=[orders_acc_col])
                    .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                    .groupby("_ACC", as_index=False)[ord_id_col]
                    .nunique()
                    .rename(columns={ord_id_col: "_CNT"})
                )
            else:
                per_acc = (
                    filtered_orders.dropna(subset=[orders_acc_col])
                    .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                    .groupby("_ACC", as_index=False)
                    .size()
                    .rename(columns={"size": "_CNT"})
                )

            if not accounts_df.empty and acc_id_col:
                all_acc = (
                    accounts_df[[acc_id_col]]
                    .dropna()
                    .assign(_ACC=lambda d: d[acc_id_col].astype(str).str.strip())
                    .drop_duplicates("_ACC")[["_ACC"]]
                )
                per_acc = all_acc.merge(per_acc, on="_ACC", how="left")
                per_acc["_CNT"] = pd.to_numeric(per_acc["_CNT"], errors="coerce").fillna(0).astype(int)

            def _to_order_label(cnt: int) -> str:
                capped = min(max(int(cnt), 0), 5)
                return f"{capped} Order(s)"

            per_acc["_LBL"] = per_acc["_CNT"].apply(_to_order_label)
            lbl_counts = per_acc.groupby("_LBL", as_index=False).size().rename(columns={"size": "Count"})
        else:
            lbl_counts = pd.DataFrame(columns=["_LBL", "Count"])

        if lbl_counts.empty:
            st.info("No standing order label data available for the current filter.")
        else:
            ordered_present = [x for x in ord_label_order if x in set(lbl_counts["_LBL"])]
            extra_present = [x for x in lbl_counts["_LBL"].tolist() if x not in set(ordered_present)]
            final_order = ordered_present + extra_present

            lbl_counts["_SORT"] = lbl_counts["_LBL"].apply(
                lambda x: final_order.index(x) if x in final_order else 999
            )
            lbl_counts = lbl_counts.sort_values("_SORT").reset_index(drop=True)

            fig_ord_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=lbl_counts["_LBL"],
                        values=lbl_counts["Count"],
                        hole=0.55,
                        sort=False,
                        direction="clockwise",
                        textinfo="percent",
                        texttemplate="%{percent:.2%}",
                        textposition="outside",
                        marker=dict(
                            colors=[ord_label_colors.get(x, "#0088ff") for x in lbl_counts["_LBL"]],
                            line=dict(color="#1e293b", width=1.5),
                        ),
                        hovertemplate=(
                            "<b>%{label}</b><br>"
                            "Count: %{value:,}<br>"
                            "Share: %{percent:.2%}<extra></extra>"
                        ),
                    )
                ]
            )
            fig_ord_donut = style_chart(
                fig_ord_donut,
                height=430,
                x_title="",
                y_title="",
            )
            fig_ord_donut.update_layout(
                showlegend=True,
                legend=dict(
                    title=dict(text="Standing Orders Label", font=dict(size=12, color="#e2e8f0")),
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.02,
                ),
                margin=dict(t=35, b=35, l=20, r=140),
            )
            st.plotly_chart(
                fig_ord_donut,
                use_container_width=True,
                key=f"ord_label_donut_{ord_filter_sig}",
            )

    # Right Chart: Standing orders Amount by Payment Category (Column Bar)
    with ord_row1_right:
        st.subheader("Standing orders Amount by Payment Category")

        pay_cat_col = (
            find_col(
                filtered_orders,
                ["PAYMENT_CATEGORY", "K_SYMBOL", "CATEGORY", "ORDER_TYPE", "TYPE"],
            )
            if not filtered_orders.empty
            else None
        )

        if not filtered_orders.empty and ord_amt_col and pay_cat_col:
            cat_df = filtered_orders[[pay_cat_col, ord_amt_col]].copy()
            raw_cat = cat_df[pay_cat_col].fillna("").astype(str).str.strip()
            cat_df["_CAT"] = raw_cat.where(
                (raw_cat != "") & (~raw_cat.str.lower().isin(["nan", "none", "null"])),
                "NOT MENTIONED",
            )
            cat_df["_AMT"] = pd.to_numeric(cat_df[ord_amt_col], errors="coerce").fillna(0.0)

            cat_agg = (
                cat_df.groupby("_CAT", as_index=False)["_AMT"]
                .sum()
                .sort_values("_AMT", ascending=False)
                .reset_index(drop=True)
            )
            cat_agg["AMT_M"] = cat_agg["_AMT"].apply(lambda v: f"{v / 1_000_000:.1f}M")

            fig_pay_cat = px.bar(
                cat_agg,
                x="_CAT",
                y="_AMT",
                text="AMT_M",
                custom_data=["_CAT", "_AMT", "AMT_M"],
                color_discrete_sequence=["#0088ff"],
            )
            fig_pay_cat.update_traces(
                texttemplate="%{text}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Standing orders Amount: %{customdata[1]:,.2f} (%{customdata[2]})<extra></extra>"
                ),
            )
            max_cat_amt = float(cat_agg["_AMT"].max()) if not cat_agg.empty else 15_000_000.0
            tick_step_m = 5_000_000
            top_tick = max(15_000_000, int(((max_cat_amt * 1.15) // tick_step_m + 1) * tick_step_m))
            tick_vals = list(range(0, top_tick + 1, tick_step_m))
            tick_texts = [f"{v // 1_000_000}M" for v in tick_vals]

            fig_pay_cat = style_chart(
                fig_pay_cat,
                height=430,
                x_title="Payment Category",
                y_title="Standing orders Amount",
            )
            fig_pay_cat.update_xaxes(showgrid=False)
            fig_pay_cat.update_yaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                tickvals=tick_vals,
                ticktext=tick_texts,
                range=[0, max_cat_amt * 1.16],
            )
            st.plotly_chart(
                fig_pay_cat,
                width="stretch",
                key=f"ord_pay_cat_bar_{ord_filter_sig}",
            )
            
        else:
            st.info("Could not find payment category or amount columns in `orders.parquet`.")

    st.divider()

    # Second Chart Row: Loan Default Rate by Standing Orders Label (Left) | Total standing orders by Payment Category (Right)
    ord_row2_left, ord_row2_right = st.columns([1, 1], gap="large")

    # Left Chart: Loan Default Rate by Standing Orders Label (Horizontal Bar)
    with ord_row2_left:
        st.subheader("Loan Default Rate by Standing Orders Label")

        loans_ord_df = tables.get("loans", pd.DataFrame()).copy()
        loans_ord_acc = find_col(loans_ord_df, ["ACCOUNT_ID"]) if not loans_ord_df.empty else None
        loans_ord_def = (
            find_col(loans_ord_df, ["IS_DEFAULT_OR_DEBT_FLAG", "IS_DEFAULT", "DEFAULT_FLAG"])
            if not loans_ord_df.empty
            else None
        )

        # Build account -> standing order label map from filtered_orders
        acc_to_ord_lbl = pd.DataFrame(columns=["_ACC", "_ORD_LBL"])
        if not filtered_orders.empty and orders_acc_col:
            if label_col:
                lbl_pick = (
                    filtered_orders[[orders_acc_col, label_col]]
                    .dropna(subset=[orders_acc_col, label_col])
                    .assign(
                        _ACC=lambda d: d[orders_acc_col].astype(str).str.strip(),
                        _ORD_LBL=lambda d: d[label_col].astype(str).str.strip(),
                    )
                )
                lbl_pick = lbl_pick[
                    (lbl_pick["_ORD_LBL"] != "")
                    & (lbl_pick["_ORD_LBL"].str.lower() != "nan")
                ]
                acc_to_ord_lbl = (
                    lbl_pick.groupby("_ACC", as_index=False)["_ORD_LBL"]
                    .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
                )
            else:
                if ord_id_col:
                    cnt_per_acc = (
                        filtered_orders.dropna(subset=[orders_acc_col])
                        .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                        .groupby("_ACC", as_index=False)[ord_id_col]
                        .nunique()
                        .rename(columns={ord_id_col: "_CNT"})
                    )
                else:
                    cnt_per_acc = (
                        filtered_orders.dropna(subset=[orders_acc_col])
                        .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                        .groupby("_ACC", as_index=False)
                        .size()
                        .rename(columns={"size": "_CNT"})
                    )

                def _map_lbl(cnt: int) -> str:
                    c = min(max(int(cnt), 0), 5)
                    return f"{c} Order(s)"

                cnt_per_acc["_ORD_LBL"] = (
                    pd.to_numeric(cnt_per_acc["_CNT"], errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .apply(_map_lbl)
                )
                acc_to_ord_lbl = cnt_per_acc[["_ACC", "_ORD_LBL"]]

        if not loans_ord_df.empty and loans_ord_acc and loans_ord_def and not acc_to_ord_lbl.empty:
            l_def_df = loans_ord_df[[loans_ord_acc, loans_ord_def]].copy()
            l_def_df["_ACC"] = l_def_df[loans_ord_acc].astype(str).str.strip()

            f_num = pd.to_numeric(l_def_df[loans_ord_def], errors="coerce")
            if f_num.notna().any():
                l_def_df["_IS_DEF"] = (f_num.fillna(0) != 0).astype(float)
            else:
                f_str = l_def_df[loans_ord_def].astype(str).str.strip().str.upper()
                l_def_df["_IS_DEF"] = f_str.isin(
                    ["1", "TRUE", "YES", "Y", "DEFAULT", "DEBT"]
                ).astype(float)

            l_def_df = l_def_df.dropna(subset=["_IS_DEF"]).merge(
                acc_to_ord_lbl, on="_ACC", how="inner"
            )
            l_def_df = l_def_df[
                l_def_df["_ORD_LBL"].notna()
                & (l_def_df["_ORD_LBL"] != "")
                & (l_def_df["_ORD_LBL"].str.lower() != "nan")
                & (l_def_df["_ORD_LBL"] != "0 Order(s)")
            ]

            if l_def_df.empty:
                st.info("No matched loan default records across standing order labels.")
            else:
                def_lbl_agg = (
                    l_def_df.groupby("_ORD_LBL", as_index=False)
                    .agg(
                        **{
                            "Default Rate": ("_IS_DEF", "mean"),
                            "Defaults": ("_IS_DEF", "sum"),
                            "Total Loans": ("_IS_DEF", "count"),
                        }
                    )
                )
                # Order bottom-to-top so 5 Order(s) is at bottom and 1 Order(s) is at top
                desired_top_to_bottom = [
                    "1 Order(s)",
                    "2 Order(s)",
                    "3 Order(s)",
                    "4 Order(s)",
                    "5 Order(s)",
                ]
                present_top = [x for x in desired_top_to_bottom if x in set(def_lbl_agg["_ORD_LBL"])]
                extra_lbls = [x for x in def_lbl_agg["_ORD_LBL"].tolist() if x not in set(present_top)]
                plot_order_bottom_to_top = list(reversed(present_top + extra_lbls))

                def_lbl_agg["_RANK"] = def_lbl_agg["_ORD_LBL"].apply(
                    lambda x: plot_order_bottom_to_top.index(x)
                    if x in plot_order_bottom_to_top
                    else 999
                )
                def_lbl_agg = def_lbl_agg.sort_values("_RANK", ascending=True).reset_index(drop=True)
                def_lbl_agg["RATE_FMT"] = def_lbl_agg["Default Rate"].apply(lambda v: f"{v:.2f}")

                fig_ord_def = px.bar(
                    def_lbl_agg,
                    x="Default Rate",
                    y="_ORD_LBL",
                    orientation="h",
                    text="RATE_FMT",
                    custom_data=["Defaults", "Total Loans", "RATE_FMT"],
                    color_discrete_sequence=["#0088ff"],
                )
                fig_ord_def.update_traces(
                    texttemplate="%{text}",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Loan Default Rate: %{customdata[2]}<br>"
                        "Defaults: %{customdata[0]:.0f} / %{customdata[1]:.0f}<extra></extra>"
                    ),
                )
                max_odef = float(def_lbl_agg["Default Rate"].max()) if not def_lbl_agg.empty else 0.25
                fig_ord_def = style_chart(
                    fig_ord_def,
                    height=430,
                    x_title="Loan Default Rate",
                    y_title="Standing Orders Label",
                )
                fig_ord_def.update_xaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    dtick=0.2,
                    tickformat=".1f",
                    range=[0, max(max_odef * 1.18, 0.27)],
                )
                fig_ord_def.update_yaxes(showgrid=False)

                fig_ord_def.update_traces(
                    text=def_lbl_agg["RATE_FMT"],
                    texttemplate="%{text}",
                    textposition="outside",
                    textfont=dict(size=12, color="#e2e8f0"),
                    cliponaxis=False,
                )
                fig_ord_def.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=25, b=45, l=20, r=60),
                )
            
                st.plotly_chart(
                    fig_ord_def,
                    use_container_width=True,
                    key=f"ord_default_by_label_{ord_filter_sig}",
                )

                
                
        else:
            st.info("Could not join standing order labels with `loans.parquet` on `ACCOUNT_ID`.")

    # Right Chart: Total standing orders by Payment Category (Pie Chart)
    with ord_row2_right:
        st.subheader("Total standing orders by Payment Category")

        pay_cat_col_r2 = (
            find_col(
                filtered_orders,
                ["PAYMENT_CATEGORY", "K_SYMBOL", "CATEGORY", "ORDER_TYPE", "TYPE"],
            )
            if not filtered_orders.empty
            else None
        )

        if not filtered_orders.empty and pay_cat_col_r2:
            pcat_df = filtered_orders[[pay_cat_col_r2]].copy()
            raw_pcat = pcat_df[pay_cat_col_r2].fillna("").astype(str).str.strip()
            pcat_df["_CAT"] = raw_pcat.where(
                (raw_pcat != "") & (~raw_pcat.str.lower().isin(["nan", "none", "null"])),
                "NOT MENTIONED",
            )

            if ord_id_col:
                pcat_agg = (
                    pcat_df.assign(_OID=filtered_orders[ord_id_col])
                    .groupby("_CAT", as_index=False)["_OID"]
                    .nunique()
                    .rename(columns={"_OID": "Orders"})
                )
            else:
                pcat_agg = (
                    pcat_df.groupby("_CAT", as_index=False)
                    .size()
                    .rename(columns={"size": "Orders"})
                )

            pcat_agg = pcat_agg.sort_values("Orders", ascending=False).reset_index(drop=True)
            pcat_colors = [
                "#0088ff",
                "#0b2c7a",
                "#e66c2c",
                "#6b1d7a",
                "#e84393",
                "#4c3b6e",
            ]

            fig_ord_pcat_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=pcat_agg["_CAT"],
                        values=pcat_agg["Orders"],
                        sort=False,
                        direction="clockwise",
                        textinfo="percent",
                        texttemplate="%{percent:.2%}",
                        textposition="outside",
                        marker=dict(
                            colors=[pcat_colors[i % len(pcat_colors)] for i in range(len(pcat_agg))],
                            line=dict(color="#1e293b", width=1.5),
                        ),
                        hovertemplate=(
                            "<b>%{label}</b><br>"
                            "Standing Orders: %{value:,}<br>"
                            "Share: %{percent:.2%}<extra></extra>"
                        ),
                    )
                ]
            )
            fig_ord_pcat_pie = style_chart(
                fig_ord_pcat_pie,
                height=430,
                x_title="",
                y_title="",
            )
            fig_ord_pcat_pie.update_layout(
                showlegend=True,
                legend=dict(
                    title=dict(text="Payment Category", font=dict(size=12, color="#e2e8f0")),
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.02,
                ),
                margin=dict(t=35, b=35, l=20, r=155),
            )
            st.plotly_chart(
                fig_ord_pcat_pie,
                use_container_width=True,
                key=f"ord_pcat_pie_{ord_filter_sig}",
            )
        else:
            st.info("Could not find payment category column in `orders.parquet`.")


    st.divider()

    # Third Chart Row: Standing Order Penetration (%) by Segment (Left) | Total Amount by Standing Orders Label (Right)
    ord_row3_left, ord_row3_right = st.columns([1, 1], gap="large")

    # Left Chart: Standing Order Penetration (%) by Segment (Centered Funnel Bar)
    with ord_row3_left:
        st.subheader("Standing Order Penetration (%) by Segment")

        rfm_ord_df = tables.get("rfm", pd.DataFrame()).copy()
        rfm_ord_acc = find_col(rfm_ord_df, ["ACCOUNT_ID"]) if not rfm_ord_df.empty else None
        rfm_ord_seg = (
            find_col(
                rfm_ord_df,
                ["RFM_SEGMENT", "SEGMENT", "CUSTOMER_SEGMENT", "RFM_LABEL", "SEGMENT_NAME"],
            )
            if not rfm_ord_df.empty
            else None
        )

        if not rfm_ord_df.empty and rfm_ord_acc and rfm_ord_seg and orders_acc_col:
            seg_base = (
                rfm_ord_df[[rfm_ord_acc, rfm_ord_seg]]
                .dropna(subset=[rfm_ord_acc, rfm_ord_seg])
                .assign(
                    _ACC=lambda d: d[rfm_ord_acc].astype(str).str.strip(),
                    _SEG=lambda d: d[rfm_ord_seg].astype(str).str.strip(),
                )
            )
            seg_base = seg_base[
                (seg_base["_SEG"] != "") & (~seg_base["_SEG"].str.lower().isin(["nan", "none"]))
            ].drop_duplicates("_ACC")

            ord_acc_set = set(
                filtered_orders[orders_acc_col].dropna().astype(str).str.strip().tolist()
            ) if not filtered_orders.empty else set()

            seg_base["_HAS_ORD"] = seg_base["_ACC"].isin(ord_acc_set).astype(float)

            pen_agg = (
                seg_base.groupby("_SEG", as_index=False)
                .agg(
                    **{
                        "Penetration": ("_HAS_ORD", "mean"),
                        "With_Orders": ("_HAS_ORD", "sum"),
                        "Total_Accounts": ("_HAS_ORD", "count"),
                    }
                )
                .sort_values("Penetration", ascending=False)
                .reset_index(drop=True)
            )

            if pen_agg.empty:
                st.info("No segment penetration data available for the current filter.")
            else:
                # <-- REPLACE FROM HERE DOWN TO st.plotly_chart(fig_ord_pen, ...) -->
                pen_plot = pen_agg.iloc[::-1].reset_index(drop=True)
                pen_plot["PEN_CLAMP"] = pen_plot["Penetration"].clip(0.0, 1.0)
                pen_plot["SPACER"] = (1.0 - pen_plot["PEN_CLAMP"]) / 2.0
                pen_plot["PEN_FMT"] = pen_plot["Penetration"].apply(lambda v: f"{v:.2f}")

                fig_ord_pen = go.Figure()
                fig_ord_pen.add_trace(
                    go.Bar(
                        y=pen_plot["_SEG"],
                        x=pen_plot["SPACER"],
                        orientation="h",
                        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                fig_ord_pen.add_trace(
                    go.Bar(
                        y=pen_plot["_SEG"],
                        x=pen_plot["PEN_CLAMP"],
                        orientation="h",
                        text=pen_plot["PEN_FMT"],
                        texttemplate="%{text}",
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(size=12, color="#ffffff"),
                        customdata=pen_plot[["With_Orders", "Total_Accounts", "PEN_FMT"]],
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Standing Order Penetration: %{customdata[2]}<br>"
                            "Accounts with Orders: %{customdata[0]:.0f} / %{customdata[1]:.0f}<extra></extra>"
                        ),
                        showlegend=False,
                    )
                )

                fig_ord_pen = style_chart(
                    fig_ord_pen,
                    height=430,
                    x_title="",
                    y_title="",
                )
                fig_ord_pen.update_layout(
                    barmode="stack",
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=25, b=35, l=20, r=20),
                )
                fig_ord_pen.update_xaxes(
                    range=[0, 1],
                    autorange=False,
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                )
                fig_ord_pen.update_yaxes(showgrid=False)
                st.plotly_chart(
                    fig_ord_pen,
                    use_container_width=True,
                    key=f"ord_pen_by_seg_{ord_filter_sig}",
                )
                # <-- END REPLACEMENT RIGHT HERE (before `else: st.info("Could not join `rfm.parquet`...")`) -->

    # Right Chart: Total Amount by Standing Orders Label (Horizontal Bar)
    # Right Chart: Total Amount by Standing Orders Label (Horizontal Bar)
    with ord_row3_right:
        st.subheader("Total Amount by Standing Orders Label")

        if not filtered_orders.empty and ord_amt_col and orders_acc_col:
            amt_ord_df = filtered_orders[[orders_acc_col, ord_amt_col]].copy()
            amt_ord_df["_ACC"] = amt_ord_df[orders_acc_col].astype(str).str.strip()
            amt_ord_df["_AMT"] = pd.to_numeric(amt_ord_df[ord_amt_col], errors="coerce")
            amt_ord_df = amt_ord_df[
                (amt_ord_df["_ACC"] != "")
                & (~amt_ord_df["_ACC"].str.lower().isin(["nan", "none", "null"]))
                & amt_ord_df["_AMT"].notna()
                & np.isfinite(amt_ord_df["_AMT"])
            ]

            if label_col and label_col in filtered_orders.columns:
                lbl_map_df = (
                    filtered_orders[[orders_acc_col, label_col]]
                    .dropna(subset=[orders_acc_col, label_col])
                    .assign(
                        _ACC=lambda d: d[orders_acc_col].astype(str).str.strip(),
                        _ORD_LBL=lambda d: d[label_col].astype(str).str.strip(),
                    )
                )
                lbl_map_df = lbl_map_df[
                    (lbl_map_df["_ACC"] != "")
                    & (lbl_map_df["_ORD_LBL"] != "")
                    & (~lbl_map_df["_ORD_LBL"].str.lower().isin(["nan", "none", "null"]))
                ].drop_duplicates("_ACC")[["_ACC", "_ORD_LBL"]]
            else:
                if ord_id_col and ord_id_col in filtered_orders.columns:
                    acc_cnt_df = (
                        filtered_orders.dropna(subset=[orders_acc_col])
                        .assign(_ACC=lambda d: d[orders_acc_col].astype(str).str.strip())
                        .groupby("_ACC", as_index=False)[ord_id_col]
                        .nunique()
                        .rename(columns={ord_id_col: "_CNT"})
                    )
                else:
                    acc_cnt_df = (
                        amt_ord_df.groupby("_ACC", as_index=False)
                        .size()
                        .rename(columns={"size": "_CNT"})
                    )

                acc_cnt_df["_ORD_LBL"] = (
                    pd.to_numeric(acc_cnt_df["_CNT"], errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .clip(lower=0, upper=5)
                    .apply(lambda c: f"{c} Order(s)")
                )
                lbl_map_df = acc_cnt_df[["_ACC", "_ORD_LBL"]]

            merged_amt_lbl = amt_ord_df.merge(lbl_map_df, on="_ACC", how="inner")
            merged_amt_lbl = merged_amt_lbl[
                merged_amt_lbl["_ORD_LBL"].notna()
                & (merged_amt_lbl["_ORD_LBL"] != "")
                & (~merged_amt_lbl["_ORD_LBL"].str.lower().isin(["nan", "none", "null"]))
                & (merged_amt_lbl["_ORD_LBL"] != "0 Order(s)")
            ]

            if merged_amt_lbl.empty:
                st.info("No standing order amount data across labels for the current filter.")
            else:
                amt_lbl_agg = (
                    merged_amt_lbl.groupby("_ORD_LBL", as_index=False)["_AMT"]
                    .sum()
                    .sort_values("_AMT", ascending=True)
                    .reset_index(drop=True)
                )
                amt_lbl_agg["AMT_K_FMT"] = amt_lbl_agg["_AMT"].apply(lambda v: f"{v / 1_000:.1f}K")

                raw_max = float(amt_lbl_agg["_AMT"].max())
                safe_max = raw_max if (np.isfinite(raw_max) and raw_max > 0) else 3_500.0
                upper_bound = safe_max * 1.18

                # Pick a clean step size so there are ~6-8 ticks total
                raw_step = max(1_000.0, upper_bound / 7.0)
                step_k = int(max(1_000, round(raw_step / 1_000.0) * 1_000))
                top_k_tick = int(((upper_bound + step_k - 1) // step_k) * step_k)

                k_tick_vals = list(range(0, top_k_tick + 1, step_k))
                k_tick_texts = [
                    f"{v / 1_000:.0f}K" if v < 1_000_000 else f"{v / 1_000_000:.1f}M"
                    for v in k_tick_vals
                ]

                fig_amt_lbl = go.Figure(
                    go.Bar(
                        x=amt_lbl_agg["_AMT"],
                        y=amt_lbl_agg["_ORD_LBL"],
                        orientation="h",
                        text=amt_lbl_agg["AMT_K_FMT"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=amt_lbl_agg[["_AMT", "AMT_K_FMT"]].to_numpy(),
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Total Amount: %{customdata[0]:,.2f} (%{customdata[1]})<extra></extra>"
                        ),
                    )
                )

                fig_amt_lbl = style_chart(
                    fig_amt_lbl,
                    height=430,
                    x_title="Total Amount",
                    y_title="Standing Orders Label",
                )
                fig_amt_lbl.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=25, b=50, l=20, r=85),
                )
                fig_amt_lbl.update_xaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=k_tick_vals,
                    ticktext=k_tick_texts,
                    tickangle=0,
                    range=[0, max(upper_bound, top_k_tick)],
                )
                fig_amt_lbl.update_yaxes(showgrid=False)
                st.plotly_chart(
                    fig_amt_lbl,
                    use_container_width=True,
                    key=f"ord_amt_by_label_{ord_filter_sig}",
                )

elif selected_page in ("Transactions & Credit cards Analysis", "Transaction & credit card"):
    st.title("Transaction & credit card")

    def _pick_table(tbl_dict: dict, candidates: list[str]) -> pd.DataFrame:
        if not isinstance(tbl_dict, dict) or not tbl_dict:
            return pd.DataFrame()
        for c in candidates:
            if c in tbl_dict and isinstance(tbl_dict[c], pd.DataFrame):
                return tbl_dict[c].copy()
        lower_map = {str(k).lower(): v for k, v in tbl_dict.items() if isinstance(v, pd.DataFrame)}
        for c in candidates:
            cl = c.lower()
            if cl in lower_map:
                return lower_map[cl].copy()
        for k, v in lower_map.items():
            if any(c.lower() in k for c in candidates):
                return v.copy()
        return pd.DataFrame()

    tx_df = _pick_table(tables, ["transactions", "transaction", "trans", "tx"])
    cards_df = _pick_table(tables, ["cards", "card", "credit_card", "credit_cards"])

    # Detect key columns across transactions & cards tables
    tx_acc_col = find_col(tx_df, ["ACCOUNT_ID", "ACCT_ID", "ACCOUNT"]) if not tx_df.empty else None
    tx_amt_col = (
        find_col(tx_df, ["AMOUNT", "TX_AMOUNT", "TRANSACTION_AMOUNT", "AMT"])
        if not tx_df.empty
        else None
    )
    tx_bal_col = (
        find_col(tx_df, ["BALANCE", "NEW_BALANCE", "ACCT_BALANCE", "RUNNING_BALANCE", "BANK_BALANCE"])
        if not tx_df.empty
        else None
    )
    tx_type_col = (
        find_col(tx_df, ["TYPE", "TX_TYPE", "TRANSACTION_TYPE", "CARD_TYPE"])
        if not tx_df.empty
        else None
    )
    tx_purpose_col = (
        find_col(
            tx_df,
            [
                "TRANSACTION_PURPOSE",
                "PURPOSE",
                "K_SYMBOL",
                "KSYMBOL",
                "CATEGORY",
                "PAYMENT_CATEGORY",
            ],
        )
        if not tx_df.empty
        else None
    )
    tx_date_col = (
        find_col(tx_df, ["DATE", "TX_DATE", "TRANSACTION_DATE", "ORDER_DATE"])
        if not tx_df.empty
        else None
    )
    tx_month_col = (
        find_col(tx_df, ["MONTH", "MONTH_NAME", "TX_MONTH"])
        if not tx_df.empty
        else None
    )

    card_id_col = (
        find_col(cards_df, ["CARD_ID", "DISP_ID", "ACCOUNT_ID", "CLIENT_ID"])
        if not cards_df.empty
        else None
    )
    card_type_col = (
        find_col(cards_df, ["TYPE", "CARD_TYPE"])
        if not cards_df.empty
        else None
    )

    # Normalize Month column (January .. December)
    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    month_num_to_name = {i + 1: m for i, m in enumerate(month_order)}

    if not tx_df.empty:
        if tx_month_col and tx_month_col in tx_df.columns:
            raw_m = tx_df[tx_month_col]
            num_m = pd.to_numeric(raw_m, errors="coerce")
            tx_df["_MONTH"] = num_m.map(month_num_to_name).fillna(
                raw_m.astype(str).str.strip().str.title()
            )
        elif tx_date_col and tx_date_col in tx_df.columns:
            parsed_dt = parse_any_date(tx_df[tx_date_col])
            tx_df["_MONTH"] = parsed_dt.dt.month.map(month_num_to_name)
        else:
            tx_df["_MONTH"] = pd.NA

        # Normalize Transaction purpose labels
        purpose_map = {
            "household payment": "Household Payment",
            "household": "Household Payment",
            "sipo": "Household Payment",
            "insurance payment": "Insurance Payment",
            "insurance": "Insurance Payment",
            "pojistne": "Insurance Payment",
            "interest credited": "Interest Credited",
            "interest": "Interest Credited",
            "urok": "Interest Credited",
            "loan payment": "Loan Payment",
            "loan": "Loan Payment",
            "uver": "Loan Payment",
            "old-age pension": "Old-Age Pension",
            "old age pension": "Old-Age Pension",
            "pension": "Old-Age Pension",
            "duchod": "Old-Age Pension",
            "sanction interest": "Sanction Interest",
            "sanction": "Sanction Interest",
            "statement payment": "Statement Payment",
            "statement": "Statement Payment",
            "unspecified": "Unspecified",
            "other": "Unspecified",
            "": "Unspecified",
        }
        if tx_purpose_col and tx_purpose_col in tx_df.columns:
            tx_df["_PURPOSE"] = (
                tx_df[tx_purpose_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .apply(lambda s: purpose_map.get(s.lower(), s.title() if s else "Unspecified"))
            )
        else:
            tx_df["_PURPOSE"] = "Unspecified"
    else:
        tx_df["_MONTH"] = pd.Series(dtype="object")
        tx_df["_PURPOSE"] = pd.Series(dtype="object")

    # Horizontal slicers placed directly above the KPI cards
    available_months = [
        m for m in month_order
        if not tx_df.empty and m in set(tx_df["_MONTH"].dropna().astype(str).tolist())
    ] or month_order

    standard_purposes = [
        "Household Payment",
        "Insurance Payment",
        "Interest Credited",
        "Loan Payment",
        "Old-Age Pension",
        "Sanction Interest",
        "Statement Payment",
        "Unspecified",
    ]
    found_purposes = (
        sorted(tx_df["_PURPOSE"].dropna().astype(str).unique().tolist())
        if not tx_df.empty
        else []
    )
    available_purposes = standard_purposes + [
        p for p in found_purposes if p not in standard_purposes
    ]

    slicer_col1, slicer_col2 = st.columns(2, gap="medium")
    with slicer_col1:
        with st.expander("Month", expanded=True):
            selected_months = st.multiselect(
                "Select Month",
                options=available_months,
                default=[],
                key="tx_cc_month_filter",
                label_visibility="collapsed",
            )
    with slicer_col2:
        with st.expander("Transaction purpose", expanded=True):
            selected_purposes = st.multiselect(
                "Select Transaction purpose",
                options=available_purposes,
                default=[],
                key="tx_cc_purpose_filter",
                label_visibility="collapsed",
            )

    # Apply slicers to filtered_tx
    filtered_tx = tx_df.copy()
    if not filtered_tx.empty:
        if selected_months:
            filtered_tx = filtered_tx[filtered_tx["_MONTH"].isin(selected_months)]
        if selected_purposes:
            filtered_tx = filtered_tx[filtered_tx["_PURPOSE"].isin(selected_purposes)]

    # Compute KPI metrics
    if not cards_df.empty:
        if card_id_col and card_id_col in cards_df.columns:
            total_card_holders = int(cards_df[card_id_col].nunique())
        else:
            total_card_holders = int(len(cards_df))
    elif not filtered_tx.empty and tx_acc_col and tx_acc_col in filtered_tx.columns:
        total_card_holders = int(filtered_tx[tx_acc_col].nunique())
    else:
        total_card_holders = 0

    type_series = pd.Series(dtype="object")
    if card_type_col and not cards_df.empty and card_type_col in cards_df.columns:
        type_series = cards_df[card_type_col].dropna().astype(str).str.strip()
    elif tx_type_col and not filtered_tx.empty and tx_type_col in filtered_tx.columns:
        type_series = filtered_tx[tx_type_col].dropna().astype(str).str.strip()
    type_series = type_series[(type_series != "") & (~type_series.str.lower().isin(["nan", "none", "null"]))]
    count_of_type = int(type_series.nunique()) if not type_series.empty else 0

    total_transactions = int(len(filtered_tx)) if not filtered_tx.empty else 0

    if not filtered_tx.empty and tx_amt_col and tx_amt_col in filtered_tx.columns:
        amt_vals = pd.to_numeric(filtered_tx[tx_amt_col], errors="coerce").dropna()
        total_tx_amount = float(amt_vals.sum()) if not amt_vals.empty else 0.0
    else:
        total_tx_amount = 0.0

    if not filtered_tx.empty and tx_bal_col and tx_bal_col in filtered_tx.columns:
        bal_vals = pd.to_numeric(filtered_tx[tx_bal_col], errors="coerce").dropna()
        avg_bank_balance = float(bal_vals.mean()) if not bal_vals.empty else 0.0
    else:
        avg_bank_balance = 0.0

    def _fmt_compact(val: float, decimals: int = 2) -> str:
        abs_v = abs(val)
        if abs_v >= 1_000_000_000:
            s = f"{val / 1_000_000_000:.{decimals}f}".rstrip("0").rstrip(".")
            return f"{s}bn"
        if abs_v >= 1_000_000:
            s = f"{val / 1_000_000:.{decimals}f}".rstrip("0").rstrip(".")
            return f"{s}M"
        if abs_v >= 1_000:
            return f"{val / 1_000:.{decimals}f}K"
        return f"{val:,.0f}"

    kpi_cols = st.columns(5, gap="small")
    kpi_specs = [
        ("Total card holders", f"{total_card_holders:,}"),
        ("Count of TYPE", f"{count_of_type:,}"),
        ("Total Transactions", _fmt_compact(float(total_transactions), decimals=2)),
        ("Total transaction amount", _fmt_compact(total_tx_amount, decimals=0)),
        ("Average bank balance", _fmt_compact(avg_bank_balance, decimals=2)),
    ]
    for col, (label, formatted_val) in zip(kpi_cols, kpi_specs):
        with col:
            st.metric(label=label, value=formatted_val)

    st.markdown("---")

    # Dynamic filter signature so Plotly keys refresh cleanly with slicers
    tx_filter_sig = (
        f"{'_'.join(selected_months) if selected_months else 'ALL_M'}__"
        f"{'_'.join(selected_purposes) if selected_purposes else 'ALL_P'}"
    )
    active_filter_badge = (
        ", ".join(selected_months + selected_purposes)
        if (selected_months or selected_purposes)
        else "All Months & Purposes"
    )

    # Resolve disposition / account bridge when Month or Purpose slicers are active
    disp_df = _pick_table(tables, ["disposition", "dispositions", "disp"])
    disp_id_col = find_col(disp_df, ["DISP_ID"]) if not disp_df.empty else None
    disp_acc_col = find_col(disp_df, ["ACCOUNT_ID", "ACCT_ID"]) if not disp_df.empty else None

    cards_work = cards_df.copy()
    if not cards_work.empty and (selected_months or selected_purposes):
        if not filtered_tx.empty and tx_acc_col and tx_acc_col in filtered_tx.columns:
            tx_accs = set(
                filtered_tx[tx_acc_col]
                .dropna()
                .astype(str)
                .str.strip()
                .tolist()
            )
            if card_id_col and card_id_col.upper() == "ACCOUNT_ID":
                cards_work = cards_work[
                    cards_work[card_id_col].astype(str).str.strip().isin(tx_accs)
                ]
            elif (
                not disp_df.empty
                and disp_id_col
                and disp_acc_col
                and card_id_col
                and card_id_col.upper() == "DISP_ID"
            ):
                matching_disp_ids = set(
                    disp_df[
                        disp_df[disp_acc_col].astype(str).str.strip().isin(tx_accs)
                    ][disp_id_col]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .tolist()
                )
                cards_work = cards_work[
                    cards_work[card_id_col].astype(str).str.strip().isin(matching_disp_ids)
                ]
        else:
            cards_work = cards_work.iloc[0:0]

    # Side-by-side Row 1: Left = Card Holders by Card Type Donut | Right = Companion Slot
    cc_row1_left, cc_row1_right = st.columns([1.15, 1.85], gap="large")

    with cc_row1_left:
        st.subheader("Total card holders by Card type")
        st.caption(f"Active filter: {active_filter_badge}")

        if not cards_work.empty and card_type_col and card_type_col in cards_work.columns:
            holder_key = (
                card_id_col
                if (card_id_col and card_id_col in cards_work.columns)
                else None
            )
            ct_df = cards_work[[card_type_col] + ([holder_key] if holder_key else [])].copy()
            ct_df["_CARD_TYPE"] = (
                ct_df[card_type_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.title()
            )
            ct_df = ct_df[
                (ct_df["_CARD_TYPE"] != "")
                & (~ct_df["_CARD_TYPE"].str.lower().isin(["nan", "none", "null"]))
            ]

            if holder_key:
                ct_agg = (
                    ct_df.groupby("_CARD_TYPE", as_index=False)[holder_key]
                    .nunique()
                    .rename(columns={holder_key: "Card_Holders"})
                )
            else:
                ct_agg = (
                    ct_df.groupby("_CARD_TYPE", as_index=False)
                    .size()
                    .rename(columns={"size": "Card_Holders"})
                )

            ct_agg = ct_agg[ct_agg["Card_Holders"] > 0].sort_values(
                "Card_Holders", ascending=False
            ).reset_index(drop=True)

            if ct_agg.empty:
                st.info("No card holders match the current slicer selection.")
            else:
                card_type_colors = {
                    "Classic": "#0088ff",
                    "Junior": "#1e3a8a",
                    "Gold": "#ea580c",
                }
                fallback_palette = ["#0088ff", "#1e3a8a", "#ea580c", "#38bdf8", "#f59e0b"]
                bar_colors = [
                    card_type_colors.get(t, fallback_palette[i % len(fallback_palette)])
                    for i, t in enumerate(ct_agg["_CARD_TYPE"])
                ]

                fig_card_type = go.Figure(
                    go.Pie(
                        labels=ct_agg["_CARD_TYPE"],
                        values=ct_agg["Card_Holders"],
                        hole=0.52,
                        sort=False,
                        direction="clockwise",
                        textinfo="percent",
                        texttemplate="%{percent:.2%}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        marker=dict(
                            colors=bar_colors,
                            line=dict(color="#1e293b", width=2),
                        ),
                        hovertemplate=(
                            "<b>%{label}</b><br>"
                            "Card Holders: %{value:,.0f}<br>"
                            "Share: %{percent:.2%}<extra></extra>"
                        ),
                    )
                )

                fig_card_type = style_chart(
                    fig_card_type,
                    height=380,
                    x_title="",
                    y_title="",
                )
                fig_card_type.update_layout(
                    showlegend=True,
                    legend=dict(
                        title=dict(text="Card type", font=dict(size=12, color="#e2e8f0")),
                        orientation="v",
                        yanchor="middle",
                        y=0.5,
                        xanchor="left",
                        x=1.02,
                        font=dict(size=12, color="#e2e8f0"),
                    ),
                    margin=dict(t=35, b=35, l=35, r=110),
                )
                fig_card_type.update_xaxes(visible=False, showgrid=False)
                fig_card_type.update_yaxes(visible=False, showgrid=False)

                st.plotly_chart(
                    fig_card_type,
                    use_container_width=True,
                    key=f"cc_card_holders_by_type_{tx_filter_sig}",
                )
        else:
            st.info("Could not find card type data in `cards` for the current selection.")

    with cc_row1_right:
        st.subheader("Credit Card Penetration (%) by Segment")
        st.caption(f"Active filter: {active_filter_badge}")

        rfm_df = _pick_table(tables, ["rfm", "rfm_segments", "customer_segments", "segments"])
        rfm_acc_col = find_col(rfm_df, ["ACCOUNT_ID", "ACCT_ID"]) if not rfm_df.empty else None
        rfm_seg_col = (
            find_col(rfm_df, ["SEGMENT", "RFM_SEGMENT", "CLUSTER_LABEL", "CUSTOMER_SEGMENT"])
            if not rfm_df.empty
            else None
        )

        # Resolve account IDs that have a credit card
        card_acc_set: set[str] = set()
        if not cards_df.empty:
            direct_card_acc = find_col(cards_df, ["ACCOUNT_ID", "ACCT_ID"])
            card_disp_col = find_col(cards_df, ["DISP_ID"])
            if direct_card_acc and direct_card_acc in cards_df.columns:
                card_acc_set = set(
                    cards_df[direct_card_acc].dropna().astype(str).str.strip().tolist()
                )
            elif (
                card_disp_col
                and card_disp_col in cards_df.columns
                and not disp_df.empty
                and disp_id_col
                and disp_acc_col
            ):
                card_disp_set = set(
                    cards_df[card_disp_col].dropna().astype(str).str.strip().tolist()
                )
                card_acc_set = set(
                    disp_df[
                        disp_df[disp_id_col].astype(str).str.strip().isin(card_disp_set)
                    ][disp_acc_col]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .tolist()
                )

        if not rfm_df.empty and rfm_acc_col and rfm_seg_col and card_acc_set:
            seg_work = rfm_df[[rfm_acc_col, rfm_seg_col]].copy()
            seg_work["_ACC"] = seg_work[rfm_acc_col].astype(str).str.strip()
            seg_work["_SEG"] = seg_work[rfm_seg_col].fillna("").astype(str).str.strip()
            seg_work = seg_work[
                (seg_work["_ACC"] != "")
                & (~seg_work["_ACC"].str.lower().isin(["nan", "none", "null"]))
                & (seg_work["_SEG"] != "")
                & (~seg_work["_SEG"].str.lower().isin(["nan", "none", "null"]))
            ].drop_duplicates("_ACC")

            # If Month or Transaction purpose slicers are active, restrict to accounts in filtered_tx
            if selected_months or selected_purposes:
                if not filtered_tx.empty and tx_acc_col and tx_acc_col in filtered_tx.columns:
                    active_tx_accs = set(
                        filtered_tx[tx_acc_col].dropna().astype(str).str.strip().tolist()
                    )
                    seg_work = seg_work[seg_work["_ACC"].isin(active_tx_accs)]
                    eligible_card_accs = card_acc_set & active_tx_accs
                else:
                    seg_work = seg_work.iloc[0:0]
                    eligible_card_accs = set()
            else:
                eligible_card_accs = card_acc_set

            if seg_work.empty:
                st.info("No segment penetration data matches the current filter.")
            else:
                seg_work["_HAS_CARD"] = seg_work["_ACC"].isin(eligible_card_accs).astype(int)
                pen_agg = (
                    seg_work.groupby("_SEG", as_index=False)
                    .agg(
                        With_Cards=("_HAS_CARD", "sum"),
                        Total_Accounts=("_ACC", "nunique"),
                    )
                )
                pen_agg = pen_agg[pen_agg["Total_Accounts"] > 0].copy()
                pen_agg["Penetration"] = pen_agg["With_Cards"] / pen_agg["Total_Accounts"]
                pen_agg = pen_agg.sort_values(
                    ["Penetration", "With_Cards"], ascending=[False, False]
                ).reset_index(drop=True)

                # Reverse so highest penetration renders at the top of horizontal bars
                pen_plot = pen_agg.iloc[::-1].reset_index(drop=True)
                pen_plot["PEN_FMT"] = pen_plot["Penetration"].apply(lambda v: f"{v:.2f}")

                max_pen = float(pen_plot["Penetration"].max()) if not pen_plot.empty else 0.4
                upper_x = max(0.45, min(1.0, max_pen * 1.22))

                fig_cc_pen = go.Figure(
                    go.Bar(
                        x=pen_plot["Penetration"],
                        y=pen_plot["_SEG"],
                        orientation="h",
                        text=pen_plot["PEN_FMT"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=pen_plot[["With_Cards", "Total_Accounts", "PEN_FMT"]].to_numpy(),
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Credit Card Penetration: %{customdata[2]}<br>"
                            "Accounts with Cards: %{customdata[0]:.0f} / %{customdata[1]:.0f}<extra></extra>"
                        ),
                    )
                )

                fig_cc_pen = style_chart(
                    fig_cc_pen,
                    height=380,
                    x_title="Credit Card Penetration (%)",
                    y_title="Segment",
                )
                fig_cc_pen.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=25, b=45, l=20, r=55),
                )
                fig_cc_pen.update_xaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=[0.0, 0.2, 0.4],
                    ticktext=["0.0", "0.2", "0.4"],
                    range=[0, upper_x],
                )
                fig_cc_pen.update_yaxes(showgrid=False)

                st.plotly_chart(
                    fig_cc_pen,
                    use_container_width=True,
                    key=f"cc_pen_by_seg_{tx_filter_sig}",
                )
        else:
            st.info("Could not join `rfm` segments with credit card accounts.")


    st.markdown("---")

    # Side-by-side Row 2: Left = Total cards issued by Year | Right = Total Transactions by TYPE
    cc_row2_left, cc_row2_right = st.columns([1.45, 1.35], gap="large")

    with cc_row2_left:
        st.subheader("Total cards issued by Year")
        st.caption(f"Active filter: {active_filter_badge}")

        card_date_col = (
            find_col(
                cards_work,
                ["ISSUED", "ISSUE_DATE", "ISSUED_DATE", "CARD_DATE", "DATE", "CREATED_AT"],
            )
            if not cards_work.empty
            else None
        )
        card_year_col = (
            find_col(cards_work, ["YEAR", "ISSUE_YEAR", "ISSUED_YEAR"])
            if not cards_work.empty
            else None
        )

        if not cards_work.empty and (card_date_col or card_year_col):
            yr_df = cards_work.copy()
            if card_year_col and card_year_col in yr_df.columns:
                yr_series = pd.to_numeric(yr_df[card_year_col], errors="coerce")
            else:
                parsed_card_dt = parse_any_date(yr_df[card_date_col])
                yr_series = parsed_card_dt.dt.year

            yr_df["_YEAR"] = yr_series
            yr_df = yr_df[yr_df["_YEAR"].notna()].copy()
            yr_df["_YEAR_INT"] = yr_df["_YEAR"].astype(int)
            yr_df = yr_df[(yr_df["_YEAR_INT"] >= 1900) & (yr_df["_YEAR_INT"] <= 2100)]

            if yr_df.empty:
                st.info("No card issue year data matches the current selection.")
            else:
                holder_key_r2 = (
                    card_id_col
                    if (card_id_col and card_id_col in yr_df.columns)
                    else None
                )
                if holder_key_r2:
                    yr_agg = (
                        yr_df.groupby("_YEAR_INT", as_index=False)[holder_key_r2]
                        .nunique()
                        .rename(columns={holder_key_r2: "Cards_Issued"})
                    )
                else:
                    yr_agg = (
                        yr_df.groupby("_YEAR_INT", as_index=False)
                        .size()
                        .rename(columns={"size": "Cards_Issued"})
                    )

                yr_agg = yr_agg.sort_values("_YEAR_INT", ascending=True).reset_index(drop=True)
                yr_agg["_YEAR_STR"] = yr_agg["_YEAR_INT"].astype(str)

                max_cards_yr = int(yr_agg["Cards_Issued"].max()) if not yr_agg.empty else 450
                y_top = max(500, int(((max_cards_yr * 1.18) // 100 + 1) * 100))
                y_step = 200 if y_top <= 1_000 else max(200, int(((y_top // 5) // 100 + 1) * 100))
                y_ticks = list(range(0, y_top + 1, y_step))

                fig_cards_yr = go.Figure(
                    go.Bar(
                        x=yr_agg["_YEAR_STR"],
                        y=yr_agg["Cards_Issued"],
                        text=yr_agg["Cards_Issued"],
                        texttemplate="%{text:,.0f}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>Year: %{x}</b><br>"
                            "Total cards issued: %{y:,.0f}<extra></extra>"
                        ),
                    )
                )

                fig_cards_yr = style_chart(
                    fig_cards_yr,
                    height=380,
                    x_title="Year",
                    y_title="Total cards issued",
                )
                fig_cards_yr.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=35, b=45, l=25, r=20),
                )
                fig_cards_yr.update_xaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    type="category",
                )
                fig_cards_yr.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=y_ticks,
                    ticktext=[f"{v:,}" for v in y_ticks],
                    range=[0, max(y_top, max_cards_yr * 1.18)],
                )

                st.plotly_chart(
                    fig_cards_yr,
                    use_container_width=True,
                    key=f"cc_cards_issued_by_year_{tx_filter_sig}",
                )
        else:
            st.info("Could not find card issue date or year column in `cards`.")

    with cc_row2_right:
        st.subheader("Total Transactions by TYPE")
        st.caption(f"Active filter: {active_filter_badge}")

        if not filtered_tx.empty and tx_type_col and tx_type_col in filtered_tx.columns:
            t_df = filtered_tx[[tx_type_col]].copy()
            t_df["_TX_TYPE"] = (
                t_df[tx_type_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.title()
            )
            t_df = t_df[
                (t_df["_TX_TYPE"] != "")
                & (~t_df["_TX_TYPE"].str.lower().isin(["nan", "none", "null"]))
            ]

            t_agg = (
                t_df.groupby("_TX_TYPE", as_index=False)
                .size()
                .rename(columns={"size": "Tx_Count"})
                .sort_values("Tx_Count", ascending=False)
                .reset_index(drop=True)
            )

            if t_agg.empty:
                st.info("No transaction TYPE breakdown available for the current selection.")
            else:
                tx_type_colors = {
                    "Withdrawal": "#0088ff",
                    "Credit": "#1e3a8a",
                    "Collection From Another Bank": "#ea580c",
                }
                fallback_tx_colors = ["#0088ff", "#1e3a8a", "#ea580c", "#38bdf8"]
                pie_colors = [
                    tx_type_colors.get(lbl, fallback_tx_colors[i % len(fallback_tx_colors)])
                    for i, lbl in enumerate(t_agg["_TX_TYPE"])
                ]

                fig_tx_type = go.Figure(
                    go.Pie(
                        labels=t_agg["_TX_TYPE"],
                        values=t_agg["Tx_Count"],
                        hole=0.0,
                        sort=False,
                        direction="clockwise",
                        textinfo="percent",
                        texttemplate="%{percent:.0%}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        marker=dict(
                            colors=pie_colors,
                            line=dict(color="#1e293b", width=1.5),
                        ),
                        hovertemplate=(
                            "<b>%{label}</b><br>"
                            "Transactions: %{value:,.0f}<br>"
                            "Share: %{percent:.2%}<extra></extra>"
                        ),
                    )
                )

                fig_tx_type = style_chart(
                    fig_tx_type,
                    height=380,
                    x_title="",
                    y_title="",
                )
                fig_tx_type.update_layout(
                    showlegend=True,
                    legend=dict(
                        title=dict(text="TYPE", font=dict(size=12, color="#e2e8f0")),
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="center",
                        x=0.5,
                        font=dict(size=12, color="#e2e8f0"),
                    ),
                    margin=dict(t=55, b=25, l=35, r=35),
                )
                fig_tx_type.update_xaxes(visible=False, showgrid=False)
                fig_tx_type.update_yaxes(visible=False, showgrid=False)

                st.plotly_chart(
                    fig_tx_type,
                    use_container_width=True,
                    key=f"cc_tx_by_type_{tx_filter_sig}",
                )
        else:
            st.info("Could not find transaction `TYPE` column in `transactions`.")

    st.markdown("---")

    # Side-by-side Row 3: Left = Avg Transactions per Account by Segment | Right = Total Amount by Transaction type
    cc_row3_left, cc_row3_right = st.columns([1.25, 1.25], gap="large")

    with cc_row3_left:
        st.subheader("Avg Transactions per Account by Segment")
        st.caption(f"Active filter: {active_filter_badge}")

        if (
            not filtered_tx.empty
            and tx_acc_col
            and tx_acc_col in filtered_tx.columns
            and not rfm_df.empty
            and rfm_acc_col
            and rfm_seg_col
        ):
            tx_acc_cnt = (
                filtered_tx.dropna(subset=[tx_acc_col])
                .assign(_ACC=lambda d: d[tx_acc_col].astype(str).str.strip())
                .pipe(
                    lambda d: d[
                        (d["_ACC"] != "")
                        & (~d["_ACC"].str.lower().isin(["nan", "none", "null"]))
                    ]
                )
                .groupby("_ACC", as_index=False)
                .size()
                .rename(columns={"size": "_TX_CNT"})
            )

            rfm_seg_map = (
                rfm_df[[rfm_acc_col, rfm_seg_col]]
                .assign(
                    _ACC=lambda d: d[rfm_acc_col].astype(str).str.strip(),
                    _SEG=lambda d: d[rfm_seg_col].fillna("").astype(str).str.strip(),
                )
                .pipe(
                    lambda d: d[
                        (d["_ACC"] != "")
                        & (~d["_ACC"].str.lower().isin(["nan", "none", "null"]))
                        & (d["_SEG"] != "")
                        & (~d["_SEG"].str.lower().isin(["nan", "none", "null"]))
                    ]
                )
                .drop_duplicates("_ACC")[["_ACC", "_SEG"]]
            )

            seg_tx_df = tx_acc_cnt.merge(rfm_seg_map, on="_ACC", how="inner")

            if seg_tx_df.empty:
                st.info("No account transaction counts matched to segments for the current filter.")
            else:
                overall_avg_tx = float(seg_tx_df["_TX_CNT"].mean())
                seg_avg_agg = (
                    seg_tx_df.groupby("_SEG", as_index=False)["_TX_CNT"]
                    .mean()
                    .rename(columns={"_TX_CNT": "Avg_Tx"})
                    .sort_values("Avg_Tx", ascending=False)
                    .reset_index(drop=True)
                )

                # Reverse so highest segment renders at the top
                seg_avg_plot = seg_avg_agg.iloc[::-1].reset_index(drop=True)
                seg_avg_plot["AVG_INT_FMT"] = seg_avg_plot["Avg_Tx"].apply(
                    lambda v: f"{round(float(v)):,}"
                )

                max_avg_tx = max(
                    float(seg_avg_plot["Avg_Tx"].max()),
                    overall_avg_tx,
                    1.0,
                )
                x_max_avg = max(220.0, max_avg_tx * 1.22)
                avg_step = 100 if x_max_avg <= 260 else max(100, int(((x_max_avg // 3) // 50 + 1) * 50))
                avg_top_tick = int(((x_max_avg + avg_step - 1) // avg_step) * avg_step)
                avg_ticks = list(range(0, avg_top_tick + 1, avg_step))

                fig_avg_tx_seg = go.Figure(
                    go.Bar(
                        x=seg_avg_plot["Avg_Tx"],
                        y=seg_avg_plot["_SEG"],
                        orientation="h",
                        text=seg_avg_plot["AVG_INT_FMT"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=seg_avg_plot[["Avg_Tx", "AVG_INT_FMT"]].to_numpy(),
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Avg Transactions / Account: %{customdata[0]:.2f} (%{customdata[1]})<extra></extra>"
                        ),
                    )
                )

                fig_avg_tx_seg = style_chart(
                    fig_avg_tx_seg,
                    height=390,
                    x_title="Avg Transactions per Account",
                    y_title="Segment",
                )
                fig_avg_tx_seg.add_vline(
                    x=overall_avg_tx,
                    line_width=2.2,
                    line_dash="dash",
                    line_color="#14b8a6",
                )
                fig_avg_tx_seg.add_annotation(
                    x=overall_avg_tx,
                    y=-0.16,
                    yref="paper",
                    text=f"{overall_avg_tx:.2f}",
                    showarrow=False,
                    xanchor="center",
                    yanchor="top",
                    font=dict(size=11, color="#5eead4"),
                )
                fig_avg_tx_seg.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=25, b=62, l=20, r=50),
                )
                fig_avg_tx_seg.update_xaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=avg_ticks,
                    ticktext=[f"{v:,}" for v in avg_ticks],
                    range=[0, max(x_max_avg, avg_top_tick)],
                )
                fig_avg_tx_seg.update_yaxes(showgrid=False)

                st.plotly_chart(
                    fig_avg_tx_seg,
                    use_container_width=True,
                    key=f"cc_avg_tx_by_seg_{tx_filter_sig}",
                )
        else:
            st.info("Could not calculate segment transaction averages for the current selection.")

    with cc_row3_right:
        st.subheader("Total Amount by Transaction type")
        st.caption(f"Active filter: {active_filter_badge}")

        if (
            not filtered_tx.empty
            and tx_type_col
            and tx_type_col in filtered_tx.columns
            and tx_amt_col
            and tx_amt_col in filtered_tx.columns
        ):
            amt_type_df = filtered_tx[[tx_type_col, tx_amt_col]].copy()
            amt_type_df["_TX_TYPE"] = (
                amt_type_df[tx_type_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.title()
            )
            amt_type_df["_AMT"] = pd.to_numeric(amt_type_df[tx_amt_col], errors="coerce")
            amt_type_df = amt_type_df[
                (amt_type_df["_TX_TYPE"] != "")
                & (~amt_type_df["_TX_TYPE"].str.lower().isin(["nan", "none", "null"]))
                & amt_type_df["_AMT"].notna()
                & np.isfinite(amt_type_df["_AMT"])
            ]

            amt_type_agg = (
                amt_type_df.groupby("_TX_TYPE", as_index=False)["_AMT"]
                .sum()
                .sort_values("_AMT", ascending=False)
                .reset_index(drop=True)
            )

            if amt_type_agg.empty:
                st.info("No transaction amount data by TYPE for the current selection.")
            else:
                def _fmt_amt_axis(val: float, is_tick: bool = False) -> str:
                    abs_v = abs(val)
                    if abs_v >= 1_000_000_000:
                        return f"{val / 1_000_000_000:.1f}bn" if is_tick else f"{val / 1_000_000_000:.2f}bn"
                    if abs_v >= 1_000_000:
                        return f"{val / 1_000_000:.1f}M" if is_tick else f"{val / 1_000_000:.2f}M"
                    if abs_v >= 1_000:
                        return f"{val / 1_000:.0f}K" if is_tick else f"{val / 1_000:.1f}K"
                    return f"{val:.0f}"

                amt_type_agg["AMT_LBL"] = amt_type_agg["_AMT"].apply(
                    lambda v: _fmt_amt_axis(float(v), is_tick=False)
                )

                type_bar_colors = {
                    "Credit": "#0088ff",
                    "Withdrawal": "#134e4a",
                    "Collection From Another Bank": "#ea580c",
                }
                fallback_bar_colors = ["#0088ff", "#134e4a", "#ea580c", "#38bdf8"]
                bar_type_colors = [
                    type_bar_colors.get(t, fallback_bar_colors[i % len(fallback_bar_colors)])
                    for i, t in enumerate(amt_type_agg["_TX_TYPE"])
                ]

                raw_max_amt = float(amt_type_agg["_AMT"].max())
                safe_max_amt = raw_max_amt if (np.isfinite(raw_max_amt) and raw_max_amt > 0) else 1.0
                y_upper = safe_max_amt * 1.18

                # Build ~5-6 clean ticks without ever generating huge ranges
                if safe_max_amt >= 1_000_000_000:
                    step_amt = 500_000_000
                elif safe_max_amt >= 100_000_000:
                    step_amt = max(50_000_000, int(((y_upper / 5) // 50_000_000 + 1) * 50_000_000))
                elif safe_max_amt >= 1_000_000:
                    step_amt = max(500_000, int(((y_upper / 5) // 500_000 + 1) * 500_000))
                else:
                    step_amt = max(1_000, int(((y_upper / 5) // 1_000 + 1) * 1_000))

                top_amt_tick = int(((y_upper + step_amt - 1) // step_amt) * step_amt)
                amt_tick_vals = [i * step_amt for i in range(int(top_amt_tick // step_amt) + 1)]
                amt_tick_texts = [_fmt_amt_axis(float(v), is_tick=True) for v in amt_tick_vals]

                fig_amt_type = go.Figure(
                    go.Bar(
                        x=amt_type_agg["_TX_TYPE"],
                        y=amt_type_agg["_AMT"],
                        text=amt_type_agg["AMT_LBL"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=amt_type_agg[["_AMT", "AMT_LBL"]].to_numpy(),
                        marker=dict(color=bar_type_colors, line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Total Amount: %{customdata[0]:,.2f} (%{customdata[1]})<extra></extra>"
                        ),
                    )
                )

                fig_amt_type = style_chart(
                    fig_amt_type,
                    height=390,
                    x_title="Transaction type",
                    y_title="Total Amount",
                )
                fig_amt_type.update_layout(
                    uniformtext=dict(minsize=11, mode="show"),
                    margin=dict(t=35, b=45, l=25, r=20),
                )
                fig_amt_type.update_xaxes(
                    showgrid=False,
                    type="category",
                )
                fig_amt_type.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=amt_tick_vals,
                    ticktext=amt_tick_texts,
                    range=[0, max(y_upper, float(top_amt_tick))],
                )

                st.plotly_chart(
                    fig_amt_type,
                    use_container_width=True,
                    key=f"cc_amt_by_tx_type_{tx_filter_sig}",
                )
        else:
            st.info("Could not find transaction `TYPE` or amount columns in `transactions`.")

    st.markdown("---")

    # Full-width Row 4: Total transactions by Year and Month
    st.subheader("Total transactions by Year and Month")
    st.caption(f"Active filter: {active_filter_badge}")

    if not filtered_tx.empty and (
        (tx_date_col and tx_date_col in filtered_tx.columns)
        or (tx_month_col and tx_month_col in filtered_tx.columns)
    ):
        ts_df = filtered_tx.copy()
        month_abbr_map = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
        }
        month_name_to_num = {m.lower(): i + 1 for i, m in enumerate(month_order)}

        if tx_date_col and tx_date_col in ts_df.columns:
            raw_dt = ts_df[tx_date_col]
            if pd.api.types.is_datetime64_any_dtype(raw_dt):
                parsed_ts_dt = pd.to_datetime(raw_dt, errors="coerce")
            else:
                parsed_ts_dt = parse_any_date(raw_dt)

            still_na = parsed_ts_dt.isna()
            if still_na.any():
                s_sub = (
                    raw_dt[still_na]
                    .astype(str)
                    .str.strip()
                    .str.replace(r"\.0$", "", regex=True)
                )

                # 1) 6-digit YYMMDD (Berka standard: e.g. 930101 -> 1993-01-01)
                m6 = s_sub.str.fullmatch(r"\d{6}")
                if m6.any():
                    s6 = s_sub[m6].apply(
                        lambda v: f"{'19' if int(v[:2]) >= 50 else '20'}{v}"
                    )
                    parsed_ts_dt.loc[still_na & m6] = pd.to_datetime(
                        s6, format="%Y%m%d", errors="coerce"
                    )

                # 2) 8-digit YYYYMMDD
                still_na2 = parsed_ts_dt.isna()
                if still_na2.any():
                    s_sub2 = (
                        raw_dt[still_na2]
                        .astype(str)
                        .str.strip()
                        .str.replace(r"\.0$", "", regex=True)
                    )
                    m8 = s_sub2.str.fullmatch(r"\d{8}")
                    if m8.any():
                        parsed_ts_dt.loc[still_na2 & m8] = pd.to_datetime(
                            s_sub2[m8], format="%Y%m%d", errors="coerce"
                        )

                # 3) Generic pandas fallback for remaining strings
                still_na3 = parsed_ts_dt.isna()
                if still_na3.any():
                    parsed_ts_dt.loc[still_na3] = pd.to_datetime(
                        raw_dt[still_na3], errors="coerce"
                    )

            ts_df["_DT"] = parsed_ts_dt
            ts_df = ts_df[ts_df["_DT"].notna()].copy()
            ts_df["_YR"] = ts_df["_DT"].dt.year.astype(int)
            ts_df["_MO"] = ts_df["_DT"].dt.month.astype(int)
        else:
            ts_df["_MO"] = (
                pd.to_numeric(ts_df[tx_month_col], errors="coerce")
                .fillna(
                    ts_df[tx_month_col]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .map(month_name_to_num)
                )
            )
            ts_df = ts_df[ts_df["_MO"].notna()].copy()
            ts_df["_MO"] = ts_df["_MO"].astype(int)
            yr_cand = find_col(ts_df, ["YEAR", "TX_YEAR"])
            if yr_cand and yr_cand in ts_df.columns:
                ts_df["_YR"] = pd.to_numeric(ts_df[yr_cand], errors="coerce")
                ts_df = ts_df[ts_df["_YR"].notna()].copy()
                ts_df["_YR"] = ts_df["_YR"].astype(int)
            else:
                ts_df["_YR"] = 1997

        ts_df = ts_df[(ts_df["_YR"] >= 1900) & (ts_df["_YR"] <= 2100) & (ts_df["_MO"].between(1, 12))]

        if ts_df.empty:
            st.info("No valid Year and Month transaction dates match the current filter.")
        else:
            ts_df["_PERIOD_KEY"] = ts_df["_YR"] * 100 + ts_df["_MO"]
            ts_df["_PERIOD_LBL"] = (
                ts_df["_MO"].map(month_abbr_map) + " " + ts_df["_YR"].astype(str)
            )

            ts_agg = (
                ts_df.groupby(["_PERIOD_KEY", "_PERIOD_LBL"], as_index=False)
                .size()
                .rename(columns={"size": "Tx_Count"})
                .sort_values("_PERIOD_KEY", ascending=True)
                .reset_index(drop=True)
            )

            n_pts = len(ts_agg)
            vals_list = ts_agg["Tx_Count"].tolist()
            label_texts = []
            label_positions = []
            for idx, v in enumerate(vals_list):
                k_str = f"{round(v / 1_000):,}K"
                if n_pts <= 12 or idx == 0 or idx == n_pts - 1:
                    show_lbl = True
                else:
                    prev_v = vals_list[idx - 1]
                    next_v = vals_list[idx + 1]
                    is_extrema = (v >= prev_v and v >= next_v) or (v <= prev_v and v <= next_v)
                    prev_labeled = idx > 0 and label_texts[idx - 1] != ""
                    show_lbl = bool(is_extrema and not prev_labeled)

                label_texts.append(k_str if show_lbl else "")
                if idx == 0:
                    label_positions.append("top left")
                elif idx == n_pts - 1:
                    label_positions.append("top right")
                else:
                    label_positions.append("top center")

            ts_agg["LBL_TEXT"] = label_texts
            ts_agg["K_EXACT"] = ts_agg["Tx_Count"].apply(lambda v: f"{v / 1_000:.1f}K")

            if n_pts > 6:
                tick_indices = [
                    i for i, lbl in enumerate(ts_agg["_PERIOD_LBL"])
                    if lbl.startswith("Jan ") or lbl.startswith("Jul ")
                ]
                if not tick_indices:
                    step_idx = max(1, n_pts // 6)
                    tick_indices = list(range(0, n_pts, step_idx))
            else:
                tick_indices = list(range(n_pts))

            x_tick_vals = [ts_agg.loc[i, "_PERIOD_LBL"] for i in tick_indices]
            x_tick_texts = x_tick_vals

            max_tx = float(ts_agg["Tx_Count"].max())
            min_tx = float(ts_agg["Tx_Count"].min())
            y_min_plot = 0.0 if min_tx < 12_000 else max(0.0, (min_tx * 0.85 // 5_000) * 5_000)
            y_top = max(25_000.0, ((max_tx * 1.15) // 10_000 + 1) * 10_000)
            y_tick_vals = list(range(int(y_min_plot), int(y_top) + 1, 10_000))
            y_tick_texts = [f"{v // 1_000}K" for v in y_tick_vals]

            fig_ts_ym = go.Figure(
                go.Scatter(
                    x=ts_agg["_PERIOD_LBL"],
                    y=ts_agg["Tx_Count"],
                    mode="lines+markers+text",
                    text=ts_agg["LBL_TEXT"],
                    textposition=label_positions,
                    textfont=dict(size=11, color="#cbd5e1"),
                    line=dict(color="#0088ff", width=2.8),
                    marker=dict(
                        size=7.5,
                        color="#0088ff",
                        line=dict(color="#475569", width=1.8),
                    ),
                    fill="tozeroy",
                    fillcolor="rgba(0, 136, 255, 0.32)",
                    customdata=ts_agg[["Tx_Count", "K_EXACT"]].to_numpy(),
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Total transactions: %{customdata[0]:,.0f} (%{customdata[1]})<extra></extra>"
                    ),
                )
            )

            fig_ts_ym = style_chart(
                fig_ts_ym,
                height=390,
                x_title="Year",
                y_title="Total transactions",
            )
            fig_ts_ym.update_layout(
                margin=dict(t=45, b=55, l=55, r=85),
            )
            fig_ts_ym.update_xaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                type="category",
                tickvals=x_tick_vals,
                ticktext=x_tick_texts,
            )
            fig_ts_ym.update_yaxes(
                showgrid=True,
                gridcolor="#334155",
                griddash="dot",
                tickvals=y_tick_vals,
                ticktext=y_tick_texts,
                range=[y_min_plot, max(y_top, max_tx * 1.15)],
            )

            st.plotly_chart(
                fig_ts_ym,
                use_container_width=True,
                key=f"cc_tx_by_year_month_{tx_filter_sig}",
            )
            st.caption(f"Plotted rows: {len(ts_df):,} across {n_pts} Year-Month periods")

    st.markdown("---")

    # Side-by-side Row 5: Left = Total Transactions and Total Amount by OPERATION | Right = Total transactions by Transaction purpose
    cc_row5_left, cc_row5_right = st.columns([1.35, 1.35], gap="large")

    with cc_row5_left:
        st.subheader("Total Transactions and Total Amount by OPERATION")
        st.caption(f"Active filter: {active_filter_badge}")

        op_col = (
            find_col(filtered_tx, ["OPERATION", "OP_TYPE", "OPERATION_TYPE", "TX_OPERATION"])
            if not filtered_tx.empty
            else None
        )

        if not filtered_tx.empty and op_col and op_col in filtered_tx.columns:
            op_df = filtered_tx.copy()
            op_df["_OP"] = (
                op_df[op_col]
                .fillna("Unspecified")
                .astype(str)
                .str.strip()
            )
            op_df.loc[
                op_df["_OP"].str.lower().isin(["", "nan", "none", "null"]),
                "_OP",
            ] = "Unspecified"

            if tx_amt_col and tx_amt_col in op_df.columns:
                op_df["_AMT"] = pd.to_numeric(op_df[tx_amt_col], errors="coerce").fillna(0.0)
            else:
                op_df["_AMT"] = 0.0

            op_agg = (
                op_df.groupby("_OP", as_index=False)
                .agg(
                    Total_Transactions=("_OP", "size"),
                    Total_Amount=("_AMT", "sum"),
                )
                .sort_values("Total_Transactions", ascending=False)
                .reset_index(drop=True)
            )

            if op_agg.empty:
                st.info("No OPERATION breakdown available for the current filter.")
            else:
                def _fmt_tx_label(val: float) -> str:
                    if abs(val) >= 1_000_000:
                        return f"{val / 1_000_000:.2f}M"
                    if abs(val) >= 1_000:
                        return f"{val / 1_000:.1f}K"
                    return f"{val:,.0f}"

                def _fmt_amt_label(val: float) -> str:
                    abs_v = abs(val)
                    if abs_v >= 1_000_000_000:
                        return f"{val / 1_000_000_000:.2f}bn"
                    if abs_v >= 1_000_000:
                        return f"{val / 1_000_000:.1f}M"
                    if abs_v >= 1_000:
                        return f"{val / 1_000:.0f}K"
                    return f"{val:,.0f}"

                def _fmt_log_m_tick(m_val: float) -> str:
                    if m_val < 1.0:
                        return f"{m_val:g}M"
                    return f"{int(round(m_val)):,}M"

                # Convert both metrics to millions; keep strictly positive values for log scale
                op_agg["TX_M"] = (op_agg["Total_Transactions"] / 1_000_000.0).clip(lower=1e-4)
                op_agg["AMT_M"] = (op_agg["Total_Amount"] / 1_000_000.0).clip(lower=1e-4)

                op_agg["TX_LBL"] = op_agg["Total_Transactions"].apply(
                    lambda v: _fmt_tx_label(float(v))
                )
                op_agg["AMT_LBL"] = op_agg["Total_Amount"].apply(
                    lambda v: _fmt_amt_label(float(v))
                )

                # Reverse so highest operation sits at the top of horizontal bars
                op_plot = op_agg.iloc[::-1].reset_index(drop=True)

                min_pos_m = max(
                    1e-4,
                    min(float(op_plot["TX_M"].min()), float(op_plot["AMT_M"].min())),
                )
                max_pos_m = max(float(op_plot["TX_M"].max()), float(op_plot["AMT_M"].max()), 1.0)

                # Choose clean decade ticks in millions (e.g., 0.01M, 0.1M, 1M, 10M, 100M, 1000M)
                exp_low = max(-4, int(np.floor(np.log10(min_pos_m * 0.8))))
                exp_high = int(np.ceil(np.log10(max_pos_m * 2.2)))
                log_ticks = [float(10 ** e) for e in range(exp_low, exp_high + 1)]
                log_tick_texts = [_fmt_log_m_tick(t) for t in log_ticks]

                # In log10 space, pad right side by ~1.4 decades so outside text labels fit cleanly
                x_log_min = np.log10(log_ticks[0])
                x_log_max = np.log10(max_pos_m) + 1.35

                fig_op = go.Figure()

                # Total Amount first, Total Transactions second -> Transactions sits on top in horizontal group
                fig_op.add_trace(
                    go.Bar(
                        name="Total Amount",
                        x=op_plot["AMT_M"],
                        y=op_plot["_OP"],
                        orientation="h",
                        text=op_plot["AMT_LBL"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=11, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=op_plot[["Total_Amount", "AMT_LBL"]].to_numpy(),
                        marker=dict(color="#1e3a8a", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Total Amount: %{customdata[0]:,.2f} (%{customdata[1]})<extra></extra>"
                        ),
                    )
                )

                fig_op.add_trace(
                    go.Bar(
                        name="Total Transactions",
                        x=op_plot["TX_M"],
                        y=op_plot["_OP"],
                        orientation="h",
                        text=op_plot["TX_LBL"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=11, color="#38bdf8"),
                        cliponaxis=False,
                        customdata=op_plot[["Total_Transactions", "TX_LBL"]].to_numpy(),
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Total Transactions: %{customdata[0]:,.0f} (%{customdata[1]})<extra></extra>"
                        ),
                    )
                )

                fig_op = style_chart(
                    fig_op,
                    height=430,
                    x_title="Total Transactions and Total Amount (Log Scale, in M)",
                    y_title="OPERATION",
                )
                fig_op.update_layout(
                    barmode="group",
                    bargap=0.28,
                    bargroupgap=0.12,
                    uniformtext=dict(minsize=10, mode="show"),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.03,
                        xanchor="left",
                        x=0.0,
                        traceorder="reversed",
                        font=dict(size=12, color="#e2e8f0"),
                    ),
                    margin=dict(t=58, b=55, l=25, r=60),
                )
                fig_op.update_xaxes(
                    type="log",
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=log_ticks,
                    ticktext=log_tick_texts,
                    range=[x_log_min, x_log_max],
                )
                fig_op.update_yaxes(showgrid=False)

                st.plotly_chart(
                    fig_op,
                    use_container_width=True,
                    key=f"cc_tx_amt_by_op_{tx_filter_sig}",
                )
        else:
            st.info("Could not find `OPERATION` column in `transactions`.")


    st.markdown("---")

    # Full-width Row 6: Total Transaction Amount by Year and Month
    st.subheader("Total Transaction Amount by Year and Month")
    st.caption(f"Active filter: {active_filter_badge}")

    if (
        not filtered_tx.empty
        and tx_amt_col
        and tx_amt_col in filtered_tx.columns
        and (
            (tx_date_col and tx_date_col in filtered_tx.columns)
            or (tx_month_col and tx_month_col in filtered_tx.columns)
        )
    ):
        amt_ts_df = filtered_tx.copy()
        amt_ts_df["_AMT"] = pd.to_numeric(amt_ts_df[tx_amt_col], errors="coerce")
        amt_ts_df = amt_ts_df[
            amt_ts_df["_AMT"].notna() & np.isfinite(amt_ts_df["_AMT"])
        ].copy()

        month_full_map = {
            1: "January", 2: "February", 3: "March", 4: "April",
            5: "May", 6: "June", 7: "July", 8: "August",
            9: "September", 10: "October", 11: "November", 12: "December",
        }
        month_name_to_num_6 = {m.lower(): i + 1 for i, m in enumerate(month_order)}

        if tx_date_col and tx_date_col in amt_ts_df.columns:
            raw_dt6 = amt_ts_df[tx_date_col]
            if pd.api.types.is_datetime64_any_dtype(raw_dt6):
                parsed_dt6 = pd.to_datetime(raw_dt6, errors="coerce")
            else:
                parsed_dt6 = parse_any_date(raw_dt6)

            still_na6 = parsed_dt6.isna()
            if still_na6.any():
                s_sub6 = (
                    raw_dt6[still_na6]
                    .astype(str)
                    .str.strip()
                    .str.replace(r"\.0$", "", regex=True)
                )
                m6_6 = s_sub6.str.fullmatch(r"\d{6}")
                if m6_6.any():
                    s6_6 = s_sub6[m6_6].apply(
                        lambda v: f"{'19' if int(v[:2]) >= 50 else '20'}{v}"
                    )
                    parsed_dt6.loc[still_na6 & m6_6] = pd.to_datetime(
                        s6_6, format="%Y%m%d", errors="coerce"
                    )

                still_na6_2 = parsed_dt6.isna()
                if still_na6_2.any():
                    s_sub6_2 = (
                        raw_dt6[still_na6_2]
                        .astype(str)
                        .str.strip()
                        .str.replace(r"\.0$", "", regex=True)
                    )
                    m8_6 = s_sub6_2.str.fullmatch(r"\d{8}")
                    if m8_6.any():
                        parsed_dt6.loc[still_na6_2 & m8_6] = pd.to_datetime(
                            s_sub6_2[m8_6], format="%Y%m%d", errors="coerce"
                        )

                still_na6_3 = parsed_dt6.isna()
                if still_na6_3.any():
                    parsed_dt6.loc[still_na6_3] = pd.to_datetime(
                        raw_dt6[still_na6_3], errors="coerce"
                    )

            amt_ts_df["_DT"] = parsed_dt6
            amt_ts_df = amt_ts_df[amt_ts_df["_DT"].notna()].copy()
            amt_ts_df["_YR"] = amt_ts_df["_DT"].dt.year.astype(int)
            amt_ts_df["_MO"] = amt_ts_df["_DT"].dt.month.astype(int)
        else:
            amt_ts_df["_MO"] = (
                pd.to_numeric(amt_ts_df[tx_month_col], errors="coerce")
                .fillna(
                    amt_ts_df[tx_month_col]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .map(month_name_to_num_6)
                )
            )
            amt_ts_df = amt_ts_df[amt_ts_df["_MO"].notna()].copy()
            amt_ts_df["_MO"] = amt_ts_df["_MO"].astype(int)
            yr_cand6 = find_col(amt_ts_df, ["YEAR", "TX_YEAR"])
            if yr_cand6 and yr_cand6 in amt_ts_df.columns:
                amt_ts_df["_YR"] = pd.to_numeric(amt_ts_df[yr_cand6], errors="coerce")
                amt_ts_df = amt_ts_df[amt_ts_df["_YR"].notna()].copy()
                amt_ts_df["_YR"] = amt_ts_df["_YR"].astype(int)
            else:
                amt_ts_df["_YR"] = 1997

        amt_ts_df = amt_ts_df[
            (amt_ts_df["_YR"] >= 1900)
            & (amt_ts_df["_YR"] <= 2100)
            & (amt_ts_df["_MO"].between(1, 12))
        ]

        if amt_ts_df.empty:
            st.info("No valid Year and Month transaction amounts match the current filter.")
        else:
            amt_ts_df["_PERIOD_KEY"] = amt_ts_df["_YR"] * 100 + amt_ts_df["_MO"]
            amt_ts_df["_MO_FULL"] = amt_ts_df["_MO"].map(month_full_map)
            # Unique x-axis key while keeping month name as display tick text
            amt_ts_df["_X_KEY"] = (
                amt_ts_df["_YR"].astype(str) + "-" + amt_ts_df["_MO"].astype(str).str.zfill(2)
            )

            amt_ts_agg = (
                amt_ts_df.groupby(["_PERIOD_KEY", "_X_KEY", "_YR", "_MO_FULL"], as_index=False)["_AMT"]
                .sum()
                .rename(columns={"_AMT": "Total_Amount"})
                .sort_values("_PERIOD_KEY", ascending=True)
                .reset_index(drop=True)
            )

            def _fmt_m_point(val: float) -> str:
                abs_v = abs(val)
                if abs_v >= 1_000_000_000:
                    return f"{val / 1_000_000_000:.2f}bn"
                if abs_v >= 1_000_000:
                    return f"{round(val / 1_000_000):,}M"
                if abs_v >= 1_000:
                    return f"{round(val / 1_000):,}K"
                return f"{val:,.0f}"

            amt_ts_agg["M_LBL"] = amt_ts_agg["Total_Amount"].apply(
                lambda v: _fmt_m_point(float(v))
            )
            amt_ts_agg["M_EXACT"] = amt_ts_agg["Total_Amount"].apply(
                lambda v: f"{v / 1_000_000:.2f}M"
            )
            amt_ts_agg["PERIOD_TITLE"] = (
                amt_ts_agg["_MO_FULL"] + " " + amt_ts_agg["_YR"].astype(str)
            )

            # Alternate top/bottom text position on dense monthly series so adjacent labels stay legible
            n_pts6 = len(amt_ts_agg)
            vals6 = amt_ts_agg["Total_Amount"].tolist()
            pos6 = []
            for idx6, v6 in enumerate(vals6):
                if idx6 == 0:
                    pos6.append("top right")
                elif idx6 == n_pts6 - 1:
                    pos6.append("top left")
                else:
                    prev6 = vals6[idx6 - 1]
                    next6 = vals6[idx6 + 1]
                    # Put label below marker when sitting in a sharp local dip
                    if v6 < prev6 and v6 < next6:
                        pos6.append("bottom center")
                    else:
                        pos6.append("top center")

            min_amt_m = float(amt_ts_agg["Total_Amount"].min()) / 1_000_000.0
            max_amt_m = float(amt_ts_agg["Total_Amount"].max()) / 1_000_000.0

            if max_amt_m >= 50.0:
                step_m6 = 50.0 if (max_amt_m - min_amt_m) <= 220.0 else max(
                    50.0, float((((max_amt_m - min_amt_m) / 4) // 50 + 1) * 50)
                )
                y_low_m6 = max(0.0, float((min_amt_m // step_m6) * step_m6))
                y_high_m6 = float(((max_amt_m * 1.12) // step_m6 + 1) * step_m6)
                y_ticks6 = [
                    round(y_low_m6 + i * step_m6, 2) * 1_000_000.0
                    for i in range(int(round((y_high_m6 - y_low_m6) / step_m6)) + 1)
                ]
                y_texts6 = [f"{int(round(v / 1_000_000))}M" for v in y_ticks6]
                y_range6 = [y_low_m6 * 1_000_000.0, y_high_m6 * 1_000_000.0]
            else:
                y_low_raw = min(0.0, float(amt_ts_agg["Total_Amount"].min()))
                y_high_raw = max(1.0, float(amt_ts_agg["Total_Amount"].max()) * 1.15)
                y_ticks6 = None
                y_texts6 = None
                y_range6 = [y_low_raw, y_high_raw]

            fig_amt_ts = go.Figure(
                go.Scatter(
                    x=amt_ts_agg["_X_KEY"],
                    y=amt_ts_agg["Total_Amount"],
                    mode="lines+markers+text",
                    text=amt_ts_agg["M_LBL"],
                    textposition=pos6,
                    textfont=dict(size=11, color="#cbd5e1"),
                    line=dict(color="#0088ff", width=2.8),
                    marker=dict(
                        size=7.5,
                        color="#0088ff",
                        line=dict(color="#475569", width=1.8),
                    ),
                    customdata=amt_ts_agg[["PERIOD_TITLE", "Total_Amount", "M_EXACT"]].to_numpy(),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Total Transaction Amount: %{customdata[1]:,.2f} (%{customdata[2]})<extra></extra>"
                    ),
                )
            )

            fig_amt_ts = style_chart(
                fig_amt_ts,
                height=410,
                x_title="Time Period",
                y_title="Total Transaction Amount",
            )
            fig_amt_ts.update_layout(
                margin=dict(t=40, b=95, l=45, r=45),
            )
            fig_amt_ts.update_xaxes(
                showgrid=False,
                type="category",
                tickmode="array",
                tickvals=amt_ts_agg["_X_KEY"].tolist(),
                ticktext=amt_ts_agg["_MO_FULL"].tolist(),
                tickangle=-90,
                tickfont=dict(size=10, color="#94a3b8"),
            )
            if y_ticks6 is not None:
                fig_amt_ts.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=y_ticks6,
                    ticktext=y_texts6,
                    range=y_range6,
                )
            else:
                fig_amt_ts.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    range=y_range6,
                )

            # Add subtle year group annotations below the month labels when multiple years exist
            yr_groups = (
                amt_ts_agg.groupby("_YR", as_index=False)
                .agg(start_idx=("_X_KEY", "first"), end_idx=("_X_KEY", "last"), mid_pos=("_X_KEY", lambda s: s.iloc[len(s) // 2]))
            )
            for _, yr_row in yr_groups.iterrows():
                fig_amt_ts.add_annotation(
                    x=yr_row["mid_pos"],
                    y=-0.27,
                    xref="x",
                    yref="paper",
                    text=str(int(yr_row["_YR"])),
                    showarrow=False,
                    xanchor="center",
                    yanchor="top",
                    font=dict(size=12, color="#cbd5e1"),
                )

            st.plotly_chart(
                fig_amt_ts,
                use_container_width=True,
                key=f"cc_amt_by_year_month_{tx_filter_sig}",
            )
    else:
        st.info("Could not find transaction date/month or amount columns in `transactions`.")

    with cc_row5_right:
        st.subheader("Total transactions by Transaction purpose")
        st.caption(f"Active filter: {active_filter_badge}")

        purpose_col = (
            find_col(
                filtered_tx,
                [
                    "TRANSACTION_PURPOSE",
                    "TX_PURPOSE",
                    "PURPOSE",
                    "K_SYMBOL",
                    "KSYMBOL",
                    "CATEGORY",
                ],
            )
            if not filtered_tx.empty
            else None
        )

        if not filtered_tx.empty and purpose_col and purpose_col in filtered_tx.columns:
            purp_df = filtered_tx[[purpose_col]].copy()
            purp_df["_PURPOSE"] = (
                purp_df[purpose_col]
                .fillna("Unspecified")
                .astype(str)
                .str.strip()
            )
            purp_df.loc[
                purp_df["_PURPOSE"].str.lower().isin(["", "nan", "none", "null"]),
                "_PURPOSE",
            ] = "Unspecified"

            # Normalize raw Berka K_SYMBOL codes if present
            k_symbol_map = {
                "POJISTNE": "Insurance Payment",
                "SIPO": "Household Payment",
                "UVER": "Loan Payment",
                "UROK": "Interest Credited",
                "SLUZBY": "Statement Payment",
                "DUCHOD": "Old-Age Pension",
                "SANKC. UROK": "Sanction Interest",
                "SANKC_UROK": "Sanction Interest",
                "SANCTION INTEREST": "Sanction Interest",
            }
            purp_df["_PURPOSE"] = purp_df["_PURPOSE"].apply(
                lambda v: k_symbol_map.get(v.upper(), v.title() if v.isupper() else v)
            )

            purp_agg = (
                purp_df.groupby("_PURPOSE", as_index=False)
                .size()
                .rename(columns={"size": "Tx_Count"})
                .sort_values("Tx_Count", ascending=False)
                .reset_index(drop=True)
            )

            if purp_agg.empty:
                st.info("No transaction purpose breakdown available for the current filter.")
            else:
                purp_agg["K_LBL"] = purp_agg["Tx_Count"].apply(lambda v: f"{v / 1_000:.2f}K")
                purp_agg["M_LBL"] = purp_agg["Tx_Count"].apply(lambda v: f"{v / 1_000_000:.2f}M")

                max_purp = float(purp_agg["Tx_Count"].max())
                y_top_purp = max(320_000.0, ((max_purp * 1.15) // 100_000 + 1) * 100_000)
                purp_ticks = [i * 100_000 for i in range(int(y_top_purp // 100_000) + 1)]
                purp_tick_texts = [f"{v / 1_000_000:.1f}M" for v in purp_ticks]

                fig_purp = go.Figure(
                    go.Bar(
                        x=purp_agg["_PURPOSE"],
                        y=purp_agg["Tx_Count"],
                        text=purp_agg["K_LBL"],
                        texttemplate="%{text}",
                        textposition="outside",
                        textfont=dict(size=11, color="#e2e8f0"),
                        cliponaxis=False,
                        customdata=purp_agg[["Tx_Count", "K_LBL", "M_LBL"]].to_numpy(),
                        marker=dict(color="#0088ff", line=dict(width=0)),
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Total transactions: %{customdata[0]:,.0f} (%{customdata[1]} / %{customdata[2]})<extra></extra>"
                        ),
                    )
                )

                fig_purp = style_chart(
                    fig_purp,
                    height=420,
                    x_title="Transaction purpose",
                    y_title="Total transactions",
                )
                fig_purp.update_layout(
                    uniformtext=dict(minsize=10, mode="show"),
                    margin=dict(t=35, b=95, l=35, r=20),
                )
                fig_purp.update_xaxes(
                    showgrid=False,
                    type="category",
                    tickangle=-35,
                )
                fig_purp.update_yaxes(
                    showgrid=True,
                    gridcolor="#334155",
                    griddash="dot",
                    tickvals=purp_ticks,
                    ticktext=purp_tick_texts,
                    range=[0, max(y_top_purp, max_purp * 1.15)],
                )

                st.plotly_chart(
                    fig_purp,
                    use_container_width=True,
                    key=f"cc_tx_by_purpose_{tx_filter_sig}",
                )
        else:
            st.info("Could not find transaction purpose column in `transactions`.")

elif selected_page == "Default Predictor":
    from catboost import CatBoostClassifier

    st.markdown(
        """
        <style>
        .dp-card {
            background: rgba(20, 27, 45, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 24px 26px 20px 26px;
            margin-top: 8px;
        }
        .dp-card-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    def _card_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
        if df is None or df.empty:
            return None
        up = {str(c).strip().upper(): c for c in df.columns}
        for cand in candidates:
            k = cand.strip().upper()
            if k in up:
                return up[k]
        return None

    def _card_tbl(names: list[str]) -> pd.DataFrame | None:
        src = tables if "tables" in globals() and isinstance(tables, dict) else {}
        low = {str(k).strip().lower(): k for k in src}
        for n in names:
            k = n.strip().lower()
            if k in low and isinstance(src[low[k]], pd.DataFrame):
                return src[low[k]]
        return None

    @st.cache_resource(show_spinner="Training CatBoost model...")
    def _fit_card_catboost():
        acc_df = _card_tbl(["accounts", "account"])
        loan_df = _card_tbl(["loans", "loan"])
        tx_df = _card_tbl(["trans", "transactions"])
        ord_df = _card_tbl(["orders", "order"])
        card_df = _card_tbl(["card", "cards"])
        disp_df = _card_tbl(["disp", "dispositions"])

        if acc_df is None or acc_df.empty or loan_df is None or loan_df.empty:
            return None, None

        acc_id = _card_col(acc_df, ["ACCOUNT_ID"])
        l_acc = _card_col(loan_df, ["ACCOUNT_ID"])
        l_def = _card_col(loan_df, ["IS_DEFAULT_OR_DEBT_FLAG", "IS_DEFAULT", "STATUS_CODE", "STATUS"])
        if not acc_id or not l_acc or not l_def:
            return None, None

        base = acc_df[[acc_id]].copy()
        base["ACCOUNT_ID"] = pd.to_numeric(base[acc_id], errors="coerce")
        base = base.dropna(subset=["ACCOUNT_ID"]).drop_duplicates("ACCOUNT_ID")
        base["ACCOUNT_ID"] = base["ACCOUNT_ID"].astype(int)

        freq_c = _card_col(acc_df, ["FREQUENCY_ENGLISH", "FREQUENCY"])
        if freq_c:
            fm = acc_df.assign(_AID=pd.to_numeric(acc_df[acc_id], errors="coerce")).dropna(subset=["_AID"])
            fm["_AID"] = fm["_AID"].astype(int)
            base = base.merge(
                fm[["_AID", freq_c]].drop_duplicates("_AID").rename(columns={"_AID": "ACCOUNT_ID", freq_c: "FREQUENCY"}),
                on="ACCOUNT_ID",
                how="left",
            )
        else:
            base["FREQUENCY"] = "Monthly Issuance"

        lw = loan_df.copy()
        lw["ACCOUNT_ID"] = pd.to_numeric(lw[l_acc], errors="coerce")
        lw = lw.dropna(subset=["ACCOUNT_ID"])
        lw["ACCOUNT_ID"] = lw["ACCOUNT_ID"].astype(int)

        num_f = pd.to_numeric(lw[l_def], errors="coerce")
        str_f = lw[l_def].astype(str).str.strip().str.upper()
        lw["_DEF"] = np.where(
            num_f.notna(),
            (num_f > 0).astype(int),
            str_f.isin({"B", "D", "1", "TRUE", "YES", "DEFAULT"}).astype(int),
        )

        l_amt = _card_col(loan_df, ["AMOUNT", "LOAN_AMOUNT"])
        l_dur = _card_col(loan_df, ["DURATION_MONTHS", "DURATION"])
        l_pay = _card_col(loan_df, ["MONTHLY_PAYMENTS", "PAYMENTS"])

        lw["_AMT"] = pd.to_numeric(lw[l_amt], errors="coerce").fillna(0.0) if l_amt else 0.0
        lw["_DUR"] = pd.to_numeric(lw[l_dur], errors="coerce").fillna(0.0) if l_dur else 0.0
        lw["_PAY"] = pd.to_numeric(lw[l_pay], errors="coerce").fillna(0.0) if l_pay else 0.0

        loan_agg = lw.groupby("ACCOUNT_ID", as_index=False).agg(
            IS_DEFAULT=("_DEF", "max"),
            LOAN_AMOUNT_SUM=("_AMT", "sum"),
            LOAN_DURATION_MAX=("_DUR", "max"),
            LOAN_PAYMENTS_MEAN=("_PAY", "mean"),
        )
        df_m = base.merge(loan_agg, on="ACCOUNT_ID", how="inner")

        if tx_df is not None and not tx_df.empty:
            t_acc = _card_col(tx_df, ["ACCOUNT_ID"])
            t_amt = _card_col(tx_df, ["AMOUNT"])
            t_bal = _card_col(tx_df, ["BALANCE"])
            if t_acc:
                tw = tx_df.copy()
                tw["ACCOUNT_ID"] = pd.to_numeric(tw[t_acc], errors="coerce")
                tw = tw.dropna(subset=["ACCOUNT_ID"])
                tw["ACCOUNT_ID"] = tw["ACCOUNT_ID"].astype(int)
                tw["_TA"] = pd.to_numeric(tw[t_amt], errors="coerce").fillna(0.0) if t_amt else 0.0
                tw["_TB"] = pd.to_numeric(tw[t_bal], errors="coerce") if t_bal else np.nan
                tx_agg = tw.groupby("ACCOUNT_ID", as_index=False).agg(
                    TX_CNT=("ACCOUNT_ID", "size"),
                    TX_AMT_SUM=("_TA", "sum"),
                    BALANCE_MEAN=("_TB", "mean"),
                    BALANCE_MIN=("_TB", "min"),
                )
                df_m = df_m.merge(tx_agg, on="ACCOUNT_ID", how="left")

        if ord_df is not None and not ord_df.empty:
            o_acc = _card_col(ord_df, ["ACCOUNT_ID"])
            o_amt = _card_col(ord_df, ["AMOUNT"])
            if o_acc:
                ow = ord_df.copy()
                ow["ACCOUNT_ID"] = pd.to_numeric(ow[o_acc], errors="coerce")
                ow = ow.dropna(subset=["ACCOUNT_ID"])
                ow["ACCOUNT_ID"] = ow["ACCOUNT_ID"].astype(int)
                ow["_OA"] = pd.to_numeric(ow[o_amt], errors="coerce").fillna(0.0) if o_amt else 0.0
                ord_agg = ow.groupby("ACCOUNT_ID", as_index=False).agg(
                    STANDING_ORDER_CNT=("ACCOUNT_ID", "size"),
                    STANDING_ORDER_AMT_SUM=("_OA", "sum"),
                )
                df_m = df_m.merge(ord_agg, on="ACCOUNT_ID", how="left")

        df_m["HAS_CARD"] = 0
        if disp_df is not None and not disp_df.empty and card_df is not None and not card_df.empty:
            d_acc = _card_col(disp_df, ["ACCOUNT_ID"])
            d_id = _card_col(disp_df, ["DISP_ID"])
            c_did = _card_col(card_df, ["DISP_ID"])
            if d_acc and d_id and c_did:
                dm = disp_df[[d_id, d_acc]].copy()
                dm["ACCOUNT_ID"] = pd.to_numeric(dm[d_acc], errors="coerce")
                dm = dm.dropna(subset=["ACCOUNT_ID"])
                dm["ACCOUNT_ID"] = dm["ACCOUNT_ID"].astype(int)
                dm["_DID"] = dm[d_id].astype(str).str.strip()
                cd = card_df.copy()
                cd["_DID"] = cd[c_did].astype(str).str.strip()
                card_accts = dm.merge(cd[["_DID"]], on="_DID", how="inner")["ACCOUNT_ID"].unique()
                df_m["HAS_CARD"] = df_m["ACCOUNT_ID"].isin(card_accts).astype(int)

        feature_cols = [
            "LOAN_AMOUNT_SUM",
            "LOAN_DURATION_MAX",
            "LOAN_PAYMENTS_MEAN",
            "TX_CNT",
            "TX_AMT_SUM",
            "BALANCE_MEAN",
            "BALANCE_MIN",
            "STANDING_ORDER_CNT",
            "STANDING_ORDER_AMT_SUM",
            "HAS_CARD",
            "FREQUENCY",
        ]
        for c in feature_cols:
            if c not in df_m.columns:
                df_m[c] = 0.0 if c != "FREQUENCY" else "Monthly Issuance"

        X = df_m[feature_cols].copy()
        y = df_m["IS_DEFAULT"].astype(int)

        for c in feature_cols:
            if c == "FREQUENCY":
                X[c] = X[c].fillna("Unknown").astype(str)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=5,
            random_seed=42,
            auto_class_weights="Balanced",
            verbose=0,
        )
        model.fit(X, y, cat_features=["FREQUENCY"], verbose=False)
        return model, X

    cb_card_model, X_card_ref = _fit_card_catboost()
    if cb_card_model is None:
        st.warning("Could not load `accounts` and `loans` tables to fit the predictor.")
        st.stop()

    freq_choices = sorted(X_card_ref["FREQUENCY"].dropna().astype(str).unique().tolist()) or ["Monthly Issuance"]

    st.markdown('<div class="dp-card"><div class="dp-card-title">⚙️ Enter Account & Loan Parameters</div>', unsafe_allow_html=True)

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        loan_amt_in = st.number_input("Total Loan Amount", min_value=0.0, value=float(round(X_card_ref["LOAN_AMOUNT_SUM"].median(), 2)), step=5000.0, key="dp_c_lamt")
    with r1_c2:
        loan_pay_in = st.number_input("Monthly Loan Payment", min_value=0.0, value=float(round(X_card_ref["LOAN_PAYMENTS_MEAN"].median(), 2)), step=500.0, key="dp_c_lpay")
    with r1_c3:
        loan_dur_in = st.number_input("Loan Duration (Months)", min_value=0, max_value=120, value=int(X_card_ref["LOAN_DURATION_MAX"].median()), step=6, key="dp_c_ldur")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        bal_mean_in = st.number_input("Average Balance", value=float(round(X_card_ref["BALANCE_MEAN"].median(), 2)), step=2000.0, key="dp_c_bmean")
    with r2_c2:
        bal_min_in = st.number_input("Minimum Balance", value=float(round(X_card_ref["BALANCE_MIN"].median(), 2)), step=2000.0, key="dp_c_bmin")
    with r2_c3:
        tx_cnt_in = st.number_input("Total Transactions", min_value=0, value=int(X_card_ref["TX_CNT"].median()), step=10, key="dp_c_tcnt")

    r3_c1, r3_c2, r3_c3 = st.columns(3)
    with r3_c1:
        tx_amt_in = st.number_input("Total Transaction Amount", min_value=0.0, value=float(round(X_card_ref["TX_AMT_SUM"].median(), 2)), step=10000.0, key="dp_c_tamt")
    with r3_c2:
        ord_amt_in = st.number_input("Standing Order Amount", min_value=0.0, value=float(round(X_card_ref["STANDING_ORDER_AMT_SUM"].median(), 2)), step=1000.0, key="dp_c_oamt")
    with r3_c3:
        freq_in = st.selectbox("Statement Frequency", freq_choices, key="dp_c_freq")

    r4_c1, r4_c2, r4_c3 = st.columns(3)
    with r4_c1:
        ord_cnt_in = st.number_input("Standing Order Count", min_value=0, max_value=50, value=int(X_card_ref["STANDING_ORDER_CNT"].median()), step=1, key="dp_c_ocnt")
    with r4_c2:
        has_card_label = st.selectbox("Has Credit/Debit Card?", ["No (0)", "Yes (1)"], key="dp_c_card")
        has_card_in = 1.0 if has_card_label.startswith("Yes") else 0.0
    with r4_c3:
        st.write("")

    predict_clicked = st.button("Predict Loan Default", type="primary", key="dp_c_predict_btn")

    if predict_clicked:
        pred_df = pd.DataFrame(
            [
                {
                    "LOAN_AMOUNT_SUM": float(loan_amt_in),
                    "LOAN_DURATION_MAX": float(loan_dur_in),
                    "LOAN_PAYMENTS_MEAN": float(loan_pay_in),
                    "TX_CNT": float(tx_cnt_in),
                    "TX_AMT_SUM": float(tx_amt_in),
                    "BALANCE_MEAN": float(bal_mean_in),
                    "BALANCE_MIN": float(bal_min_in),
                    "STANDING_ORDER_CNT": float(ord_cnt_in),
                    "STANDING_ORDER_AMT_SUM": float(ord_amt_in),
                    "HAS_CARD": float(has_card_in),
                    "FREQUENCY": str(freq_in),
                }
            ]
        )
        prob_val = float(cb_card_model.predict_proba(pred_df)[:, 1][0])
        st.markdown("---")
        if prob_val >= 0.50:
            st.error(f"**Default** ({prob_val * 100:.1f}% probability)")
        else:
            st.success(f"**Not Default** ({prob_val * 100:.1f}% default probability)")

    st.markdown("</div>", unsafe_allow_html=True)

elif selected_page == "EWS default warning system":
    from catboost import CatBoostClassifier

    st.markdown(
        """
        <style>
        .ews-card {
            background: rgba(20, 27, 45, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 24px 26px 20px 26px;
            margin-top: 8px;
        }
        .ews-card-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    def _ews_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
        if df is None or df.empty:
            return None
        up = {str(c).strip().upper(): c for c in df.columns}
        for cand in candidates:
            k = cand.strip().upper()
            if k in up:
                return up[k]
        return None

    def _ews_tbl(names: list[str]) -> pd.DataFrame | None:
        src = tables if "tables" in globals() and isinstance(tables, dict) else {}
        low = {str(k).strip().lower(): k for k in src}
        for n in names:
            k = n.strip().lower()
            if k in low and isinstance(src[low[k]], pd.DataFrame):
                return src[low[k]]
        return None

    def _ews_parse_date(s: pd.Series) -> pd.Series:
        dt = pd.to_datetime(s, errors="coerce")
        if dt.notna().mean() >= 0.7:
            return dt
        num_s = s.astype(str).str.strip()
        mask6 = num_s.str.fullmatch(r"\d{6}")
        dt6 = pd.to_datetime(num_s.where(mask6), format="%y%m%d", errors="coerce")
        return dt.fillna(dt6)

    @st.cache_resource(show_spinner="Training EWS CatBoost model with rolling windows...")
    def _fit_ews_catboost(win_tx: int = 15):
        acc_df = _ews_tbl(["accounts", "account"])
        loan_df = _ews_tbl(["loans", "loan"])
        tx_df = _ews_tbl(["trans", "transactions"])
        ord_df = _ews_tbl(["orders", "order"])

        if acc_df is None or acc_df.empty or loan_df is None or loan_df.empty or tx_df is None or tx_df.empty:
            return None, None

        acc_id = _ews_col(acc_df, ["ACCOUNT_ID"])
        l_acc = _ews_col(loan_df, ["ACCOUNT_ID"])
        l_def = _ews_col(loan_df, ["IS_DEFAULT_OR_DEBT_FLAG", "IS_DEFAULT", "STATUS_CODE", "STATUS"])
        t_acc = _ews_col(tx_df, ["ACCOUNT_ID"])
        if not acc_id or not l_acc or not l_def or not t_acc:
            return None, None

        base = acc_df[[acc_id]].copy()
        base["ACCOUNT_ID"] = pd.to_numeric(base[acc_id], errors="coerce")
        base = base.dropna(subset=["ACCOUNT_ID"]).drop_duplicates("ACCOUNT_ID")
        base["ACCOUNT_ID"] = base["ACCOUNT_ID"].astype(int)

        freq_c = _ews_col(acc_df, ["FREQUENCY_ENGLISH", "FREQUENCY"])
        if freq_c:
            fm = acc_df.assign(_AID=pd.to_numeric(acc_df[acc_id], errors="coerce")).dropna(subset=["_AID"])
            fm["_AID"] = fm["_AID"].astype(int)
            base = base.merge(
                fm[["_AID", freq_c]].drop_duplicates("_AID").rename(columns={"_AID": "ACCOUNT_ID", freq_c: "FREQUENCY"}),
                on="ACCOUNT_ID",
                how="left",
            )
        else:
            base["FREQUENCY"] = "Monthly Issuance"

        lw = loan_df.copy()
        lw["ACCOUNT_ID"] = pd.to_numeric(lw[l_acc], errors="coerce")
        lw = lw.dropna(subset=["ACCOUNT_ID"])
        lw["ACCOUNT_ID"] = lw["ACCOUNT_ID"].astype(int)

        num_f = pd.to_numeric(lw[l_def], errors="coerce")
        str_f = lw[l_def].astype(str).str.strip().str.upper()
        lw["_DEF"] = np.where(
            num_f.notna(),
            (num_f > 0).astype(int),
            str_f.isin({"B", "D", "1", "TRUE", "YES", "DEFAULT"}).astype(int),
        )

        l_amt = _ews_col(loan_df, ["AMOUNT", "LOAN_AMOUNT"])
        l_pay = _ews_col(loan_df, ["MONTHLY_PAYMENTS", "PAYMENTS"])
        l_dur = _ews_col(loan_df, ["DURATION_MONTHS", "DURATION"])

        lw["_AMT"] = pd.to_numeric(lw[l_amt], errors="coerce").fillna(0.0) if l_amt else 0.0
        lw["_PAY"] = pd.to_numeric(lw[l_pay], errors="coerce").fillna(0.0) if l_pay else 0.0
        lw["_DUR"] = pd.to_numeric(lw[l_dur], errors="coerce").fillna(0.0) if l_dur else 0.0

        loan_agg = lw.groupby("ACCOUNT_ID", as_index=False).agg(
            IS_DEFAULT=("_DEF", "max"),
            LOAN_AMOUNT_SUM=("_AMT", "sum"),
            LOAN_PAYMENTS_MEAN=("_PAY", "mean"),
            LOAN_DURATION_MAX=("_DUR", "max"),
        )
        df_m = base.merge(loan_agg, on="ACCOUNT_ID", how="inner")

        # Rolling-window features per account from transactions
        t_amt = _ews_col(tx_df, ["AMOUNT"])
        t_bal = _ews_col(tx_df, ["BALANCE"])
        t_typ = _ews_col(tx_df, ["TYPE"])
        t_date = _ews_col(tx_df, ["DATE", "TRANS_DATE"])

        tw = tx_df.copy()
        tw["ACCOUNT_ID"] = pd.to_numeric(tw[t_acc], errors="coerce")
        tw = tw.dropna(subset=["ACCOUNT_ID"])
        tw["ACCOUNT_ID"] = tw["ACCOUNT_ID"].astype(int)

        if t_date:
            tw["_DT"] = _ews_parse_date(tw[t_date])
            tw = tw.sort_values(["ACCOUNT_ID", "_DT"], na_position="last")
        else:
            tw = tw.sort_values(["ACCOUNT_ID"])

        tw["_TA"] = pd.to_numeric(tw[t_amt], errors="coerce").fillna(0.0) if t_amt else 0.0
        tw["_TB"] = pd.to_numeric(tw[t_bal], errors="coerce").ffill().fillna(0.0) if t_bal else 0.0

        if t_typ:
            ts = tw[t_typ].astype(str).str.strip().str.upper()
            tw["_IS_WD"] = ts.isin(["VYDAJ", "WITHDRAWAL", "WITHDRAWAL IN CASH", "DEBIT", "W"]).astype(float)
        else:
            tw["_IS_WD"] = (tw["_TA"] < 0).astype(float)

        w_size = max(3, int(win_tx))
        grp_bal = tw.groupby("ACCOUNT_ID")["_TB"]
        grp_amt = tw.groupby("ACCOUNT_ID")["_TA"]
        grp_wd = tw.groupby("ACCOUNT_ID")["_IS_WD"]

        tw["_ROLL_BAL_MEAN"] = grp_bal.transform(lambda s: s.rolling(w_size, min_periods=1).mean())
        tw["_ROLL_BAL_MIN"] = grp_bal.transform(lambda s: s.rolling(w_size, min_periods=1).min())
        tw["_ROLL_AMT_SUM"] = grp_amt.transform(lambda s: s.rolling(w_size, min_periods=1).sum())
        tw["_ROLL_WD_RATIO"] = grp_wd.transform(lambda s: s.rolling(w_size, min_periods=1).mean())
        tw["_PREV_ROLL_BAL"] = tw.groupby("ACCOUNT_ID")["_ROLL_BAL_MEAN"].shift(1).fillna(tw["_ROLL_BAL_MEAN"])
        tw["_BAL_DROP_PCT"] = np.where(
            tw["_PREV_ROLL_BAL"].abs() > 1.0,
            ((tw["_ROLL_BAL_MEAN"] - tw["_PREV_ROLL_BAL"]) / tw["_PREV_ROLL_BAL"].abs()) * 100.0,
            0.0,
        )

        last_tx = tw.groupby("ACCOUNT_ID", as_index=False).last()[
            [
                "ACCOUNT_ID",
                "_TB",
                "_ROLL_BAL_MEAN",
                "_ROLL_BAL_MIN",
                "_ROLL_AMT_SUM",
                "_ROLL_WD_RATIO",
                "_BAL_DROP_PCT",
            ]
        ].rename(
            columns={
                "_TB": "LATEST_BALANCE",
                "_ROLL_BAL_MEAN": "ROLL_BAL_MEAN",
                "_ROLL_BAL_MIN": "ROLL_BAL_MIN",
                "_ROLL_AMT_SUM": "ROLL_TX_AMT_SUM",
                "_ROLL_WD_RATIO": "ROLL_WITHDRAWAL_RATIO",
                "_BAL_DROP_PCT": "ROLL_BAL_CHANGE_PCT",
            }
        )
        df_m = df_m.merge(last_tx, on="ACCOUNT_ID", how="left")

        if ord_df is not None and not ord_df.empty:
            o_acc = _ews_col(ord_df, ["ACCOUNT_ID"])
            o_amt = _ews_col(ord_df, ["AMOUNT"])
            if o_acc:
                ow = ord_df.copy()
                ow["ACCOUNT_ID"] = pd.to_numeric(ow[o_acc], errors="coerce")
                ow = ow.dropna(subset=["ACCOUNT_ID"])
                ow["ACCOUNT_ID"] = ow["ACCOUNT_ID"].astype(int)
                ow["_OA"] = pd.to_numeric(ow[o_amt], errors="coerce").fillna(0.0) if o_amt else 0.0
                ord_agg = ow.groupby("ACCOUNT_ID", as_index=False).agg(
                    STANDING_ORDER_AMT_SUM=("_OA", "sum"),
                )
                df_m = df_m.merge(ord_agg, on="ACCOUNT_ID", how="left")

        feature_cols = [
            "LATEST_BALANCE",
            "ROLL_BAL_MEAN",
            "ROLL_BAL_MIN",
            "ROLL_BAL_CHANGE_PCT",
            "ROLL_TX_AMT_SUM",
            "ROLL_WITHDRAWAL_RATIO",
            "LOAN_AMOUNT_SUM",
            "LOAN_PAYMENTS_MEAN",
            "LOAN_DURATION_MAX",
            "STANDING_ORDER_AMT_SUM",
            "FREQUENCY",
        ]
        for c in feature_cols:
            if c not in df_m.columns:
                df_m[c] = 0.0 if c != "FREQUENCY" else "Monthly Issuance"

        X = df_m[feature_cols].copy()
        y = df_m["IS_DEFAULT"].astype(int)

        for c in feature_cols:
            if c == "FREQUENCY":
                X[c] = X[c].fillna("Unknown").astype(str)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=5,
            random_seed=42,
            auto_class_weights="Balanced",
            verbose=0,
        )
        model.fit(X, y, cat_features=["FREQUENCY"], verbose=False)
        return model, X

    ROLL_WINDOW_TX = 15
    ews_model, X_ews_ref = _fit_ews_catboost(ROLL_WINDOW_TX)
    if ews_model is None:
        st.warning("Could not load required tables (`accounts`, `loans`, `trans`) for EWS.")
        st.stop()

    ews_freq_opts = sorted(X_ews_ref["FREQUENCY"].dropna().astype(str).unique().tolist()) or ["Monthly Issuance"]

    st.markdown(
        f'<div class="ews-card"><div class="ews-card-title">🚨 Enter Rolling-Window & Account EWS Parameters (Last {ROLL_WINDOW_TX} Tx)</div>',
        unsafe_allow_html=True,
    )

    e1_c1, e1_c2, e1_c3 = st.columns(3)
    with e1_c1:
        latest_bal_in = st.number_input("Latest Account Balance", value=float(round(X_ews_ref["LATEST_BALANCE"].median(), 2)), step=2000.0, key="ews_lbal")
    with e1_c2:
        roll_bal_mean_in = st.number_input("Rolling Avg Balance", value=float(round(X_ews_ref["ROLL_BAL_MEAN"].median(), 2)), step=2000.0, key="ews_rbmean")
    with e1_c3:
        roll_bal_min_in = st.number_input("Rolling Min Balance", value=float(round(X_ews_ref["ROLL_BAL_MIN"].median(), 2)), step=2000.0, key="ews_rbmin")

    e2_c1, e2_c2, e2_c3 = st.columns(3)
    with e2_c1:
        roll_chg_in = st.number_input("Rolling Balance Change (%)", value=float(round(X_ews_ref["ROLL_BAL_CHANGE_PCT"].median(), 2)), step=2.5, key="ews_rchg")
    with e2_c2:
        roll_tx_amt_in = st.number_input("Rolling Tx Amount Sum", min_value=0.0, value=float(round(X_ews_ref["ROLL_TX_AMT_SUM"].median(), 2)), step=5000.0, key="ews_rtamt")
    with e2_c3:
        roll_wd_ratio_in = st.number_input("Rolling Withdrawal Ratio (0–1)", min_value=0.0, max_value=1.0, value=float(round(X_ews_ref["ROLL_WITHDRAWAL_RATIO"].median(), 2)), step=0.05, key="ews_rwd")

    e3_c1, e3_c2, e3_c3 = st.columns(3)
    with e3_c1:
        ews_loan_amt_in = st.number_input("Total Loan Amount", min_value=0.0, value=float(round(X_ews_ref["LOAN_AMOUNT_SUM"].median(), 2)), step=5000.0, key="ews_lamt")
    with e3_c2:
        ews_loan_pay_in = st.number_input("Monthly Loan Payment", min_value=0.0, value=float(round(X_ews_ref["LOAN_PAYMENTS_MEAN"].median(), 2)), step=500.0, key="ews_lpay")
    with e3_c3:
        ews_loan_dur_in = st.number_input("Loan Duration (Months)", min_value=0, max_value=120, value=int(X_ews_ref["LOAN_DURATION_MAX"].median()), step=6, key="ews_ldur")

    e4_c1, e4_c2, e4_c3 = st.columns(3)
    with e4_c1:
        ews_ord_amt_in = st.number_input("Standing Order Amount", min_value=0.0, value=float(round(X_ews_ref["STANDING_ORDER_AMT_SUM"].median(), 2)), step=1000.0, key="ews_oamt")
    with e4_c2:
        ews_freq_in = st.selectbox("Statement Frequency", ews_freq_opts, key="ews_freq")
    with e4_c3:
        st.write("")

    ews_btn = st.button("Run Early Warning Check", type="primary", key="ews_predict_btn")

    if ews_btn:
        ews_row = pd.DataFrame(
            [
                {
                    "LATEST_BALANCE": float(latest_bal_in),
                    "ROLL_BAL_MEAN": float(roll_bal_mean_in),
                    "ROLL_BAL_MIN": float(roll_bal_min_in),
                    "ROLL_BAL_CHANGE_PCT": float(roll_chg_in),
                    "ROLL_TX_AMT_SUM": float(roll_tx_amt_in),
                    "ROLL_WITHDRAWAL_RATIO": float(roll_wd_ratio_in),
                    "LOAN_AMOUNT_SUM": float(ews_loan_amt_in),
                    "LOAN_PAYMENTS_MEAN": float(ews_loan_pay_in),
                    "LOAN_DURATION_MAX": float(ews_loan_dur_in),
                    "STANDING_ORDER_AMT_SUM": float(ews_ord_amt_in),
                    "FREQUENCY": str(ews_freq_in),
                }
            ]
        )
        ews_prob = float(ews_model.predict_proba(ews_row)[:, 1][0])
        st.markdown("---")
        if ews_prob >= 0.50:
            st.error(f"**Early Warning Alert: DEFAULT RISK** ({ews_prob * 100:.1f}% probability)")
        else:
            st.success(f"**Normal Status: NOT DEFAULT** ({ews_prob * 100:.1f}% default probability)")

    st.markdown("</div>", unsafe_allow_html=True)