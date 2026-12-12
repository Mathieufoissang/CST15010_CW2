from __future__ import annotations

import hashlib
import html
import os
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import auth


st.set_page_config(page_title="Mathieu Analysis | AI & Data Science", page_icon="🌍", layout="centered")

PROJECT_DIR = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"time", "place", "mag"}
NUMERIC_COLUMNS = ["mag", "depth_km", "significance", "tsunami"]


@st.cache_data(show_spinner=False)
def load_default_data() -> tuple[pd.DataFrame, str]:
    candidates = [
        PROJECT_DIR / "DATA" / "raw.csv",
        PROJECT_DIR.parent / "DATA" / "raw.csv",
        PROJECT_DIR / "Week 12 - Intelligence and Deployment" / "DEMO" / "project" / "DATA" / "raw.csv",
        PROJECT_DIR / "Week 11 - Streamlit Dashboard" / "DEMO" / "project" / "DATA" / "raw.csv",
    ]
    for path in candidates:
        if path.is_file():
            frame = pd.read_csv(path)
            return prepare_data(frame), str(path)
    raise FileNotFoundError(
        "Could not find DATA/raw.csv. Use Manage to upload a CSV with time, place, and mag columns."
    )


def prepare_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))

    result = frame.copy()
    result["time"] = pd.to_datetime(result["time"], errors="coerce", utc=True).dt.tz_convert(None)
    result["place"] = result["place"].fillna("Unknown location").astype(str)
    for column in NUMERIC_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def get_ai_key(provider: str) -> str:
    names = ["OPENAI_API_KEY", "AI_API_KEY"] if provider == "OpenAI" else ["GROQ_API_KEY", "AI_API_KEY"]
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        for name in names:
            value = str(st.secrets.get(name, "")).strip()
            if value:
                return value
    except Exception:
        pass
    return ""


def make_data_summary(frame: pd.DataFrame) -> str:
    lines = [f"Earthquake dataset: {len(frame)} rows; columns: {', '.join(frame.columns)}."]
    for column, label in (("mag", "Magnitude"), ("depth_km", "Depth in km")):
        if column in frame and frame[column].notna().any():
            values = frame[column].dropna()
            lines.append(f"{label}: mean {values.mean():.2f}, median {values.median():.2f}, min {values.min():.2f}, max {values.max():.2f}.")
    if "tsunami" in frame:
        lines.append(f"Rows with tsunami flag: {int((frame['tsunami'] == 1).sum())}.")
    if "time" in frame and frame["time"].notna().any():
        lines.append(f"Time range: {frame['time'].min()} to {frame['time'].max()}.")
    if "mag_type" in frame:
        types = frame["mag_type"].fillna("Unknown").value_counts().head(8)
        lines.append("Magnitude types: " + ", ".join(f"{name}: {count}" for name, count in types.items()) + ".")
    lines.append("The dataset is an earthquake event sample, not a complete global catalogue or a forecast model.")
    return "\n".join(lines)


def ask_ai(question: str, frame: pd.DataFrame, history: list[dict], api_key: str, provider: str) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        return "The OpenAI Python package is missing. Install the project requirements first."

    base_url, model = (
        ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile")
        if provider == "Groq" else (None, "gpt-4o-mini")
    )
    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {
            "role": "system",
            "content": "You are a careful data assistant. Use only the supplied summary; do not predict earthquakes or give safety advice. Say when information is missing.",
        },
        {"role": "system", "content": make_data_summary(frame)},
        *history[-8:],
        {"role": "user", "content": question},
    ]
    try:
        response = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
        return response.choices[0].message.content or "The AI returned an empty response."
    except Exception as error:
        return f"The AI request failed: {error}"


def apply_filters(frame: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    st.sidebar.subheader("Dataset filters")
    result = frame.copy()
    magnitudes = result["mag"].dropna()
    if not magnitudes.empty:
        low = float(magnitudes.min())
        high = float(magnitudes.max())
        high = high if high > low else low + 0.1
        selected_range = st.sidebar.slider(
            "Magnitude range",
            min_value=low,
            max_value=high,
            value=(low, high),
            step=0.1,
            key=f"{key_prefix}_magnitude_range",
        )
        result = result[result["mag"].between(*selected_range)]

    if "tsunami" in result:
        tsunami_filter = st.sidebar.selectbox("Tsunami flag", ["All events", "Flagged", "Not flagged"], key=f"{key_prefix}_tsunami_filter")
        if tsunami_filter == "Flagged":
            result = result[result["tsunami"] == 1]
        elif tsunami_filter == "Not flagged":
            result = result[result["tsunami"] == 0]

    place_query = st.sidebar.text_input("Search location", key=f"{key_prefix}_place_query").strip()
    if place_query:
        result = result[result["place"].str.contains(place_query, case=False, regex=False, na=False)]
    st.sidebar.caption(f"{len(result):,} of {len(frame):,} records match.")
    return result


def show_login() -> None:
    st.title("🌍 Mathieu Lab Analysis")
    st.write("Sign in to explore earthquake data, data science insights, and an optional AI assistant.")
    login_tab, register_tab = st.tabs(["Log in", "Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
        if submitted:
            try:
                success, message = auth.login_user(username, password)
            except OSError as error:
                st.error(f"Could not read the user file: {error}")
            else:
                if success:
                    st.session_state.logged_in = True
                    st.session_state.username = username.strip()
                    st.session_state.ai_history = []
                    st.session_state.welcome_pending = True
                    st.session_state.task_choice = "Dashboard"
                    st.rerun()
                else:
                    st.error(message)

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username", key="register_username")
            new_password = st.text_input(
                "Choose a password (at least 8 characters)", type="password", key="register_password"
            )
            confirmation = st.text_input("Confirm password", type="password", key="register_confirmation")
            registered = st.form_submit_button("Create account", use_container_width=True)
        if registered:
            if new_password != confirmation:
                st.error("The passwords do not match.")
            else:
                try:
                    success, message = auth.register_user(new_username, new_password)
                except OSError as error:
                    st.error(f"Could not save the account: {error}")
                else:
                    if success:
                        st.success(f"{message} Use the Log in tab to sign in.")
                    else:
                        st.error(message)

    st.caption("Passwords are hashed with bcrypt and stored in DATA/users.txt, not as plain text.")


def show_welcome_screen() -> None:
    username = html.escape(st.session_state.username)
    st.markdown(
        f"""
        <style>
        .welcome-stage {{
            min-height: 78vh;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
        }}
        .welcome-message {{
            padding: 2.5rem 3.5rem;
            border-radius: 28px;
            color: white;
            background: linear-gradient(135deg, #173b57, #327a79, #78a88b);
            box-shadow: 0 20px 55px rgba(23, 59, 87, .28);
            font-size: clamp(2.2rem, 6vw, 4.8rem);
            font-weight: 900;
            line-height: 1.18;
            animation: welcome-bounce .8s ease-in-out infinite alternate;
        }}
        .welcome-name {{
            color: #f7d774;
            overflow-wrap: anywhere;
        }}
        @keyframes welcome-bounce {{
            from {{ transform: translateY(0); }}
            to {{ transform: translateY(-22px); }}
        }}
        </style>
        <div class="welcome-stage">
            <div class="welcome-message">
                WELCOME<br><span class="welcome-name">{username}</span><br>to Mathieu Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    time.sleep(2.5)


def show_data_page(frame: pd.DataFrame) -> None:
    st.title("Data")
    st.write("Search, filter, and inspect the earthquake records.")
    filtered = apply_filters(frame, "data")
    if filtered.empty:
        st.info("No records match these filters. Adjust the sidebar filters.")
        return

    columns = st.multiselect(
        "Columns to display",
        options=list(filtered.columns),
        default=list(filtered.columns),
        key="data_columns",
    )
    st.caption(f"Showing {len(filtered):,} records")
    st.dataframe(filtered[columns], hide_index=True, use_container_width=True)
    st.download_button(
        "Download filtered CSV",
        filtered[columns].to_csv(index=False).encode("utf-8"),
        file_name="earthquake_records.csv",
        mime="text/csv",
    )


def show_dashboard_page(frame: pd.DataFrame) -> None:    
    st.title("Dashboard")
    filtered = apply_filters(frame, "dashboard")
    if filtered.empty:
        st.info("No records match these filters. Adjust the sidebar filters.")
        return

    overview_tab, relationships_tab, statistics_tab, ai_tab = st.tabs(
        ["Overview", "Relationships", "Statistics & outliers", "AI assistant"]
    )
    magnitudes = filtered["mag"].dropna()

    with overview_tab:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Earthquakes", f"{len(filtered):,}")
        metric_cols[1].metric("Average magnitude", f"{magnitudes.mean():.2f}" if not magnitudes.empty else "—")
        metric_cols[2].metric("Largest magnitude", f"{magnitudes.max():.2f}" if not magnitudes.empty else "—")
        tsunami_count = int((filtered["tsunami"] == 1).sum()) if "tsunami" in filtered else 0
        metric_cols[3].metric("Tsunami flagged", tsunami_count)

        trend_col, distribution_col = st.columns(2)
        dated = filtered.dropna(subset=["time"])
        with trend_col:
            st.subheader("Earthquakes over time")
            if dated.empty:
                st.info("No valid dates are available for this selection.")
            else:
                daily = dated.set_index("time").resample("D").size().rename("events")
                st.line_chart(daily)
        with distribution_col:
            st.subheader("Magnitude distribution")
            if magnitudes.empty:
                st.info("No numeric magnitudes are available.")
            else:
                bins = min(12, max(3, int(np.sqrt(len(magnitudes)))))
                counts, edges = np.histogram(magnitudes, bins=bins)
                labels = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(counts))]
                histogram = pd.DataFrame({"events": counts}, index=labels)
                st.bar_chart(histogram)

        st.subheader("Largest events in the current view")
        st.dataframe(
            filtered.nlargest(10, "mag")[
                [column for column in ["time", "place", "mag", "depth_km", "significance"] if column in filtered]
            ],
            hide_index=True,
            use_container_width=True,
        )

    with relationships_tab:
        numeric_columns = [
            column
            for column in filtered.select_dtypes(include="number").columns
            if filtered[column].notna().sum() > 1 and filtered[column].nunique(dropna=True) > 1
        ]
        if len(numeric_columns) < 2:
            st.info("At least two varying numeric columns are needed to compare relationships.")
        else:
            x_col, y_col = st.columns(2)
            with x_col:
                x_axis = st.selectbox("X axis", numeric_columns, index=0, key="scatter_x")
            with y_col:
                y_default = 1 if len(numeric_columns) > 1 else 0
                y_axis = st.selectbox("Y axis", numeric_columns, index=y_default, key="scatter_y")
            scatter_data = filtered[[x_axis, y_axis]].dropna()
            if x_axis == y_axis:
                st.warning("Choose different columns for the two axes.")
            elif scatter_data.empty:
                st.info("No complete values are available for this comparison.")
            else:
                correlation = scatter_data[x_axis].corr(scatter_data[y_axis])
                st.metric(f"Correlation: {x_axis} and {y_axis}", f"{correlation:.3f}")
                st.scatter_chart(scatter_data, x=x_axis, y=y_axis)
                st.caption("Correlation describes a relationship in this sample; it does not show cause and effect.")

    with statistics_tab:
        st.subheader("Descriptive statistics")
        numeric = filtered.select_dtypes(include="number")
        if numeric.empty:
            st.info("There are no numeric columns to summarise.")
        else:
            st.dataframe(numeric.describe().T.round(2), use_container_width=True)
            st.subheader("Correlation matrix")
            if numeric.shape[1] >= 2:
                st.dataframe(numeric.corr().round(2), use_container_width=True)
            else:
                st.info("A correlation matrix needs at least two numeric columns.")

            st.subheader("Magnitude outliers to review")
            values = filtered["mag"].dropna()
            if len(values) < 4:
                st.info("At least four magnitude values are needed for the IQR outlier check.")
            else:
                q1, q3 = values.quantile([0.25, 0.75])
                spread = q3 - q1
                lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
                outliers = filtered[filtered["mag"].lt(lower) | filtered["mag"].gt(upper)]
                st.metric("IQR outliers", len(outliers))
                if outliers.empty:
                    st.success("No magnitude values fall outside the IQR thresholds.")
                else:
                    st.dataframe(
                        outliers[[column for column in ["time", "place", "mag", "depth_km"] if column in outliers]],
                        hide_index=True,
                        use_container_width=True,
                    )
                st.caption("This statistical flag is for review; it is not an earthquake hazard prediction.")

    with ai_tab:
        st.subheader("Ask AI about this dataset")
        st.write("The assistant receives summary statistics, not the full CSV.")
        provider = st.selectbox("AI provider", ["Groq", "OpenAI"], key="ai_provider")
        api_key_input = st.text_input(
            "API key for this session (optional if configured in the environment or secrets)",
            type="password",
            key="ai_api_key_input",
        )
        api_key = api_key_input.strip() or get_ai_key(provider)
        st.caption("A key entered here is kept in this browser session and is not written to a project file.")

        if "ai_history" not in st.session_state:
            st.session_state.ai_history = []
        for message in st.session_state.ai_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        with st.form("ai_question_form"):
            question = st.text_input("Question", placeholder="What is the average magnitude in this view?")
            asked = st.form_submit_button("Ask", type="primary")
        if asked:
            if not question.strip():
                st.warning("Enter a question first.")
            elif not api_key:
                st.warning("Add an API key above or configure one in your environment to use AI chat.")
            else:
                history = st.session_state.ai_history
                answer = ask_ai(question.strip(), filtered, history, api_key, provider)
                st.session_state.ai_history.extend(
                    [{"role": "user", "content": question.strip()}, {"role": "assistant", "content": answer}]
                )
                st.rerun()


def show_manage_page(frame: pd.DataFrame, source_label: str) -> None:
    st.title("Manage data")
    st.write("Check data quality, load a compatible CSV, clean the session copy, or download it.")
    st.caption(f"Current source: {source_label}")

    uploaded = st.file_uploader("Upload a replacement earthquake CSV", type=["csv"])
    if uploaded is not None:
        digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if digest != st.session_state.get("upload_digest"):
            try:
                candidate = prepare_data(pd.read_csv(BytesIO(uploaded.getvalue())))
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
                st.error(f"That file could not be loaded: {error}")
            else:
                st.session_state.active_data = candidate
                st.session_state.data_source = f"Uploaded file: {uploaded.name} (session copy)"
                st.session_state.upload_digest = digest
                st.success(f"Loaded {len(candidate):,} records from {uploaded.name}.")
                st.rerun()

    working = st.session_state.active_data
    st.subheader("Data quality")
    quality = pd.DataFrame(
        {
            "column": working.columns,
            "data type": [str(working[column].dtype) for column in working.columns],
            "missing values": [int(working[column].isna().sum()) for column in working.columns],
            "unique values": [int(working[column].nunique(dropna=True)) for column in working.columns],
        }
    )
    quality_cols = st.columns(3)
    quality_cols[0].metric("Rows", f"{len(working):,}")
    quality_cols[1].metric("Duplicate rows", int(working.duplicated().sum()))
    quality_cols[2].metric("Missing cells", int(working.isna().sum().sum()))
    st.dataframe(quality, hide_index=True, use_container_width=True)

    clean_col, reset_col = st.columns(2)
    with clean_col:
        if st.button("Remove exact duplicate rows", use_container_width=True):
            before = len(working)
            st.session_state.active_data = working.drop_duplicates().reset_index(drop=True)
            st.success(f"Removed {before - len(st.session_state.active_data):,} duplicate rows from this session copy.")
            st.rerun()
        if st.button("Remove rows with missing magnitude", use_container_width=True):
            before = len(working)
            st.session_state.active_data = working.dropna(subset=["mag"]).reset_index(drop=True)
            st.success(f"Removed {before - len(st.session_state.active_data):,} rows from this session copy.")
            st.rerun()
    with reset_col:
        if st.button("Restore the original project CSV", use_container_width=True):
            st.session_state.active_data, st.session_state.data_source = load_default_data()
            st.session_state.pop("upload_digest", None)
            st.success("Restored the original data.")
            st.rerun()

    st.download_button(
        "Download current dataset as CSV",
        working.to_csv(index=False).encode("utf-8"),
        file_name="earthquake_data_cleaned.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.caption("Cleaning changes this signed-in browser session's copy. The original DATA/raw.csv stays untouched.")


for name, default in (("logged_in", False), ("username", "")):
    if name not in st.session_state:
        st.session_state[name] = default

if not st.session_state.logged_in:
    show_login()
    st.stop()

if st.session_state.pop("welcome_pending", False):
    show_welcome_screen()
    st.rerun()

if "active_data" not in st.session_state:
    try:
        st.session_state.active_data, st.session_state.data_source = load_default_data()
    except (OSError, pd.errors.ParserError, ValueError) as error:
        st.error(str(error))
        st.info("Open Manage when data is available, or check that DATA/raw.csv contains time, place, and mag.")
        st.stop()

st.sidebar.title("Mathieu Analysis")
st.sidebar.caption(f"Signed in as {st.session_state.username}")
if "task_choice" not in st.session_state:
    st.session_state.task_choice = "Dashboard"
task = st.sidebar.radio("Choose a task", ["Data", "Dashboard", "Manage"], key="task_choice")
if st.sidebar.button("Log out", use_container_width=True):
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.pop("ai_history", None)
    st.session_state.pop("ai_api_key_input", None)
    st.session_state.pop("active_data", None)
    st.rerun()

if task == "Data":
    show_data_page(st.session_state.active_data)
elif task == "Dashboard":
    show_dashboard_page(st.session_state.active_data)
else:
    show_manage_page(st.session_state.active_data, st.session_state.data_source)
