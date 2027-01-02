import json
import requests
import pandas as pd
import streamlit as st

from datetime import date, time, datetime

from smartenergy.components.feature_engineering import (
    ALLOWED_APPLIANCES,
    ALLOWED_SEASONS
)


API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="SmartEnergy",
    page_icon="⚡",
    layout="wide"
)


def request_api(method, endpoint, **kwargs):

    response = requests.request(
        method=method,

        url=f"{API_BASE_URL}{endpoint}",

        timeout=30,

        **kwargs
    )

    if not response.ok:

        try:
            detail = response.json().get(
                "detail",
                response.text
            )

        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"API error {response.status_code}: {detail}"
        )

    return response.json()


def show_backend_status():

    st.sidebar.header("System status")

    try:

        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=3
        )

        response.raise_for_status()

        st.sidebar.success("Backend connected")

    except requests.RequestException:

        st.sidebar.error("Backend unavailable")

        st.sidebar.caption(
            "Start the FastAPI server before requesting predictions."
        )


def display_prediction(prediction):

    st.subheader("Energy prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Predicted consumption",

        f"{prediction['predicted_energy_kwh']:.3f} kWh"
    )

    col2.metric(

        "Historical readings",

        prediction["history_count"]
    )

    col3.metric(

        "Appliance",

        prediction["appliance_type"]
    )

    for warning in prediction.get("warnings", []):

        st.warning(warning)


def display_waste_detection(waste_result):

    st.subheader("Energy waste assessment")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Actual consumption",

        f"{waste_result['actual_consumption_kwh']:.3f} kWh"
    )

    col2.metric(

        "Predicted consumption",

        f"{waste_result['predicted_consumption_kwh']:.3f} kWh"
    )

    col3.metric(

        "Residual",

        f"{waste_result['residual_kwh']:.3f} kWh"
    )

    col4.metric(

        "Upper limit",

        f"{waste_result['upper_consumption_limit_kwh']:.3f} kWh"
    )

    status = waste_result["status"]

    if waste_result["is_anomaly"] is True:

        st.error(status)

        st.metric(

            "Excess above calibrated limit",

            f"{waste_result['excess_above_limit_kwh']:.3f} kWh"
        )

    elif waste_result["is_anomaly"] is None:

        st.warning(status)

    else:

        st.success(status)

    comparison = pd.DataFrame({

        "Measurement": [
            "Actual",
            "Predicted",
            "Upper limit"
        ],

        "Energy (kWh)": [

            waste_result["actual_consumption_kwh"],

            waste_result["predicted_consumption_kwh"],

            waste_result["upper_consumption_limit_kwh"]
        ]
    })

    st.bar_chart(
        comparison.set_index("Measurement")
    )

    st.caption(

        f"Threshold source: {waste_result['threshold_source']} | "

        f"Allowed residual: "
        f"{waste_result['residual_threshold_kwh']:.3f} kWh"
    )

    recommendations = waste_result.get(
        "recommendations",
        []
    )

    if recommendations:

        st.subheader("Recommendations")

        for recommendation in recommendations:

            st.markdown(f"- {recommendation}")

    st.caption(
        "An anomaly indicates potential abnormal consumption, "
        "not confirmed energy waste."
    )


def display_history(history_response):

    st.subheader("Historical consumption")

    records = history_response.get(
        "records",
        []
    )

    if not records:

        st.info("No earlier appliance readings are available.")

        return

    dataframe = pd.DataFrame(records)

    dataframe["reading_datetime"] = pd.to_datetime(
        dataframe["reading_datetime"]
    )

    dataframe = dataframe.sort_values(
        "reading_datetime"
    )

    dataframe = dataframe.rename(columns={

        "reading_datetime": "Datetime",

        "energy_consumption": "Energy Consumption (kWh)"
    })

    st.caption(

        f"Showing {len(dataframe)} of "

        f"{history_response['total_history_count']} earlier readings."
    )

    st.scatter_chart(

        dataframe,

        x="Datetime",

        y="Energy Consumption (kWh)"
    )

    st.dataframe(

        dataframe.sort_values(
            "Datetime",
            ascending=False
        ),

        hide_index=True
    )

    st.caption(
        "Each point represents an individual reading. "
        "Reading intervals may be irregular."
    )


# -------------------------------------------------
# MAIN APPLICATION
# -------------------------------------------------

st.title("SmartEnergy")

st.caption(
    "Household appliance consumption prediction "
    "and potential energy waste detection"
)

show_backend_status()


mode = st.radio(

    "Select operation",

    options=[
        "Predict consumption",
        "Assess actual consumption"
    ],

    horizontal=True
)


with st.form("energy_input_form"):

    st.subheader("Appliance information")

    col1, col2, col3 = st.columns(3)

    with col1:

        home_id = st.number_input(

            "Home ID",

            min_value=1,

            value=489,

            step=1
        )

        appliance_type = st.selectbox(

            "Appliance type",

            options=ALLOWED_APPLIANCES,

            index=ALLOWED_APPLIANCES.index("Computer")
        )

    with col2:

        reading_date = st.date_input(

            "Reading date",

            value=date(2024, 1, 1)
        )

        reading_time = st.time_input(

            "Reading time",

            value=time(23, 53),

            step=60
        )

    with col3:

        outdoor_temperature = st.number_input(

            "Outdoor temperature (°C)",

            value=29.6,

            step=0.1
        )

        household_size = st.number_input(

            "Household size",

            min_value=1,

            value=4,

            step=1
        )

    season = st.selectbox(

        "Season",

        options=ALLOWED_SEASONS
    )

    actual_consumption = None

    save_actual = False

    if mode == "Assess actual consumption":

        actual_consumption = st.number_input(

            "Actual measured consumption (kWh)",

            min_value=0.0,

            value=0.70,

            step=0.01
        )

        save_actual = st.checkbox(

            "Save this measured reading to historical database",

            value=False
        )

    submitted = st.form_submit_button(

        "Run analysis",

        type="primary"
    )


if submitted:

    reading_datetime = datetime.combine(

        reading_date,

        reading_time
    )

    payload = {

        "home_id": int(home_id),

        "appliance_type": appliance_type,

        "reading_datetime": reading_datetime.isoformat(),

        "outdoor_temperature": float(outdoor_temperature),

        "household_size": int(household_size),

        "season": season
    }

    history_params = {

        "home_id": int(home_id),

        "appliance_type": appliance_type,

        "reading_datetime": reading_datetime.isoformat(),

        "limit": 50
    }

    st.session_state.pop(
        "last_analysis",
        None
    )

    try:

        with st.spinner("Analyzing energy consumption..."):

            if mode == "Assess actual consumption":

                payload["actual_consumption"] = float(
                    actual_consumption
                )

                payload["save_actual"] = save_actual

                endpoint = "/detect"

            else:

                endpoint = "/predict"

            result = request_api(

                "POST",

                endpoint,

                json=payload
            )

            history_response = None

            history_error = None

            try:

                history_response = request_api(

                    "GET",

                    "/history",

                    params=history_params
                )

            except Exception as e:

                history_error = str(e)

            st.session_state["last_analysis"] = {

                "mode": mode,

                "payload": payload,

                "result": result,

                "history": history_response,

                "history_error": history_error
            }

    except Exception as e:

        st.error(str(e))


# -------------------------------------------------
# DISPLAY LAST ANALYSIS
# -------------------------------------------------

if "last_analysis" in st.session_state:

    analysis = st.session_state["last_analysis"]

    result = analysis["result"]

    request_payload = analysis["payload"]

    st.divider()

    st.caption(

        f"Last analysis: Home {request_payload['home_id']} | "

        f"{request_payload['appliance_type']} | "

        f"{request_payload['reading_datetime']}"
    )

    if analysis["mode"] == "Assess actual consumption":

        display_prediction(
            result["prediction"]
        )

        display_waste_detection(
            result["waste_detection"]
        )

        if result["actual_reading_saved"] is True:

            st.success(
                "Actual consumption reading saved successfully."
            )

        elif result["actual_reading_saved"] is False:

            st.info(
                "Reading already exists. No duplicate was inserted."
            )

    else:

        display_prediction(result)

    if analysis["history"] is not None:

        display_history(
            analysis["history"]
        )

    elif analysis["history_error"]:

        st.warning(
            "Historical chart unavailable: "
            + analysis["history_error"]
        )

    st.download_button(

        label="Export analysis result",

        data=json.dumps(
            result,
            indent=4
        ),

        file_name="smartenergy_result.json",

        mime="application/json"
    )