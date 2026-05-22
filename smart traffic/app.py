import streamlit as st
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from tensorflow.keras.models import load_model
import plotly.express as px
import plotly.graph_objects as go
from collections import deque
from datetime import datetime
import joblib
from collections import deque
from datetime import datetime


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="AI Smart Traffic Management",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM UI
# -------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1,h2,h3 {
    color: white;
}

[data-testid="stMetric"] {
    background-color: #1E1E1E;
    padding: 15px;
    border-radius: 15px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.title("🚦 AI BASED SMART TRAFFIC MANAGEMENT SYSTEM")

st.markdown("---")

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------

vehicle_model = YOLO("yolo11n.pt")

event_model = YOLO("best.pt")

lstm_model = load_model("lstm_model.keras")
target_scaler = joblib.load("target_scaler.pkl")
scaler = joblib.load("Traffic_Management\scaler.pkl")

tracker = DeepSort(
    max_age=10,
    n_init=3
)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.header("⚙ SYSTEM SETTINGS")

camera_url = st.sidebar.text_input(
    "IP Webcam URL",
    "http://10.127.15.26:8080/video"
)

start_button = st.sidebar.button("▶ START MONITORING")

# -------------------------------------------------
# LIVE DATA STORAGE
# -------------------------------------------------

vehicle_history = deque(maxlen=50)

time_history  = deque(maxlen=50)

prediction_history = deque(maxlen=50)

lstm_sequence = deque(maxlen=10)

frame_id = 0

# -------------------------------------------------
# DASHBOARD PLACEHOLDERS
# -------------------------------------------------

video_placeholder = st.empty()

analytics_placeholder = st.empty()

graph_placeholder = st.empty()

prediction_placeholder = st.empty()

alert_placeholder = st.empty()

# -------------------------------------------------
# START MONITORING
# -------------------------------------------------

if start_button:

    cap = cv2.VideoCapture(camera_url)

    vehicle_classes = [
        'car',
        'truck',
        'bus',
        'motorcycle',
        'bicycle'
    ]

    while True:

        ret, frame = cap.read()

        if not ret:
            st.error("Failed to access camera.")
            break

        # -----------------------------------------
        # YOLO DETECTION
        # -----------------------------------------

        results = vehicle_model(
            frame,
            conf=0.5
        )

        detections = []

        for r in results:

            boxes = r.boxes

            for box in boxes:

                class_id = int(box.cls[0])

                class_name = vehicle_model.names[class_id]

                confidence = float(box.conf[0])

                if class_name in vehicle_classes:

                    x1, y1, x2, y2 = box.xyxy[0]

                    x1 = int(x1)
                    y1 = int(y1)
                    x2 = int(x2)
                    y2 = int(y2)

                    width = x2 - x1
                    height = y2 - y1

                    # Ignore tiny boxes
                    if width < 40 or height < 40:
                        continue

                    detections.append((
                        [x1, y1, width, height],
                        confidence,
                        class_name
                    ))

        # -----------------------------------------
        # DEEPSORT TRACKING
        # -----------------------------------------

        tracks = tracker.update_tracks(
            detections,
            frame=frame
        )

        vehicle_count = 0

        for track in tracks:

            if not track.is_confirmed():
                continue

            track_id = track.track_id

            ltrb = track.to_ltrb()

            x1, y1, x2, y2 = map(int, ltrb)

            vehicle_count += 1

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # -----------------------------------------
        # TRAFFIC STATUS
        # -----------------------------------------

        if vehicle_count <= 5:

            traffic_status = "LOW TRAFFIC"

            traffic_color = "green"

            congestion_level = "20%"

            avg_speed = 60

            reason = "Traffic flow is smooth."

        elif vehicle_count <= 15:

            traffic_status = "MEDIUM TRAFFIC"

            traffic_color = "orange"

            congestion_level = "60%"

            avg_speed = 35

            reason = "Moderate congestion due to increased vehicle flow."

        else:

            traffic_status = "HIGH TRAFFIC"

            traffic_color = "red"

            congestion_level = "90%"

            avg_speed = 15

            reason = "Heavy congestion caused by high vehicle density."

        # -----------------------------------------
        # EVENT DETECTION
        # -----------------------------------------

        event_results = event_model(
            frame,
            conf=0.5
        )

        detected_events = []

        for r in event_results:

            boxes = r.boxes

            for box in boxes:

                class_id = int(box.cls[0])

                event_name = event_model.names[class_id]

                detected_events.append(event_name)

        detected_events = list(set(detected_events))

        if len(detected_events) == 0:

            event_output = "No Event"

        else:

            event_output = ", ".join(detected_events)

        # -----------------------------------------
        # LSTM FUTURE PREDICTION
        # -----------------------------------------

        current_time = datetime.now()

        hour = current_time.hour

        day = current_time.weekday()

        avg_speed_kmph = avg_speed

        congestion_numeric = vehicle_count / 20

        # Current feature vector
        current_features = [
            vehicle_count,
            avg_speed_kmph,
            congestion_numeric,
            hour,
            day,
            vehicle_count
        ]

        scaled_features = scaler.transform(
            [current_features]
        )[0]

        # Store sequence
        lstm_sequence.append(scaled_features)

        future_prediction = "Collecting Data..."

        future_value = vehicle_count

        # Only predict after 10 timestamps
        if len(lstm_sequence) == 10:

            # Convert to numpy array
            lstm_input = np.array(lstm_sequence)

            # Reshape for LSTM
            lstm_input = lstm_input.reshape((1, 10, 6))

            # Predict
            pred_scaled  = lstm_model.predict(
                lstm_input,
                verbose=0
            )

            pred_actual = target_scaler.inverse_transform(
                pred_scaled
            )

            traffic_change = float(pred_actual[0][0])

            print("Predictions :" , traffic_change)

            future_value = int(
                vehicle_count + traffic_change
            )

            print("Traffic Change:", traffic_change)

            print("Future Traffic:", future_value)

            # Traffic forecasting
            if future_value <= 10:

                future_prediction = "LOW TRAFFIC"

            elif future_value <= 25:

                future_prediction = "MEDIUM TRAFFIC"

            else:

                future_prediction = "HIGH TRAFFIC"

            prediction_value = future_value

            prediction = future_prediction

        # -----------------------------------------
        # STORE GRAPH DATA
        # -----------------------------------------

        vehicle_history.append(vehicle_count)

        prediction_history.append(future_value)

        current_timestamp = datetime.now().strftime("%H:%M:%S")
        time_history.append(current_timestamp)

        # -----------------------------------------
        # DISPLAY ON FRAME
        # -----------------------------------------

        color_map = {
            "green": (0, 255, 0),
            "orange": (0, 255, 255),
            "red": (0, 0, 255)
        }

        cv2.putText(
            frame,
            f"Vehicles: {vehicle_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color_map[traffic_color],
            3
        )

        cv2.putText(
            frame,
            f"Traffic: {traffic_status}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color_map[traffic_color],
            3
        )

        # -----------------------------------------
        # SHOW VIDEO
        # -----------------------------------------

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        video_placeholder.image(
            frame_rgb,
            channels="RGB",
            use_container_width=True
        )

        # -----------------------------------------
        # ANALYTICS CARDS
        # -----------------------------------------

        col1, col2, col3, col4 = analytics_placeholder.columns(4)

        with col1:
            st.metric(
                "🚗 Vehicles",
                vehicle_count
            )

        with col2:
            st.metric(
                "🚦 Current Traffic",
                traffic_status
            )

        with col3:
            st.metric(
                "🚀 Avg Speed",
                f"{avg_speed} km/h"
            )

        with col4:
            st.metric(
                "📊 Congestion",
                congestion_level
            )

        # -----------------------------------------
# LIVE TRAFFIC GRAPH
# -----------------------------------------

        historical_values = list(vehicle_history)

        # Forecast value
        forecast_value = future_value

        # Combine values
        combined_values = historical_values + [forecast_value]

        # Historical timestamps
        combined_times = list(time_history)

        # Future timestamp
        future_time = datetime.now().strftime("%H:%M:%S")

        combined_times.append(future_time)

        fig = go.Figure()

        # Historical Traffic Line
        fig.add_trace(go.Scatter(
            x=combined_times[:-1],
            y=combined_values[:-1],
            mode='lines+markers',
            name='Current Traffic',
            line=dict(
                color='cyan',
                width=4
            )
        ))

        # Forecast Extension
        fig.add_trace(go.Scatter(
            x=combined_times[-2:],
            y=combined_values[-2:],
            mode='lines+markers',
            name='Forecast',
            line=dict(
                color='red',
                width=4,
                dash='dash'
            )
        ))

        fig.update_layout(
            title='📈 AI-Based Traffic Forecasting',
            xaxis_title='Live Timestamps',
            yaxis_title='Vehicle Flow Prediction',
            template='plotly_dark',
            height=450,
            paper_bgcolor='#111827',
            plot_bgcolor='#111827',
            font=dict(color='white'),
            showlegend=True
        )

        graph_placeholder.plotly_chart(
            fig,
            use_container_width=True
        )


        fig.add_annotation(

        x=combined_times[-1],

        y=combined_values[-1],

        text=f"Predicted: {forecast_value}",

        showarrow=True,

        arrowhead=2,

        font=dict(color="white", size=14)

    )

        # -----------------------------------------
        # PREDICTION SECTION
        # -----------------------------------------

        prediction_placeholder.markdown(f"""
        ## 🔮 Future Traffic Prediction

        ### Predicted Traffic After Few Minutes:
        # {future_prediction}

        ### 🧠 AI Reasoning:
        {reason}

        ### 🚨 Detected Events:
        {event_output}
        """)

        # -----------------------------------------
        # ALERTS
        # -----------------------------------------

        if traffic_status == "HIGH TRAFFIC":

            alert_placeholder.error(
                "⚠ Heavy congestion detected! Traffic flow is critically high."
            )

        elif traffic_status == "MEDIUM TRAFFIC":

            alert_placeholder.warning(
                "⚠ Moderate traffic detected."
            )

        else:

            alert_placeholder.success(
                "✅ Traffic flow is smooth."
            )

    cap.release()