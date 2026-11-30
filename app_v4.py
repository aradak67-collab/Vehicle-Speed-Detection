import streamlit as st
import cv2
import pandas as pd
import tempfile
import subprocess
import imageio_ffmpeg
import plotly.express as px

from pathlib import Path
from ultralytics import YOLO

st.set_page_config(
    page_title="Vehicle Speed Detection",
    page_icon="🚗",
    layout="wide"
)


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06);
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 700;
    font-size: 20px !important;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    font-weight: 600;
}

.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #2563EB;
    color: #2563EB;
}

</style>
""", unsafe_allow_html=True)

st.title("🚗 Vehicle Speed Detection System")
st.caption("V4 | Traffic Monitoring and Analysis")

st.sidebar.header("System Settings")

speed_limit = st.sidebar.number_input(
    "Speed Limit (km/h)", 1, 200, 90
)

distance = st.sidebar.number_input(
    "Distance (meters)", 0.1, 1000.0, 20.0
)

st.sidebar.subheader("Measurement Lines")
a_y = st.sidebar.slider("Line A height (%)", 0.0, 99.0, 300/1080*100, 0.1, format="%.1f")
b_y = st.sidebar.slider("Line B height (%)", 0.0, 99.0, 800/1080*100, 0.1, format="%.1f")
a_x = st.sidebar.slider("Line A horizontal range (%)", 0.0, 100.0, (650/1920*100, 1300/1920*100), 0.1)
b_x = st.sidebar.slider("Line B horizontal range (%)", 0.0, 100.0, (300/1920*100, 1700/1920*100), 0.1)

def geometry(w, h):
    return (int((h-1)*a_y/100), int((h-1)*b_y/100),
            int((w-1)*a_x[0]/100), int((w-1)*a_x[1]/100),
            int((w-1)*b_x[0]/100), int((w-1)*b_x[1]/100))

@st.cache_data(max_entries=2)
def preview_frame(video_bytes, suffix):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("preview" + suffix)
        path.write_bytes(video_bytes)
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()

uploaded_file = st.file_uploader(
    "Upload Traffic Video",
    type=["mp4", "avi", "mov"]
)

st.info("Estimated speed for demonstration only.")

if uploaded_file is not None:
    st.video(uploaded_file)

    frame = preview_frame(uploaded_file.getvalue(), Path(uploaded_file.name).suffix)
    valid = a_y < b_y and a_x[0] < a_x[1] and b_x[0] < b_x[1]
    if frame is not None:
        ph, pw = frame.shape[:2]
        ya, yb, xa1, xa2, xb1, xb2 = geometry(pw, ph)
        valid = valid and ya < yb and xa1 < xa2 and xb1 < xb2
        cv2.line(frame, (xa1, ya), (xa2, ya), (0,255,0), 5)
        cv2.line(frame, (xb1, yb), (xb2, yb), (0,0,255), 5)
        st.image(frame, channels="BGR", caption="Preview: Line A (green), Line B (red)", width="stretch")
    else:
        st.error("Cannot read preview frame")
    if not valid:
        st.error("Line A must be above Line B; both lines need positive width.")
    st.caption("Measurement direction: A to B (downward in the image).")
    if st.button("Start Detection", disabled=not valid or frame is None):

        with tempfile.TemporaryDirectory() as folder:

            input_path = str(Path(folder) / ("input" + Path(uploaded_file.name).suffix))
            output_path = str(Path(folder) / "output.mp4")
            web_path = str(Path(folder) / "web.mp4")

            Path(input_path).write_bytes(
                uploaded_file.getvalue()
            )

            model = YOLO("yolo26n.pt")
            cap = cv2.VideoCapture(input_path)

            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if not cap.isOpened() or fps <= 0:
                cap.release()
                st.error("Cannot open video")
                st.stop()

            out = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h)
            )

            if not out.isOpened():
                cap.release()
                st.error("Cannot create video")
                st.stop()

            line_a, line_b, ax1, ax2, bx1, bx2 = geometry(w, h)

            starts = {}
            speeds = {}
            previous = {}
            types = {}

            frame_count = 0
            progress = st.progress(0)

            try:
                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    frame_count += 1

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        classes=[2, 3, 5, 7],
                        conf=0.4,
                        device="cpu",
                        verbose=False
                    )

                    boxes = results[0].boxes

                    if boxes is not None and boxes.id is not None:

                        for box in boxes:

                            x1, y1, x2, y2 = map(
                                int, box.xyxy[0].tolist()
                            )

                            tid = int(box.id.item())
                            kind = model.names[int(box.cls.item())]

                            types[tid] = kind

                            cx = (x1 + x2) // 2
                            cy = y2

                            if tid in previous:

                                px1, py1, pf = previous[tid]

                                if py1 < line_a <= cy:
                                    r = (line_a - py1) / (cy - py1)
                                    cross_x = px1 + r * (cx - px1)

                                    if ax1 <= cross_x <= ax2:
                                        starts[tid] = (
                                            pf + r * (frame_count - pf)
                                        ) / fps

                                if py1 < line_b <= cy:
                                    r = (line_b - py1) / (cy - py1)
                                    cross_x = px1 + r * (cx - px1)

                                    if bx1 <= cross_x <= bx2 and tid in starts:

                                        end = (
                                            pf + r * (frame_count - pf)
                                        ) / fps

                                        elapsed = end - starts[tid]

                                        if elapsed > 0 and tid not in speeds:
                                            speeds[tid] = distance / elapsed * 3.6

                            previous[tid] = (cx, cy, frame_count)

                            color = (0, 255, 255)
                            label = f"ID:{tid} {kind} | Measuring"

                            if tid in speeds:

                                speed = speeds[tid]

                                if speed > speed_limit:
                                    color = (0, 0, 255)
                                    status = "Overspeed"
                                else:
                                    color = (0, 255, 0)
                                    status = "Normal"

                                label = f"ID:{tid} | Est. {speed:.1f} km/h | {status}"

                            cv2.rectangle(
                                frame, (x1, y1), (x2, y2), color, 3
                            )

                            cv2.putText(
                                frame, label,
                                (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, color, 2
                            )

                    cv2.line(
                        frame, (ax1, line_a),
                        (ax2, line_a), (0, 255, 0), 5
                    )

                    cv2.line(
                        frame, (bx1, line_b),
                        (bx2, line_b), (0, 0, 255), 5
                    )

                    out.write(frame)

                    if total_frames > 0:
                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

            finally:
                cap.release()
                out.release()

            if frame_count == 0:
                st.error("No frames processed")
                st.stop()

            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i", output_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                web_path
            ], check=True)

            data = []

            for tid, speed in speeds.items():
                data.append({
                    "Vehicle ID": tid,
                    "Vehicle Type": types[tid],
                    "Speed (km/h)": round(speed, 2),
                    "Status": "Overspeed" if speed > speed_limit else "Normal"
                })

            st.session_state["df"] = pd.DataFrame(
                data,
                columns=[
                    "Vehicle ID",
                    "Vehicle Type",
                    "Speed (km/h)",
                    "Status"
                ]
            )

            st.session_state["video"] = Path(web_path).read_bytes()
            st.session_state["limit"] = speed_limit
            st.session_state["distance"] = distance
            st.session_state["source_name"] = uploaded_file.name
            st.session_state["lines"] = (a_y, b_y, a_x, b_x)

            progress.progress(1.0)
            st.success("Detection Completed!")

if "df" in st.session_state:

    df = st.session_state["df"]

    st.header("Detection Results")
    st.caption("Processed file: " + st.session_state.get("source_name", "Previous video"))
    if uploaded_file is None or uploaded_file.name != st.session_state.get("source_name") or (a_y, b_y, a_x, b_x) != st.session_state.get("lines") or distance != st.session_state["distance"] or speed_limit != st.session_state["limit"]:
        st.info("Showing previous results. Run detection again to apply current settings.")

    st.caption(
        f"Processed limit: {st.session_state['limit']} km/h | "
        f"Distance: {st.session_state['distance']} m"
    )

    total = len(df)
    normal = len(df[df["Status"] == "Normal"])
    over = len(df[df["Status"] == "Overspeed"])

    avg = df["Speed (km/h)"].mean() if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Measured Vehicles", total)
    c2.metric("Average Speed", f"{avg:.2f} km/h")
    c3.metric("Normal", normal)
    c4.metric("Overspeed", over)

    c5, c6 = st.columns(2)
    c5.metric("Maximum Estimated Speed", f"{df['Speed (km/h)'].max():.2f} km/h" if total else "N/A")
    c6.metric("Minimum Estimated Speed", f"{df['Speed (km/h)'].min():.2f} km/h" if total else "N/A")

    st.subheader("Processed Video")
    st.video(st.session_state["video"])

    if not df.empty:

        fig = px.bar(
            df,
            x="Vehicle ID",
            y="Speed (km/h)",
            color="Status",
            color_discrete_map={
                "Normal": "#22c55e",
                "Overspeed": "#ef4444"
            }
        )

        fig.add_hline(
            y=st.session_state["limit"],
            line_dash="dash"
        )

        fig.update_xaxes(type="category")
        st.plotly_chart(fig)

        pie = px.pie(
            df,
            names="Status",
            hole=0.4,
            color="Status",
            color_discrete_map={
                "Normal": "#22c55e",
                "Overspeed": "#ef4444"
            }
        )

        left, right = st.columns(2)
        left.plotly_chart(pie)
        counts = df.groupby("Vehicle Type").size().reset_index(name="Count")
        right.plotly_chart(px.bar(counts, x="Vehicle Type", y="Count", title="Measured Vehicles by Type"))

    else:
        st.warning("No vehicles crossed both lines.")

    st.subheader("Vehicle Speed Report")
    status_filter = st.selectbox("Filter by status", ["All", "Normal", "Overspeed"])
    filtered = df if status_filter == "All" else df[df["Status"] == status_filter]
    st.dataframe(filtered, width="stretch")
    st.caption("CSV download includes all measured vehicles.")

    st.download_button(
        "Download CSV",
        df.to_csv(index=False),
        "vehicle_speed_report.csv",
        "text/csv"
    )

    st.download_button(
        "Download Video",
        st.session_state["video"],
        "vehicle_speed_result.mp4",
        "video/mp4"
    )

    st.warning(
        "Estimated speeds require real-world calibration."
    )
