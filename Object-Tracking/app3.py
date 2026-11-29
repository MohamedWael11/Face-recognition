import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO

st.set_page_config(
    page_title="Object Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Object Tracking App")
st.write("Upload a video to detect and track objects.")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

uploaded_video = st.file_uploader(
    "Upload Video",
    type=["mp4", "avi", "mov", "mkv"]
)

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

if uploaded_video:

    st.video(uploaded_video)

if st.button("Start Tracking"):

    input_path = None
    output_path = None
    cap = None
    writer = None

    try:
        # Save uploaded video
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_input:
            temp_input.write(uploaded_video.getvalue())
            input_path = temp_input.name

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            st.error("Could not open the video.")
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            fps = 25

        # Create output video
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_output:
            output_path = temp_output.name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        progress = st.progress(0)
        status = st.empty()

        frame_count = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                verbose=False
            )

            annotated_frame = results[0].plot()

            writer.write(annotated_frame)

            frame_count += 1

            # Update progress every 5 frames
            if frame_count % 5 == 0 or frame_count == total_frames:

                if total_frames > 0:
                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

                status.text(
                    f"Processing frame {frame_count} "
                    f"of {total_frames}"
                )

        status.success("Tracking completed!")

    except Exception as error:
        st.error(f"Tracking error: {error}")

    finally:
        # IMPORTANT: Release video files before deleting them
        if cap is not None:
            cap.release()

        if writer is not None:
            writer.release()

        # Delete temporary input only after release
        if input_path and os.path.exists(input_path):
            try:
                os.remove(input_path)
            except PermissionError:
                st.warning(
                    "Could not delete temporary input video."
                )

    # Show result after processing and releasing the writer
    if output_path and os.path.exists(output_path):

        st.subheader("Tracking Result")

        st.video(output_path)

        with open(output_path, "rb") as video_file:
            st.download_button(
                label="Download Tracking Video",
                data=video_file.read(),
                file_name="tracking_result.mp4",
                mime="video/mp4"
            )
