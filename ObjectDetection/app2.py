
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Object Detection",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Object Detection App")
st.write("Detect objects in images using YOLO.")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Original Image",
        width="stretch"
    )

    if st.button("Detect Objects"):
        with st.spinner("Detecting objects..."):
            results = model.predict(
                np.array(image),
                conf=confidence
            )

            result_image = results[0].plot()
            result_image = result_image[:, :, ::-1]

            st.subheader("Detection Result")

            st.image(
                result_image,
                caption="Detected Objects",
                width="stretch"
            )

            boxes = results[0].boxes

            if boxes is not None and len(boxes) > 0:
                st.subheader("Detected Objects")

                detected_objects = []

                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    conf = float(box.conf[0])

                    detected_objects.append({
                        "Object": class_name,
                        "Confidence": f"{conf:.2%}"
                    })

                st.table(detected_objects)

            else:
                st.warning("No objects detected.")
