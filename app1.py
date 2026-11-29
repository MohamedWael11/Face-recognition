
import streamlit as st
import face_recognition
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="Face Recognition",
    page_icon="🧑",
    layout="wide"
)

st.title("🧑 Face Recognition System")
st.write(
    "Register authorized faces and recognize them "
    "from an uploaded image."
)

st.warning(
    "Use only face images you have permission to process. "
    "Uploaded images are not permanently saved by this app.")



def get_face_encoding(image_file):
    """Detect faces after trying different image orientations."""

    image = face_recognition.load_image_file(image_file)

    for rotation in range(4):
        rotated_image = np.ascontiguousarray(
            np.rot90(image, rotation)
        )

        for upsample in [1, 2]:
            face_locations = face_recognition.face_locations(
                rotated_image,
                number_of_times_to_upsample=upsample,
                model="hog"
            )

            if face_locations:
                encodings = face_recognition.face_encodings(
                    rotated_image,
                    known_face_locations=face_locations
                )

                return rotated_image, encodings

    return image, []



st.header("1. Register known faces")

known_files = st.file_uploader(
    "Upload registered face images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key="known_faces"
)

known_encodings = []
known_names = []

if known_files:
    for file in known_files:
        try:
            image, encodings = get_face_encoding(file)

            if len(encodings) == 0:
                st.warning(f"No face detected in {file.name}")
                continue

            if len(encodings) > 1:
                st.warning(
                    f"More than one face in {file.name}. "
                    "Use an image with one face."
                )
                continue

            name = file.name.rsplit(".", 1)[0]

            known_encodings.append(encodings[0])
            known_names.append(name)

        except Exception as error:
            st.error(f"Could not process {file.name}: {error}")

    st.success(f"Registered faces: {len(known_names)}")


st.header("2. Recognize a face")

query_file = st.file_uploader(
    "Upload an image to recognize",
    type=["jpg", "jpeg", "png"],
    key="query_image"
)

if query_file:
    query_image, query_encodings = get_face_encoding(query_file)

    st.image(
        query_image,
        caption="Uploaded image",
        width="stretch"
    )

    if len(query_encodings) == 0:
        st.error("No face detected in the uploaded image.")

    elif not known_encodings:
        st.info("Please register at least one face first.")

    else:
        st.subheader("Recognition Results")

        for index, query_encoding in enumerate(query_encodings):
            distances = face_recognition.face_distance(
                known_encodings,
                query_encoding
            )

            best_match_index = np.argmin(distances)
            best_distance = distances[best_match_index]

            threshold = 0.50

            if best_distance < threshold:
                matched_name = known_names[best_match_index]

                st.success(
                    f"Face {index + 1}: Match found — {matched_name}"
                )

                st.write(
                    f"Face distance: {best_distance:.3f}"
                )

            else:
                st.error(
                    f"Face {index + 1}: Unknown Person"
                )

                st.write(
                    f"Closest face distance: {best_distance:.3f}"
                )

        st.caption(
            "Face distance is a similarity measure, not a "
            "probability or guaranteed confidence score."
        )
