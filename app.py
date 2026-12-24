
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from datetime import datetime
import pandas as pd
import numpy as np
import os
import cv2

st.set_page_config(
    page_title="AI-PCB Inspector",
    page_icon="🔍",
    layout="wide"
)

PROJECT = "/content/drive/MyDrive/AI_PCB_Inspector"
MODEL_PATH = os.path.join(PROJECT, "models", "best.pt")
OUTPUT_DIR = os.path.join(PROJECT, "output_images")
REPORT_DIR = os.path.join(PROJECT, "reports")

st.title("AI-PCB Inspector")
st.caption("AI-based visual PCB defect detection prototype")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

if not os.path.isfile(MODEL_PATH):
    st.error("Trained model not found.")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Upload a PCB image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    st.subheader("Original PCB Image")
    st.image(image, use_container_width=True)

    if st.button("Inspect PCB", type="primary"):

        with st.spinner("Analysing PCB image..."):

            results = model.predict(
                source=image_array,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()

            annotated_rgb = cv2.cvtColor(
                annotated, cv2.COLOR_BGR2RGB
            )

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            os.makedirs(OUTPUT_DIR, exist_ok=True)
            os.makedirs(REPORT_DIR, exist_ok=True)

            image_name = f"inspection_{timestamp}.jpg"
            report_name = f"pcb_report_{timestamp}.csv"

            image_path = os.path.join(OUTPUT_DIR, image_name)
            report_path = os.path.join(REPORT_DIR, report_name)

            cv2.imwrite(image_path, annotated)

            rows = []

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                rows.append({
                    "Defect": model.names[class_id],
                    "Confidence (%)": round(score * 100, 2),
                    "X1": round(x1, 1),
                    "Y1": round(y1, 1),
                    "X2": round(x2, 1),
                    "Y2": round(y2, 1)
                })

            columns = [
                "Defect", "Confidence (%)",
                "X1", "Y1", "X2", "Y2"
            ]

            df = pd.DataFrame(rows, columns=columns)
            df.to_csv(report_path, index=False)

            st.session_state["annotated"] = annotated_rgb
            st.session_state["report"] = df
            st.session_state["report_path"] = report_path
            st.session_state["report_name"] = report_name
            st.session_state["image_path"] = image_path
            st.session_state["inspection_done"] = True

if st.session_state.get("inspection_done", False):

    st.divider()
    st.subheader("Inspection Results")

    annotated = st.session_state["annotated"]
    df = st.session_state["report"]

    if len(df) > 0:
        st.warning(
            f"{len(df)} visual defect detection(s) found. "
            "Manual review is required."
        )
        st.write("Status: REVIEW REQUIRED")
    else:
        st.info(
            "No defects detected above the selected threshold. "
            "Manual review is still required."
        )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            annotated,
            caption="Detected PCB defects",
            use_container_width=True
        )

    with col2:
        st.write("Detection Details")
        st.dataframe(df, use_container_width=True)

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download CSV Report",
            data=csv_data,
            file_name=st.session_state["report_name"],
            mime="text/csv"
        )

    st.success("Inspection files saved successfully.")
    st.write("Report:", st.session_state["report_path"])
    st.write("Annotated image:", st.session_state["image_path"])

st.divider()
st.caption(
    "Educational prototype only. Visual detection cannot verify "
    "electrical connectivity or certify PCB functionality."
)
