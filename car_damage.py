"""
Vehicle Damage Detection - Streamlit App
Pipeline: Stage 0 (damaged/whole) -> Model 1 (damage type) + Model 2 (severity) -> Grad-CAM
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.cm as cm
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image

# ----------------------------
# CONFIG - update these paths to match your saved model files
# ----------------------------
STAGE0_MODEL_PATH = "final_models/stage0_damaged_vs_whole.h5"
MODEL1_PATH = "final_models/model1_damage_type.h5"
MODEL2_PATH = "final_models/model2_severity.h5"

IMG_SIZE = (224, 224)

STAGE0_LABELS = ["00-damage", "01-whole"]
MODEL1_LABELS = [
    "crack",
    "dent",
    "glass_shatter",
    "lamp_broken",
    "scratch",
    "tire_flat",
]
MODEL2_LABELS = ["01-minor", "02-moderate", "03-severe"]

STAGE0_BACKBONE = "efficientnetb0"
MODEL1_BACKBONE = "efficientnetb0"
MODEL2_BACKBONE = "efficientnetb3"
LAST_CONV_LAYER = "top_activation"


# ----------------------------
# LOAD MODELS (cached so they only load once)
# ----------------------------
@st.cache_resource
def load_all_models():
    stage0_model = load_model(STAGE0_MODEL_PATH)
    model1 = load_model(MODEL1_PATH)
    model2 = load_model(MODEL2_PATH)
    return stage0_model, model1, model2


stage0_model, model1, model2 = load_all_models()


# ----------------------------
# GRAD-CAM FUNCTIONS
# ----------------------------
def make_gradcam_heatmap(
    img_array, model, backbone_name, last_conv_layer_name, pred_index=None
):
    backbone = model.get_layer(backbone_name)
    conv_model = tf.keras.models.Model(
        backbone.input, backbone.get_layer(last_conv_layer_name).output
    )

    layer_names_after_backbone = []
    found_backbone = False
    for layer in model.layers:
        if found_backbone:
            layer_names_after_backbone.append(layer.name)
        if layer.name == backbone_name:
            found_backbone = True

    with tf.GradientTape() as tape:
        conv_output = conv_model(img_array)
        tape.watch(conv_output)
        x = conv_output
        for layer_name in layer_names_after_backbone:
            x = model.get_layer(layer_name)(x)
        predictions = x
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def overlay_gradcam(original_img_array, heatmap, alpha=0.4):
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]
    jet_heatmap = keras_image.array_to_img(jet_heatmap * 255)
    jet_heatmap = jet_heatmap.resize((IMG_SIZE[1], IMG_SIZE[0]))
    jet_heatmap = keras_image.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + original_img_array
    superimposed_img = np.clip(superimposed_img, 0, 255).astype("uint8")
    return superimposed_img


def predict_with_gradcam(pil_img, model, backbone_name, labels):
    # Match notebook preprocessing exactly: save and reload via keras_image.load_img,
    # since PIL's .resize() and keras_image.load_img() can use different interpolation
    # defaults, which was confirmed to shift borderline predictions.
    temp_path = "_temp_upload.jpg"
    pil_img.save(temp_path)
    img_resized = keras_image.load_img(temp_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img_resized)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch.copy())

    preds = model.predict(img_preprocessed, verbose=0)
    pred_index = int(np.argmax(preds[0]))
    pred_label = labels[pred_index]
    confidence = float(preds[0][pred_index])

    heatmap = make_gradcam_heatmap(
        img_preprocessed, model, backbone_name, LAST_CONV_LAYER, pred_index
    )
    overlay = overlay_gradcam(img_array, heatmap)

    return pred_label, confidence, overlay


# ----------------------------
# SUMMARY LINE GENERATOR
# ----------------------------
def build_summary(damage_type, severity):
    next_step = {
        "01-minor": "Recommend quick visual approval",
        "02-moderate": "Route to body-shop estimate",
        "03-severe": "Escalate for in-person inspection",
    }
    severity_display = severity.split("-")[1].capitalize()
    damage_display = damage_type.replace("_", " ").capitalize()
    return f"Detected: {damage_display} - {severity_display} damage -> Suggested next step: {next_step[severity]}"


# ----------------------------
# STREAMLIT UI
# ----------------------------
st.set_page_config(page_title="Vehicle Damage Detection", layout="wide")
st.title("Vehicle Damage Detection for Automated Insurance Claim Assessment")
st.write(
    "Upload a vehicle photo to detect damage, classify its type and severity, and view the model's focus area."
)

uploaded_file = st.file_uploader("Upload a vehicle photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Checking for damage..."):
        stage0_label, stage0_conf, stage0_overlay = predict_with_gradcam(
            pil_img, stage0_model, STAGE0_BACKBONE, STAGE0_LABELS
        )

    if stage0_label == "01-whole":
        # Safety net: run Model 1 in the background as a cross-check.
        # This does not make Stage 0 itself more accurate — it simply catches
        # cases where Stage 0 says "whole" but Model 1 independently detects
        # a damage type with meaningful confidence, and surfaces the conflict
        # instead of silently trusting Stage 0 alone.
        with st.spinner("Running secondary check..."):
            check_label, check_conf, check_overlay = predict_with_gradcam(
                pil_img, model1, MODEL1_BACKBONE, MODEL1_LABELS
            )

        if check_conf > 0.60:
            st.warning(
                f"Stage 0 reported no damage (confidence: {stage0_conf:.1%}), but the damage-type "
                f"model independently detected possible '{check_label.replace('_', ' ')}' "
                f"({check_conf:.1%} confidence). Results conflict — manual review recommended."
            )
            col_a, col_b = st.columns(2)
            with col_a:
                st.image(
                    stage0_overlay,
                    caption="Grad-CAM (Stage 0 — said whole)",
                    use_container_width=True,
                )
            with col_b:
                st.image(
                    check_overlay,
                    caption=f"Grad-CAM (Secondary check — {check_label})",
                    use_container_width=True,
                )
        else:
            st.success(f"No damage detected (confidence: {stage0_conf:.1%})")
            if stage0_conf < 0.65:
                st.caption(
                    "⚠️ Confidence is low — this may be a subtle or hard-to-see damage case. Consider a closer or clearer photo."
                )
            with col2:
                st.image(
                    stage0_overlay,
                    caption="Grad-CAM (Stage 0)",
                    use_container_width=True,
                )
    else:
        st.warning(f"Damage detected (confidence: {stage0_conf:.1%})")

        with st.spinner("Classifying damage type and severity..."):
            type_label, type_conf, type_overlay = predict_with_gradcam(
                pil_img, model1, MODEL1_BACKBONE, MODEL1_LABELS
            )
            severity_label, severity_conf, severity_overlay = predict_with_gradcam(
                pil_img, model2, MODEL2_BACKBONE, MODEL2_LABELS
            )

        st.subheader("Results")
        r1, r2 = st.columns(2)
        with r1:
            st.metric(
                "Damage Type",
                type_label.replace("_", " ").title(),
                f"{type_conf:.1%} confidence",
            )
            st.image(
                type_overlay, caption="Grad-CAM - Damage Type", use_container_width=True
            )
        with r2:
            st.metric(
                "Severity",
                severity_label.split("-")[1].title(),
                f"{severity_conf:.1%} confidence",
            )
            st.image(
                severity_overlay,
                caption="Grad-CAM - Severity",
                use_container_width=True,
            )
            if severity_conf < 0.55:
                st.caption(
                    "⚠️ Severity confidence is low, especially near moderate cases — consider manual review."
                )

        st.subheader("Summary")
        st.info(build_summary(type_label, severity_label))

st.caption(
    "Note: severity classification (minor/moderate/severe) has lower reliability than damage-type "
    "classification, particularly for the 'moderate' class. See project report for details."
)
