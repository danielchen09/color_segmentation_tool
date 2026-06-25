from __future__ import annotations

import json

import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from segmentation import (
    CircleDetectionSettings,
    MorphologySettings,
    apply_morphology,
    array_to_png_bytes,
    build_config,
    build_hsv_ranges,
    create_mask,
    detect_circles,
    draw_circles,
    draw_points,
    exclude_conflict_stats,
    overlay_image,
    pil_to_rgb_array,
    rgb_to_hsv,
    sample_points_hsv,
    segmented_image,
)
from state import clear_points, init_session_state, load_config, process_click, reset_for_new_image, undo_last_point


st.set_page_config(page_title="HSV Color Segmentation", layout="wide")
init_session_state()

st.title("HSV Color Segmentation")

with st.sidebar:
    st.header("Image")
    uploaded_file = st.file_uploader("Upload PNG/JPG/JPEG", type=["png", "jpg", "jpeg"])

    st.header("Import")
    config_upload = st.file_uploader("Load config JSON", type=["json"], key="config_upload")
    if config_upload is not None:
        config_key = f"{config_upload.name}:{config_upload.size}"
        if st.session_state.get("loaded_config_key") != config_key:
            ok, message = load_config(config_upload.getvalue().decode("utf-8"))
            st.session_state.loaded_config_key = config_key
            if ok:
                st.success(message)
            else:
                st.error(message)

    st.header("Selection")
    mode = st.radio(
        "Click mode",
        ["Add include point", "Add exclude point", "Remove nearest point"],
        key="mode",
    )
    remove_radius = st.slider("Remove radius", 4, 60, 16)
    sampling_radius = st.slider("Sampling radius", 1, 40, 5, key="sampling_radius")

    st.header("HSV bounds")
    percentile_low = st.slider("Lower percentile", 0.0, 49.0, 5.0, 1.0, key="percentile_low")
    percentile_high = st.slider("Upper percentile", 51.0, 100.0, 95.0, 1.0, key="percentile_high")
    h_tolerance = st.slider("H tolerance", 0, 90, 5, key="h_tolerance")
    s_tolerance = st.slider("S tolerance", 0, 255, 20, key="s_tolerance")
    v_tolerance = st.slider("V tolerance", 0, 255, 20, key="v_tolerance")

    st.header("Morphology")
    morph_enabled = st.checkbox("Enable morphology", key="morph_enabled")
    morph_operation = st.selectbox(
        "Operation",
        ["open", "close", "erode", "dilate"],
        key="morph_operation",
    )
    morph_kernel = st.slider("Kernel size", 1, 31, 3, 2, key="morph_kernel")
    morph_iterations = st.slider("Iterations", 1, 10, 1, key="morph_iterations")

    st.header("Circle detection")
    circle_enabled = st.checkbox("Enable circle detection", key="circle_enabled")
    circle_source = st.selectbox("Source", ["mask", "image"], key="circle_source")
    circle_min_radius = st.slider("Min radius", 1, 300, 5, key="circle_min_radius")
    circle_max_radius = st.slider("Max radius", 1, 600, 120, key="circle_max_radius")
    circle_min_dist = st.slider("Min center distance", 1, 300, 30, key="circle_min_dist")
    circle_param1 = st.slider("Canny threshold", 1, 300, 100, key="circle_param1")
    circle_param2 = st.slider("Accumulator threshold", 1, 100, 20, key="circle_param2")
    circle_dp = st.slider("Resolution scale", 1.0, 3.0, 1.2, 0.1, key="circle_dp")

    st.header("Points")
    if st.button("Undo last point", use_container_width=True):
        undo_last_point()
    col_a, col_b = st.columns(2)
    if col_a.button("Clear include", use_container_width=True):
        clear_points("include")
    if col_b.button("Clear exclude", use_container_width=True):
        clear_points("exclude")
    if st.button("Clear all points", use_container_width=True):
        clear_points()


if uploaded_file is None:
    st.info("Upload an image to begin.")
    st.stop()

reset_for_new_image(f"{uploaded_file.name}:{uploaded_file.size}")
rgb_image = pil_to_rgb_array(Image.open(uploaded_file))
hsv_image = rgb_to_hsv(rgb_image)

annotated = draw_points(rgb_image, st.session_state.include_points, st.session_state.exclude_points)
left, right = st.columns([1.15, 0.85])

with left:
    st.subheader("Clickable image")
    click = streamlit_image_coordinates(annotated, key=f"clickable-{st.session_state.uploaded_image_key}")
    if process_click(click, mode, remove_radius):
        st.rerun()

with right:
    st.subheader("Selected points")
    include_rows = [{"type": "include", "x": x, "y": y} for x, y in st.session_state.include_points]
    exclude_rows = [{"type": "exclude", "x": x, "y": y} for x, y in st.session_state.exclude_points]
    st.dataframe(include_rows + exclude_rows, hide_index=True, use_container_width=True)

include_samples = sample_points_hsv(hsv_image, st.session_state.include_points, sampling_radius)
ranges = build_hsv_ranges(
    include_samples,
    percentile_low,
    percentile_high,
    h_tolerance,
    s_tolerance,
    v_tolerance,
)

morphology = MorphologySettings(
    enabled=morph_enabled,
    operation=morph_operation,
    kernel_size=morph_kernel,
    iterations=morph_iterations,
)
raw_mask = create_mask(hsv_image, ranges)
mask = apply_morphology(raw_mask, morphology)
segmented = segmented_image(rgb_image, mask)
overlay = overlay_image(rgb_image, mask)
circle_detection = CircleDetectionSettings(
    enabled=circle_enabled,
    source=circle_source,
    dp=circle_dp,
    min_dist=circle_min_dist,
    param1=circle_param1,
    param2=circle_param2,
    min_radius=min(circle_min_radius, circle_max_radius),
    max_radius=max(circle_min_radius, circle_max_radius),
)
circles = detect_circles(rgb_image, mask, circle_detection)
circle_overlay = draw_circles(overlay, circles)

tolerances = {"h": h_tolerance, "s": s_tolerance, "v": v_tolerance}
config = build_config(
    ranges=ranges,
    sampling_radius=sampling_radius,
    percentile_low=percentile_low,
    percentile_high=percentile_high,
    tolerances=tolerances,
    morphology=morphology,
    circle_detection=circle_detection,
    include_points=st.session_state.include_points,
    exclude_points=st.session_state.exclude_points,
)
config_json = json.dumps(config.to_dict(), indent=2)

if not st.session_state.include_points:
    st.warning("Add at least one include point to generate a mask.")

stats = exclude_conflict_stats(mask, st.session_state.exclude_points, sampling_radius)
if stats["total"]:
    percent = stats["fraction"] * 100
    st.metric("Exclude samples inside mask", f"{percent:.1f}%", f"{stats['included']} / {stats['total']} pixels")
    if stats["included"]:
        st.warning("Some exclude samples are included by the current HSV range. Tighten tolerances or add different include samples.")

st.subheader("Results")
mask_col, segmented_col, overlay_col, circles_col = st.columns(4)
mask_col.image(mask, caption="Binary mask", clamp=True, use_container_width=True)
segmented_col.image(segmented, caption="Segmented result", use_container_width=True)
overlay_col.image(overlay, caption="Overlay result", use_container_width=True)
circles_col.image(circle_overlay, caption="Circle detection", use_container_width=True)

if circle_detection.enabled:
    st.subheader("Detected circles")
    if circles:
        st.dataframe([circle.to_dict() for circle in circles], hide_index=True, use_container_width=True)
    else:
        st.info("No circles detected with the current settings.")

download_col_a, download_col_b, download_col_c, download_col_d = st.columns(4)
download_col_a.download_button(
    "Download mask PNG",
    array_to_png_bytes(mask),
    "mask.png",
    "image/png",
    use_container_width=True,
)
download_col_b.download_button(
    "Download segmented PNG",
    array_to_png_bytes(segmented),
    "segmented.png",
    "image/png",
    use_container_width=True,
)
download_col_c.download_button(
    "Download overlay PNG",
    array_to_png_bytes(overlay),
    "overlay.png",
    "image/png",
    use_container_width=True,
)
download_col_d.download_button(
    "Download circles PNG",
    array_to_png_bytes(circle_overlay),
    "circles.png",
    "image/png",
    use_container_width=True,
)

st.subheader("Current HSV config")
st.download_button(
    "Download config JSON",
    config_json,
    "hsv_config.json",
    "application/json",
)
st.code(config_json, language="json")
