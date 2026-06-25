from __future__ import annotations

import json
from typing import Any

import streamlit as st


Point = tuple[int, int]


DEFAULTS: dict[str, Any] = {
    "include_points": [],
    "exclude_points": [],
    "point_history": [],
    "last_click_signature": None,
    "uploaded_image_key": None,
}


def init_session_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, list) else value


def reset_for_new_image(image_key: str | None) -> None:
    if image_key and st.session_state.uploaded_image_key != image_key:
        st.session_state.include_points = []
        st.session_state.exclude_points = []
        st.session_state.point_history = []
        st.session_state.last_click_signature = None
        st.session_state.uploaded_image_key = image_key


def add_point(kind: str, point: Point) -> bool:
    key = "include_points" if kind == "include" else "exclude_points"
    if point in st.session_state[key]:
        return False
    st.session_state[key].append(point)
    st.session_state.point_history.append((kind, point))
    return True


def remove_nearest(point: Point, radius: int) -> bool:
    candidates: list[tuple[int, str, int]] = []
    px, py = point
    for kind, key in (("include", "include_points"), ("exclude", "exclude_points")):
        for index, (x, y) in enumerate(st.session_state[key]):
            distance_sq = (x - px) ** 2 + (y - py) ** 2
            candidates.append((distance_sq, kind, index))

    if not candidates:
        return False

    distance_sq, kind, index = min(candidates, key=lambda item: item[0])
    if distance_sq > radius**2:
        return False

    key = "include_points" if kind == "include" else "exclude_points"
    removed = st.session_state[key].pop(index)
    st.session_state.point_history.append(("remove", removed))
    return True


def undo_last_point() -> None:
    while st.session_state.point_history:
        kind, point = st.session_state.point_history.pop()
        if kind in {"include", "exclude"}:
            key = "include_points" if kind == "include" else "exclude_points"
            if point in st.session_state[key]:
                st.session_state[key].remove(point)
                return


def clear_points(kind: str | None = None) -> None:
    if kind in {None, "include"}:
        st.session_state.include_points = []
    if kind in {None, "exclude"}:
        st.session_state.exclude_points = []
    st.session_state.point_history = []
    st.session_state.last_click_signature = None


def process_click(click: dict[str, Any] | None, mode: str, remove_radius: int) -> bool:
    if not click or "x" not in click or "y" not in click:
        return False

    point = (int(click["x"]), int(click["y"]))
    signature = (mode, point)
    if st.session_state.last_click_signature == signature:
        return False

    st.session_state.last_click_signature = signature
    if mode == "Add include point":
        return add_point("include", point)
    if mode == "Add exclude point":
        return add_point("exclude", point)
    return remove_nearest(point, remove_radius)


def load_config(raw_json: str) -> tuple[bool, str]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}"

    def points_from(value: Any) -> list[Point]:
        points: list[Point] = []
        for item in value or []:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                points.append((int(item[0]), int(item[1])))
        return points

    st.session_state.include_points = points_from(data.get("include_points", []))
    st.session_state.exclude_points = points_from(data.get("exclude_points", []))
    st.session_state.point_history = []
    st.session_state.last_click_signature = None

    def clamp(value: float, low: float, high: float) -> float:
        return min(max(value, low), high)

    percentile_low = clamp(float(data.get("percentile_low", 5)), 0, 49)
    percentile_high = clamp(float(data.get("percentile_high", 95)), 51, 100)
    if percentile_low >= percentile_high:
        percentile_low, percentile_high = 5.0, 95.0

    settings = {
        "sampling_radius": int(clamp(int(data.get("sampling_radius", 5)), 1, 40)),
        "percentile_low": percentile_low,
        "percentile_high": percentile_high,
    }
    tolerances = data.get("tolerances", {})
    settings.update(
        {
            "h_tolerance": int(tolerances.get("h", 5)),
            "s_tolerance": int(clamp(int(tolerances.get("s", 20)), 0, 255)),
            "v_tolerance": int(clamp(int(tolerances.get("v", 20)), 0, 255)),
        }
    )
    morphology = data.get("morphology", {})
    operation = morphology.get("operation", "open")
    if operation not in {"open", "close", "erode", "dilate"}:
        operation = "open"
    settings.update(
        {
            "morph_enabled": bool(morphology.get("enabled", False)),
            "morph_operation": operation,
            "morph_kernel": int(clamp(int(morphology.get("kernel_size", 3)), 1, 31)),
            "morph_iterations": int(clamp(int(morphology.get("iterations", 1)), 1, 10)),
        }
    )
    settings["h_tolerance"] = int(clamp(int(settings["h_tolerance"]), 0, 90))

    circle_detection = data.get("circle_detection", {})
    circle_source = circle_detection.get("source", "mask")
    if circle_source not in {"mask", "image"}:
        circle_source = "mask"
    settings.update(
        {
            "circle_enabled": bool(circle_detection.get("enabled", False)),
            "circle_source": circle_source,
            "circle_dp": float(clamp(float(circle_detection.get("dp", 1.2)), 1.0, 3.0)),
            "circle_min_dist": int(clamp(int(circle_detection.get("min_dist", 30)), 1, 300)),
            "circle_param1": int(clamp(int(circle_detection.get("param1", 100)), 1, 300)),
            "circle_param2": int(clamp(int(circle_detection.get("param2", 20)), 1, 100)),
            "circle_min_radius": int(clamp(int(circle_detection.get("min_radius", 5)), 1, 300)),
            "circle_max_radius": int(clamp(int(circle_detection.get("max_radius", 120)), 1, 600)),
        }
    )

    for key, value in settings.items():
        st.session_state[key] = value

    return True, "Loaded config points and controls."
