from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image


Point = tuple[int, int]

HUE_MAX = 179
SAT_VAL_MAX = 255


@dataclass(frozen=True)
class MorphologySettings:
    enabled: bool = False
    operation: str = "open"
    kernel_size: int = 3
    iterations: int = 1


@dataclass(frozen=True)
class CircleDetectionSettings:
    enabled: bool = False
    source: str = "mask"
    dp: float = 1.2
    min_dist: int = 30
    param1: int = 100
    param2: int = 20
    min_radius: int = 5
    max_radius: int = 120


@dataclass(frozen=True)
class DetectedCircle:
    x: int
    y: int
    radius: int

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "radius": self.radius}


@dataclass(frozen=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def to_dict(self) -> dict[str, list[int]]:
        return {"lower": list(self.lower), "upper": list(self.upper)}


@dataclass(frozen=True)
class SegmentationConfig:
    color_space: str
    opencv_hue_range: list[int]
    ranges: list[HSVRange]
    sampling_radius: int
    percentile_low: float
    percentile_high: float
    tolerances: dict[str, int]
    morphology: MorphologySettings
    circle_detection: CircleDetectionSettings
    include_points: list[Point]
    exclude_points: list[Point]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ranges"] = [hsv_range.to_dict() for hsv_range in self.ranges]
        data["include_points"] = [list(point) for point in self.include_points]
        data["exclude_points"] = [list(point) for point in self.exclude_points]
        return data


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def rgb_to_hsv(rgb_image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)


def sample_patch(image: np.ndarray, point: Point, radius: int, circular: bool = True) -> np.ndarray:
    x, y = point
    height, width = image.shape[:2]
    x_min = max(0, x - radius)
    x_max = min(width - 1, x + radius)
    y_min = max(0, y - radius)
    y_max = min(height - 1, y + radius)

    if x_min > x_max or y_min > y_max:
        return np.empty((0, image.shape[2]), dtype=image.dtype)

    patch = image[y_min : y_max + 1, x_min : x_max + 1]
    if not circular:
        return patch.reshape(-1, image.shape[2])

    yy, xx = np.ogrid[y_min : y_max + 1, x_min : x_max + 1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return patch[mask]


def sample_points_hsv(hsv_image: np.ndarray, points: Iterable[Point], radius: int) -> np.ndarray:
    samples = [sample_patch(hsv_image, point, radius) for point in points]
    samples = [sample for sample in samples if sample.size > 0]
    if not samples:
        return np.empty((0, 3), dtype=np.uint8)
    return np.concatenate(samples, axis=0)


def _clip_int(value: float, low: int, high: int) -> int:
    return int(np.clip(round(value), low, high))


def _minimal_hue_interval(hues: np.ndarray) -> tuple[int, int]:
    """Return the smallest circular interval containing hues on OpenCV's 0..179 wheel."""
    unique_hues = np.unique(hues.astype(np.int16))
    if unique_hues.size == 0:
        raise ValueError("Cannot create a hue interval without hue samples.")
    if unique_hues.size == 1:
        hue = int(unique_hues[0])
        return hue, hue

    sorted_hues = np.sort(unique_hues)
    linear_gaps = sorted_hues[1:] - sorted_hues[:-1]
    circular_gap = sorted_hues[0] + (HUE_MAX + 1) - sorted_hues[-1]
    gaps = np.append(linear_gaps, circular_gap)
    largest_gap_index = int(np.argmax(gaps))

    # The minimal containing arc is everything after the largest gap through everything before it.
    start_index = (largest_gap_index + 1) % sorted_hues.size
    end_index = largest_gap_index
    return int(sorted_hues[start_index]), int(sorted_hues[end_index])


def _trim_hues_by_percentile(hues: np.ndarray, low_percentile: float, high_percentile: float) -> tuple[int, int]:
    start, end = _minimal_hue_interval(hues)

    # Unwrap wrapped intervals so percentiles operate along the selected circular arc, not across 0.
    unwrapped = hues.astype(np.int16)
    if start > end:
        unwrapped = np.where(unwrapped < start, unwrapped + HUE_MAX + 1, unwrapped)

    low = np.percentile(unwrapped, low_percentile)
    high = np.percentile(unwrapped, high_percentile)
    return int(round(low)) % (HUE_MAX + 1), int(round(high)) % (HUE_MAX + 1)


def _hue_ranges_with_tolerance(start: int, end: int, tolerance: int) -> list[tuple[int, int]]:
    span = (end - start) % (HUE_MAX + 1)
    if span + (2 * tolerance) >= HUE_MAX:
        return [(0, HUE_MAX)]

    expanded_start = (start - tolerance) % (HUE_MAX + 1)
    expanded_end = (end + tolerance) % (HUE_MAX + 1)
    if expanded_start <= expanded_end:
        return [(expanded_start, expanded_end)]
    return [(0, expanded_end), (expanded_start, HUE_MAX)]


def build_hsv_ranges(
    include_samples_hsv: np.ndarray,
    percentile_low: float,
    percentile_high: float,
    h_tolerance: int,
    s_tolerance: int,
    v_tolerance: int,
) -> list[HSVRange]:
    if include_samples_hsv.size == 0:
        return []

    hues = include_samples_hsv[:, 0]
    hue_start, hue_end = _trim_hues_by_percentile(hues, percentile_low, percentile_high)
    hue_ranges = _hue_ranges_with_tolerance(hue_start, hue_end, h_tolerance)

    s_low = _clip_int(np.percentile(include_samples_hsv[:, 1], percentile_low) - s_tolerance, 0, SAT_VAL_MAX)
    s_high = _clip_int(np.percentile(include_samples_hsv[:, 1], percentile_high) + s_tolerance, 0, SAT_VAL_MAX)
    v_low = _clip_int(np.percentile(include_samples_hsv[:, 2], percentile_low) - v_tolerance, 0, SAT_VAL_MAX)
    v_high = _clip_int(np.percentile(include_samples_hsv[:, 2], percentile_high) + v_tolerance, 0, SAT_VAL_MAX)

    return [
        HSVRange(lower=(h_low, s_low, v_low), upper=(h_high, s_high, v_high))
        for h_low, h_high in hue_ranges
    ]


def create_mask(hsv_image: np.ndarray, ranges: list[HSVRange]) -> np.ndarray:
    if not ranges:
        return np.zeros(hsv_image.shape[:2], dtype=np.uint8)

    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for hsv_range in ranges:
        lower = np.array(hsv_range.lower, dtype=np.uint8)
        upper = np.array(hsv_range.upper, dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_image, lower, upper))
    return mask


def apply_morphology(mask: np.ndarray, settings: MorphologySettings) -> np.ndarray:
    if not settings.enabled:
        return mask

    kernel_size = max(1, settings.kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    operation = settings.operation
    if operation == "open":
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=settings.iterations)
    if operation == "close":
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=settings.iterations)
    if operation == "erode":
        return cv2.erode(mask, kernel, iterations=settings.iterations)
    if operation == "dilate":
        return cv2.dilate(mask, kernel, iterations=settings.iterations)
    return mask


def segmented_image(rgb_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.zeros_like(rgb_image)
    result[mask > 0] = rgb_image[mask > 0]
    return result


def overlay_image(rgb_image: np.ndarray, mask: np.ndarray, outside_dim: float = 0.25) -> np.ndarray:
    dimmed = (rgb_image.astype(np.float32) * outside_dim).astype(np.uint8)
    return np.where(mask[..., None] > 0, rgb_image, dimmed)


def draw_points(rgb_image: np.ndarray, include_points: list[Point], exclude_points: list[Point]) -> np.ndarray:
    annotated = rgb_image.copy()
    for point in include_points:
        cv2.circle(annotated, point, 6, (0, 220, 0), 2)
        cv2.circle(annotated, point, 2, (0, 220, 0), -1)
    for point in exclude_points:
        cv2.circle(annotated, point, 6, (230, 30, 30), 2)
        cv2.circle(annotated, point, 2, (230, 30, 30), -1)
    return annotated


def detect_circles(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    settings: CircleDetectionSettings,
) -> list[DetectedCircle]:
    if not settings.enabled:
        return []

    if settings.source == "image":
        source = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    else:
        source = mask

    blurred = cv2.medianBlur(source, 5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=settings.dp,
        minDist=settings.min_dist,
        param1=settings.param1,
        param2=settings.param2,
        minRadius=settings.min_radius,
        maxRadius=settings.max_radius,
    )
    if circles is None:
        return []

    rounded = np.round(circles[0]).astype(int)
    return [DetectedCircle(x=int(x), y=int(y), radius=int(radius)) for x, y, radius in rounded]


def draw_circles(rgb_image: np.ndarray, circles: list[DetectedCircle]) -> np.ndarray:
    annotated = rgb_image.copy()
    for circle in circles:
        center = (circle.x, circle.y)
        cv2.circle(annotated, center, circle.radius, (0, 220, 255), 2)
        cv2.circle(annotated, center, 3, (0, 220, 255), -1)
    return annotated


def exclude_conflict_stats(mask: np.ndarray, exclude_points: list[Point], radius: int) -> dict[str, float | int]:
    if not exclude_points:
        return {"total": 0, "included": 0, "fraction": 0.0}

    samples = [sample_patch(mask[..., None], point, radius)[:, 0] for point in exclude_points]
    samples = [sample for sample in samples if sample.size > 0]
    if not samples:
        return {"total": 0, "included": 0, "fraction": 0.0}

    values = np.concatenate(samples)
    total = int(values.size)
    included = int(np.count_nonzero(values))
    return {"total": total, "included": included, "fraction": included / total if total else 0.0}


def array_to_png_bytes(array: np.ndarray) -> bytes:
    if array.ndim == 2:
        image = Image.fromarray(array)
    else:
        image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_config(
    ranges: list[HSVRange],
    sampling_radius: int,
    percentile_low: float,
    percentile_high: float,
    tolerances: dict[str, int],
    morphology: MorphologySettings,
    circle_detection: CircleDetectionSettings,
    include_points: list[Point],
    exclude_points: list[Point],
) -> SegmentationConfig:
    return SegmentationConfig(
        color_space="HSV",
        opencv_hue_range=[0, HUE_MAX],
        ranges=ranges,
        sampling_radius=sampling_radius,
        percentile_low=percentile_low,
        percentile_high=percentile_high,
        tolerances=tolerances,
        morphology=morphology,
        circle_detection=circle_detection,
        include_points=include_points,
        exclude_points=exclude_points,
    )
