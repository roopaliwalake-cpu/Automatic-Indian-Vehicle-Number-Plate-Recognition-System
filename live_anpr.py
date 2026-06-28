
import os
import re
import cv2
import numpy as np

from plate_utils import (
    clean_plate_text,
    find_indian_plate_candidates,
    is_valid_indian_plate,
    normalize_indian_plate
)

YOLO_MODEL_PATH = "runs/detect/train2/weights/best.pt"

_plate_model = None
_plate_model_loaded = False
_ocr_reader = None

NOISE_WORDS = {
    "IND",
    "INDIA",
    "ARTS",
    "PRINT",
    "PRINTS",
    "NPRINTS",
    "ARTSNPRINTS",
}


# ---------------- LOAD YOLO ----------------

def _load_plate_model():

    global _plate_model
    global _plate_model_loaded

    if _plate_model_loaded:
        return _plate_model

    _plate_model_loaded = True

    if not os.path.exists(YOLO_MODEL_PATH):

        print("YOLO model not found")

        return None

    try:

        from ultralytics import YOLO

        _plate_model = YOLO(YOLO_MODEL_PATH)

        return _plate_model

    except Exception as exc:

        print("YOLO load failed:", exc)

        return None


# ---------------- LOAD OCR ----------------

def _load_ocr_reader():

    global _ocr_reader

    if _ocr_reader is not None:
        return _ocr_reader

    try:

        import easyocr

        _ocr_reader = easyocr.Reader(
            ['en'],
            gpu=False
        )

        return _ocr_reader

    except Exception as exc:

        print("EasyOCR load failed:", exc)

        return None


# ---------------- EXPAND BOX ----------------

def _expand_box(box, frame_shape):

    x1, y1, x2, y2 = map(int, box)

    height, width = frame_shape[:2]

    box_width = x2 - x1
    box_height = y2 - y1

    pad_left = max(12, int(box_width * 0.20))
    pad_right = max(18, int(box_width * 0.35))
    pad_y = max(8, int(box_height * 0.28))

    return (

        max(0, x1 - pad_left),

        max(0, y1 - pad_y),

        min(width, x2 + pad_right),

        min(height, y2 + pad_y),
    )


# ---------------- YOLO CROPS ----------------

def _yolo_plate_crops(frame):

    model = _load_plate_model()

    if model is None:
        return []

    crops = []

    try:

        results = model(
            frame,
            conf=0.25,
            verbose=False
        )

        for result in results:

            boxes = result.boxes.xyxy.cpu().numpy()

            for box in boxes:

                x1, y1, x2, y2 = _expand_box(
                    box,
                    frame.shape
                )

                crop = frame[y1:y2, x1:x2]

                if crop.size:
                    crops.append(crop)

    except Exception as exc:

        print("YOLO detection failed:", exc)

    return crops


# ---------------- OPENCV CROPS ----------------

def _opencv_plate_crops(frame):

    if frame is None or frame.size == 0:
        return []

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(gray, 40, 180)

    contours, _ = cv2.findContours(
        edged,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    crops = []

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue

        aspect = w / float(h)
        area_ratio = (w * h) / float(width * height)

        if aspect < 2.0 or aspect > 8.5:
            continue

        if area_ratio < 0.015 or area_ratio > 0.70:
            continue

        pad_x = max(10, int(w * 0.08))
        pad_y = max(6, int(h * 0.18))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)
        crop = frame[y1:y2, x1:x2]

        if crop.size:
            crops.append(crop)

    return crops


# ---------------- OCR VARIANTS ----------------

def _ocr_variants(crop):

    if crop is None or crop.size == 0:
        return []

    crop = cv2.copyMakeBorder(
        crop,
        12,
        12,
        18,
        24,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    enlarged = cv2.resize(
        crop,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.bilateralFilter(
        gray,
        13,
        15,
        15
    )

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    inverted = cv2.bitwise_not(thresh)

    return [
        enlarged,
        enhanced,
        thresh,
        inverted
    ]


# ---------------- EASYOCR ----------------

def _read_text_with_easyocr(image):

    reader = _load_ocr_reader()

    if reader is None:
        return []

    try:

        results = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            decoder="beamsearch",
            beamWidth=5,
            text_threshold=0.35,
            low_text=0.20,
            link_threshold=0.20,
            width_ths=0.90,
            mag_ratio=2.0
        )

        return [
            (box, text, float(confidence))
            for box, text, confidence in results
        ]

    except Exception as exc:

        print("OCR failed:", exc)

        return []


# ---------------- OCR PROCESSING ----------------

def _box_bounds(box):

    xs = [point[0] for point in box]
    ys = [point[1] for point in box]

    return min(xs), min(ys), max(xs), max(ys)


def _clean_ocr_token(text):

    cleaned = re.sub(
        r'[^A-Z0-9]',
        '',
        str(text or '').upper()
    )

    if cleaned in NOISE_WORDS:
        return ""

    if len(cleaned) > 14:
        return ""

    return cleaned


def _plate_candidate_score(raw_text, confidence):

    cleaned = clean_plate_text(raw_text)

    if len(cleaned) < 8:
        return "", -1.0

    if len(cleaned) > 11:
        if len(cleaned) > 24:
            return "", -1.0

        candidates = find_indian_plate_candidates(
            cleaned,
            require_four_digit_number=True
        )

        if not candidates:
            return "", -1.0

        normalized = candidates[0]
        extra_penalty = (len(cleaned) - len(normalized)) * 0.20

        return normalized, confidence - extra_penalty

    standard_shape = re.fullmatch(
        r"[A-Z]{2}[0-9A-Z]{1,2}[A-Z0-9]{1,3}[0-9A-Z]{3,4}",
        cleaned
    )
    bh_shape = re.fullmatch(
        r"[0-9A-Z]{2}BH[0-9A-Z]{4}[A-Z0-9]{1,2}",
        cleaned
    )

    if not standard_shape and not bh_shape:
        return "", -1.0

    normalized = normalize_indian_plate(
        cleaned,
        require_four_digit_number=True
    )

    if not normalized:
        candidates = find_indian_plate_candidates(
            cleaned,
            require_four_digit_number=True
        )
        normalized = candidates[0] if candidates else ""

    if not normalized:
        return "", -1.0

    exact_bonus = 4.0 if cleaned == normalized else 0.0
    valid_bonus = 3.0 if is_valid_indian_plate(cleaned, True) else 0.0
    correction_penalty = abs(len(cleaned) - len(normalized)) * 0.5
    correction_penalty += sum(
        1 for raw_char, fixed_char in zip(cleaned, normalized)
        if raw_char != fixed_char
    ) * 0.25

    score = confidence + exact_bonus + valid_bonus - correction_penalty

    return normalized, score


def _ocr_text_candidates(results):

    tokens = []

    for box, text, confidence in results:
        cleaned = _clean_ocr_token(text)
        if not cleaned:
            continue

        if len(cleaned) < 2 and not cleaned.isdigit():
            continue

        x1, y1, x2, y2 = _box_bounds(box)
        tokens.append({
            "text": cleaned,
            "confidence": confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "height": max(1.0, y2 - y1),
        })

    if not tokens:
        return []

    tokens.sort(key=lambda item: item["cy"])
    lines = []

    for token in tokens:
        matched = None

        for line in lines:
            line_height = max(
                item["height"] for item in line
            )
            line_center = sum(item["cy"] for item in line) / len(line)

            if abs(token["cy"] - line_center) <= line_height * 0.65:
                matched = line
                break

        if matched is None:
            lines.append([token])
        else:
            matched.append(token)

    for line in lines:
        line.sort(key=lambda item: item["x1"])

    candidates = []

    for line in lines:
        text = "".join(item["text"] for item in line)
        confidence = sum(item["confidence"] for item in line) / len(line)
        candidates.append((text, confidence))

    sorted_lines = sorted(
        lines,
        key=lambda line: sum(item["cy"] for item in line) / len(line)
    )

    for index, first in enumerate(sorted_lines):
        for second in sorted_lines[index + 1:]:
            first_text = "".join(item["text"] for item in first)
            second_text = "".join(item["text"] for item in second)
            joined = first_text + second_text

            if len(joined) < 8 or len(joined) > 11:
                continue

            first_min_x = min(item["x1"] for item in first)
            first_max_x = max(item["x2"] for item in first)
            second_min_x = min(item["x1"] for item in second)
            second_max_x = max(item["x2"] for item in second)
            overlap = min(first_max_x, second_max_x) - max(first_min_x, second_min_x)

            first_center_y = sum(item["cy"] for item in first) / len(first)
            second_center_y = sum(item["cy"] for item in second) / len(second)
            max_height = max(item["height"] for item in first + second)
            vertical_gap = abs(second_center_y - first_center_y)

            if overlap <= 0 and vertical_gap > max_height * 5.0:
                continue

            all_items = first + second
            confidence = sum(item["confidence"] for item in all_items) / len(all_items)
            candidates.append((joined, confidence))

    for index in range(len(sorted_lines) - 1):
        first = sorted_lines[index]
        second = sorted_lines[index + 1]
        first_text = "".join(item["text"] for item in first)
        second_text = "".join(item["text"] for item in second)
        joined = first_text + second_text

        first_min_x = min(item["x1"] for item in first)
        first_max_x = max(item["x2"] for item in first)
        second_min_x = min(item["x1"] for item in second)
        second_max_x = max(item["x2"] for item in second)
        overlap = min(first_max_x, second_max_x) - max(first_min_x, second_min_x)

        if overlap > 0 or 8 <= len(joined) <= 11:
            all_items = first + second
            confidence = sum(item["confidence"] for item in all_items) / len(all_items)
            candidates.append((joined, confidence))

    for token in tokens:
        candidates.append((token["text"], token["confidence"]))

    compact_tokens = [
        token for token in tokens
        if re.search(r"[A-Z0-9]", token["text"])
    ]

    for first in compact_tokens:
        for second in compact_tokens:
            if first is second:
                continue

            if second["cy"] <= first["cy"]:
                continue

            top_text = first["text"]
            bottom_text = second["text"]

            if not re.fullmatch(r"[A-Z]{2}[0-9A-Z]{1,2}[A-Z0-9]{1,3}", top_text):
                continue

            if not re.fullmatch(r"[0-9A-Z]{3,4}", bottom_text):
                continue

            horizontal_overlap = (
                min(first["x2"], second["x2"])
                - max(first["x1"], second["x1"])
            )
            center_distance = abs(first["cx"] - second["cx"])
            max_width = max(first["x2"] - first["x1"], second["x2"] - second["x1"])

            if horizontal_overlap <= 0 and center_distance > max_width * 0.75:
                continue

            joined = top_text + bottom_text
            confidence = (first["confidence"] + second["confidence"]) / 2.0
            candidates.append((joined, confidence + 0.5))

    return candidates


def process_ocr_with_score(crop):

    best_plate = ""

    best_score = -1.0

    for variant in _ocr_variants(crop):

        results = _read_text_with_easyocr(variant)

        for raw_text, confidence in _ocr_text_candidates(results):

            normalized, score = _plate_candidate_score(raw_text, confidence)

            print("OCR:", raw_text, confidence, "=>", normalized, score)

            if score > best_score:

                best_plate = normalized

                best_score = score

    return best_plate, best_score




# ---------------- SIMPLE OCR ----------------

def process_ocr(crop):

    return process_ocr_with_score(crop)[0]


# ---------------- MAIN FUNCTION ----------------


def recognize_plate_from_frame(frame):

    if frame is None or frame.size == 0:
        return ""

    best_plate = ""
    best_score = -1.0

    crops = _yolo_plate_crops(frame)
    crops.extend(_opencv_plate_crops(frame))
    crops.append(frame)

    for crop in crops:
        plate, score = process_ocr_with_score(crop)

        if score > best_score:
            best_plate = plate
            best_score = score

    print("FINAL PLATE:", best_plate)

    return best_plate
