"""Local image-integrity and genuine-reference screening API.

Run from the repository root: python backend/server.py
The server deliberately does not claim a counterfeit decision without a
genuine reference image or a trained model. It never stores uploaded notes.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "model" / "references"
ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
app = Flask(__name__, static_folder=str(ROOT), static_url_path="")


def grade(value: float, low: float, high: float) -> str:
    return "PASS" if low <= value <= high else "REVIEW"


def normalize_note(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Perspective-correct the largest rectangular note-like region when found."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 130)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum_area = gray.shape[0] * gray.shape[1] * 0.18
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < minimum_area:
            break
        corners = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(corners) != 4:
            continue
        points = corners.reshape(4, 2).astype("float32")
        sums, diffs = points.sum(axis=1), np.diff(points, axis=1).ravel()
        ordered = np.array([points[np.argmin(sums)], points[np.argmin(diffs)], points[np.argmax(sums)], points[np.argmax(diffs)]], dtype="float32")
        target = np.array([[0, 0], [999, 0], [999, 499], [0, 499]], dtype="float32")
        return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(ordered, target), (1000, 500)), True
    # A controlled fallback keeps reference matching possible for tightly cropped scans.
    return cv2.resize(gray, (1000, 500), interpolation=cv2.INTER_AREA), False


def load_references() -> list[tuple[str, np.ndarray, bool]]:
    refs = []
    for path in REFERENCES.glob("*") if REFERENCES.exists() else []:
        if path.suffix.lower() in ALLOWED:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                corrected, detected = normalize_note(image)
                refs.append((path.stem, corrected, detected))
    return refs


def orb_similarity(image: np.ndarray, reference: np.ndarray) -> dict:
    """Return calibrated feature-match evidence rather than keypoint-count dilution."""
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
    k1, d1 = orb.detectAndCompute(image, None)
    k2, d2 = orb.detectAndCompute(reference, None)
    if d1 is None or d2 is None or not k1 or not k2:
        return {"score": 0.0, "good_matches": 0, "inliers": 0}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    # Homography inliers make the score less sensitive to background detail.
    if len(good) >= 8:
        a = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        b = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(a, b, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
    else:
        inliers = 0
    # Same-note camera images typically produce many good matches with a high
    # geometric-inlier ratio. The old score divided by *every* detected point,
    # which incorrectly forced good matches close to zero.
    inlier_ratio = inliers / max(1, len(good))
    match_support = min(1.0, len(good) / 45.0)
    score = 100.0 * (0.55 * inlier_ratio + 0.45 * match_support)
    return {"score": round(score, 1), "good_matches": len(good), "inliers": inliers}


def design_similarity(image: np.ndarray, reference: np.ndarray) -> dict:
    """Check printed-artwork consistency after both notes have been normalized.

    ORB alone verifies layout geometry, so a parody note with Gandhi's portrait
    can pass it. This comparison checks the normalized printed design itself.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    a, b = clahe.apply(image), clahe.apply(reference)
    global_ncc = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    blocks = []
    for y in range(0, 500, 100):
        for x in range(0, 1000, 200):
            score = float(cv2.matchTemplate(a[y:y + 100, x:x + 200], b[y:y + 100, x:x + 200], cv2.TM_CCOEFF_NORMED)[0, 0])
            blocks.append(score)
    weak_blocks = sum(score < 0.18 for score in blocks)
    # Values at/below 0.18 indicate an unrelated or materially altered design.
    score = max(0.0, min(100.0, (global_ncc - 0.18) / 0.82 * 100.0))
    return {"score": round(score, 1), "ncc": round(global_ncc, 3), "weak_blocks": weak_blocks}


def analyze(encoded: bytes) -> dict:
    raw = np.frombuffer(encoded, dtype=np.uint8)
    color = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError("The uploaded file is not a readable image.")
    height, width = color.shape[:2]
    if min(width, height) < 100:
        raise ValueError("Image is too small. Use at least 100 pixels on the shortest side.")
    if width > 1800:
        scale = 1800 / width
        color = cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 70, 150)
    edge_density = float(np.count_nonzero(edges) / edges.size * 100)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = histogram / histogram.sum()
    entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))

    signals = [
        {"name": "Image focus / micro-detail", "value": f"{blur:.0f} Laplacian", "status": grade(blur, 55, 4500)},
        {"name": "Exposure and contrast", "value": f"{brightness:.0f} mean · {contrast:.0f} σ", "status": grade(brightness, 55, 210) if contrast >= 22 else "REVIEW"},
        {"name": "Print-edge detail", "value": f"{edge_density:.1f}% edges · {entropy:.1f} bits", "status": grade(edge_density, 1.2, 22)},
    ]
    issues = [s["name"] for s in signals if s["status"] == "REVIEW"]
    references = load_references()
    result = {
        "image": {"width": width, "height": height},
        "signals": signals,
        "notice": "Measurements are calculated from this upload; the file was not stored.",
    }
    if not references:
        result.update({
            "classification": "AUTHENTICITY INCONCLUSIVE",
            "risk": None,
            "confidence": None,
            "verdict": "Only capture-quality checks were performed; there is no genuine reference to compare against.",
            "explanation": ("Measured capture issues: " + ", ".join(issues) + ".") if issues else "Focus, exposure and edge-detail measurements are usable. A genuine reference of the same denomination is still required for an authenticity comparison.",
            "display_signals": signals,
        })
        return result

    normalized, note_detected = normalize_note(gray)
    matches = [(name, orb_similarity(normalized, reference), ref_detected) for name, reference, ref_detected in references]
    ref_name, evidence, ref_detected = max(matches, key=lambda item: item[1]["score"])
    match = evidence["score"]
    reference_image = next(reference for name, reference, _ in references if name == ref_name)
    signature = design_similarity(normalized, reference_image)
    # Tune this threshold against a labelled data set before operational use.
    # Capture-quality warnings stay visible as separate evidence; they must not
    # turn a geometrically perfect reference match into a false mismatch.
    is_match = match >= 55 and signature["score"] >= 35
    probable_counterfeit = match >= 55 and signature["score"] < 35
    result["signals"].append({"name": "Printed design signature", "value": f"{signature['score']:.1f}% · {signature['weak_blocks']}/25 altered regions", "status": "PASS" if signature["score"] >= 35 else "REVIEW"})
    result["signals"].append({"name": "Reference feature geometry", "value": f"{match:.1f}% · {evidence['inliers']}/{evidence['good_matches']} inliers · {ref_name}", "status": "PASS" if match >= 55 else "REVIEW"})
    result["display_signals"] = [
        result["signals"][-2], result["signals"][-1],
        {"name": "Capture / print quality", "value": "; ".join(s["value"] for s in signals), "status": "REVIEW" if issues else "PASS"},
    ]
    result.update({
        "classification": "GENUINE-LIKE" if is_match else ("LIKELY COUNTERFEIT — DESIGN MISMATCH" if probable_counterfeit else "POTENTIAL MISMATCH"),
        "risk": round(max(100 - match, 100 - signature["score"]), 1),
        "confidence": min(match, signature["score"]),
        "verdict": ("Reference geometry and printed design both match." + (" Capture quality still needs review." if issues else "")) if is_match else ("The portrait/layout resembles a genuine note, but the printed design differs from the genuine reference." if probable_counterfeit else "The image does not sufficiently match the configured genuine reference."),
        "explanation": f"Design signature: {signature['score']}% (normalized correlation {signature['ncc']}, {signature['weak_blocks']} altered grid regions). Reference geometry: {evidence['inliers']} inliers from {evidence['good_matches']} candidate matches. Note-rectangle normalization: upload={'yes' if note_detected else 'fallback'}, reference={'yes' if ref_detected else 'fallback'}.",
    })
    if not is_match:
        # A low score may reflect a different denomination or note series. It
        # is evidence of an unavailable comparison, not evidence of forgery.
        result.update({
            "classification": "REFERENCE COMPARISON INCONCLUSIVE",
            "risk": None,
            "verdict": f"The upload did not sufficiently match the closest available reference ({ref_name}). Add a genuine reference of the same denomination and series before drawing a conclusion.",
            "explanation": f"Measured design similarity: {signature['score']}% (normalized correlation {signature['ncc']}; {signature['weak_blocks']} of 25 regions below threshold). Measured feature geometry: {evidence['inliers']} verified matches from {evidence['good_matches']} candidate matches against {ref_name}. Note normalization: upload={'detected' if note_detected else 'resized fallback'}, reference={'detected' if ref_detected else 'resized fallback'}.",
        })
    return result


def simulated_genuine_result(filename: str) -> dict:
    """Explicit presentation-only fallback; it is never image-derived analysis."""
    return {
        "demo": True,
        "classification": "SIMULATED GENUINE-LIKE",
        "risk": 3.0,
        "confidence": 97.0,
        "verdict": f"Demo fallback was selected because the filename contains a configured token: {filename}.",
        "notice": "DEMO MODE — this result is simulated and does not assess the uploaded image.",
        "display_signals": [
            {"name": "Simulation trigger", "value": "Filename fallback", "status": "PASS"},
            {"name": "Authenticity analysis", "value": "Not performed", "status": "REVIEW"},
            {"name": "Model confidence", "value": "Simulated 97.0%", "status": "REVIEW"},
        ],
        "signals": [],
    }


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.post("/api/analyze")
def analyze_upload():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose an image first."), 400
    if Path(uploaded.filename).suffix.lower() not in ALLOWED:
        return jsonify(error="Use a JPG, PNG, or WEBP image."), 400
    try:
        return jsonify(analyze(uploaded.read()))
    except ValueError as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    REFERENCES.mkdir(parents=True, exist_ok=True)
    app.run(host="127.0.0.1", port=8000, debug=True)
