"""
3D Face Scanning & Recognition (Python)
--------------------------------------

This single-file project uses your webcam + MediaPipe Face Mesh to build a *3D landmark* template (468 points with x,y,z) for each person and then recognizes faces by aligning and comparing those 3D meshes.

Hardware: any webcam. No depth camera required. (Depth cameras like RealSense can be added later.)

Install (Python 3.9+ recommended):
    pip install opencv-python mediapipe numpy scipy

Run:
    python face3d_recognizer.py --mode enroll --name Alice
    python face3d_recognizer.py --mode recognize

Data will be stored in ./templates/<name>.npy

Notes:
- Uses Kabsch alignment (rigid Procrustes) to compare 3D shapes robustly.
- Threshold defaults to 0.012; adjust with --thresh if needed.
- Optional simple liveness (blink) gate: --liveness 1
"""

import argparse
import os
import time
import glob
from typing import Optional, Tuple, Dict

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

try:
    import mediapipe as mp
except Exception as e:
    raise SystemExit("MediaPipe is required. Install with: pip install mediapipe")

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
os.makedirs(TEMPLATE_DIR, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh

# ---- Face landmark indices for blink (from MediaPipe Face Mesh topology) ----
# Using refined landmarks; these indices approximate eyelid contours
LEFT_EYE_LIDS = [159, 145, 153, 154, 155, 133, 173, 157, 158, 160, 161, 246]
RIGHT_EYE_LIDS = [386, 374, 380, 381, 382, 362, 398, 384, 385, 387, 388, 466]


def eye_aspect_ratio(landmarks: np.ndarray, eye_idx) -> float:
    """Simple eye aspect ratio proxy using vertical vs horizontal spread.
    landmarks: (468,3) normalized in image coords [0..1].
    """
    pts = landmarks[eye_idx, :2]
    # horizontal distance between far corners
    # choose min/max x among the set
    x_span = pts[:, 0].max() - pts[:, 0].min()
    # vertical span
    y_span = pts[:, 1].max() - pts[:, 1].min()
    if x_span <= 1e-6:
        return 0.0
    return y_span / x_span


def detect_blink(landmarks: np.ndarray, prev_state: Dict[str, bool], thresh_closed=0.18) -> Tuple[Dict[str, bool], bool]:
    """Detects a blink event (transition open->closed->open) using a simple EAR threshold.
    Returns updated state and whether a blink was detected this frame.
    """
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_LIDS)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_LIDS)
    ear = (left_ear + right_ear) / 2.0

    currently_closed = ear < thresh_closed
    was_closed = prev_state.get("closed", False)
    blink_event = was_closed and not currently_closed
    prev_state["closed"] = currently_closed
    return prev_state, blink_event


# ----------------------------- Geometry utils ------------------------------

def center_and_scale(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Center (subtract centroid) and scale to unit Frobenius norm.
    Returns (X_normed, centroid, scale).
    X: (N,3)
    """
    centroid = X.mean(axis=0, keepdims=True)
    Xc = X - centroid
    scale = np.sqrt((Xc**2).sum()) + 1e-8
    Xn = Xc / scale
    return Xn, centroid.squeeze(), float(scale)


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Align P to Q with a rotation (no reflection) using Kabsch, both assumed centered/scaled.
    Returns (P_aligned, rmsd)
    P,Q: (N,3)
    """
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, np.sign(d)])
    R_opt = Vt.T @ D @ U.T
    P_aligned = P @ R_opt
    diff = P_aligned - Q
    rmsd = np.sqrt((diff**2).sum() / P.shape[0])
    return P_aligned, float(rmsd)


def shape_distance(P: np.ndarray, Q: np.ndarray) -> float:
    """Distance between 3D landmark sets after centering/scaling+Kabsch.
    P,Q shape: (N,3)
    """
    Pn, _, _ = center_and_scale(P)
    Qn, _, _ = center_and_scale(Q)
    _, rmsd = kabsch_align(Pn, Qn)
    return rmsd


# ------------------------- FaceMesh acquisition ----------------------------

def extract_face_mesh(frame_bgr: np.ndarray, mesh) -> Optional[np.ndarray]:
    """Returns (468,3) normalized landmark array or None if not found.
    z is relative depth provided by MediaPipe (not metric depth)."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    face_landmarks = res.multi_face_landmarks[0]
    pts = []
    for lm in face_landmarks.landmark:
        pts.append([lm.x, lm.y, lm.z])
    return np.asarray(pts, dtype=np.float32)


def draw_landmarks(frame_bgr: np.ndarray, pts: np.ndarray):
    h, w = frame_bgr.shape[:2]
    for (x, y, _z) in pts[::4]:  # draw every 4th to keep it light
        cv2.circle(frame_bgr, (int(x*w), int(y*h)), 1, (0,255,0), -1)


# --------------------------- Template I/O ----------------------------------

def save_template(name: str, template_pts: np.ndarray):
    path = os.path.join(TEMPLATE_DIR, f"{name}.npy")
    np.save(path, template_pts.astype(np.float32))


def load_templates() -> Dict[str, np.ndarray]:
    out = {}
    for p in glob.glob(os.path.join(TEMPLATE_DIR, "*.npy")):
        name = os.path.splitext(os.path.basename(p))[0]
        out[name] = np.load(p)
    return out


# --------------------------- Enrollment & Match ----------------------------

def enroll(name: str, samples: int = 20, blink_gate: bool = False):
    print(f"[Enroll] Person='{name}', collecting {samples} frames. Press 'q' to abort.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")

    blink_state = {"closed": False}
    blinks = 0

    with mp_face_mesh.FaceMesh(static_image_mode=False,
                                max_num_faces=1,
                                refine_landmarks=True,
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as mesh:
        collected = []
        while len(collected) < samples:
            ok, frame = cap.read()
            if not ok:
                break
            pts = extract_face_mesh(frame, mesh)
            if pts is not None:
                if blink_gate:
                    blink_state, blink_event = detect_blink(pts, blink_state)
                    if blink_event:
                        blinks += 1
                draw_landmarks(frame, pts)
                cv2.putText(frame, f"Collected: {len(collected)}/{samples}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                if not blink_gate or blinks >= 1:
                    collected.append(pts)
            else:
                cv2.putText(frame, "No face detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            cv2.imshow("Enroll (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    if len(collected) < max(5, samples//2):
        print("[Enroll] Not enough samples, aborting.")
        return

    # Build a canonical template: Procrustes-average (align all to the first, then average, iterate once)
    base = collected[0]
    base_n, _, _ = center_and_scale(base)
    aligned = []
    for s in collected:
        sn, _, _ = center_and_scale(s)
        sa, _ = kabsch_align(sn, base_n)
        aligned.append(sa)
    mean_template = np.mean(np.stack(aligned, axis=0), axis=0)
    save_template(name, mean_template)
    print(f"[Enroll] Saved template: {os.path.join(TEMPLATE_DIR, name + '.npy')}")


def recognize(thresh: float = 0.012, blink_gate: bool = False):
    templates = load_templates()
    if not templates:
        print("[Recognize] No templates found. Enroll someone first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")

    blink_state = {"closed": False}
    blinks = 0

    with mp_face_mesh.FaceMesh(static_image_mode=False,
                                max_num_faces=1,
                                refine_landmarks=True,
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pts = extract_face_mesh(frame, mesh)
            if pts is not None:
                if blink_gate:
                    blink_state, blink_event = detect_blink(pts, blink_state)
                    if blink_event:
                        blinks += 1
                draw_landmarks(frame, pts)

                # Compare against each template
                best_name = None
                best_dist = 1e9

                for name, templ in templates.items():
                    # templ is already centered/scaled-averaged; we still center/scale current and align
                    d = shape_distance(pts, templ)
                    if d < best_dist:
                        best_dist = d
                        best_name = name

                label = f"{best_name} ({best_dist:.4f})" if best_name else "Unknown"
                if (not blink_gate or blinks >= 1) and best_dist <= thresh:
                    label = f"MATCH: {best_name} ({best_dist:.4f})"
                    color = (0, 255, 0)
                else:
                    if blink_gate and blinks < 1:
                        label = f"Show a blink to unlock... {best_dist:.4f}"
                    color = (0, 0, 255)

                cv2.putText(frame, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.putText(frame, "No face detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            cv2.imshow("Recognize (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# --------------------------------- CLI -------------------------------------

def main():
    ap = argparse.ArgumentParser(description="3D face scanning/recognition using MediaPipe Face Mesh landmarks")
    ap.add_argument("--mode", choices=["enroll", "recognize"], required=True, help="Run enrollment or recognition")
    ap.add_argument("--name", type=str, default=None, help="Person name for enrollment")
    ap.add_argument("--samples", type=int, default=20, help="Frames to capture during enrollment")
    ap.add_argument("--thresh", type=float, default=0.012, help="RMSD threshold for match")
    ap.add_argument("--liveness", type=int, default=0, help="1 to require one blink before matching")

    args = ap.parse_args()

    if args.mode == "enroll":
        if not args.name:
            raise SystemExit("--name is required for enroll mode")
        enroll(args.name, samples=args.samples, blink_gate=bool(args.liveness))
    else:
        recognize(thresh=args.thresh, blink_gate=bool(args.liveness))


if __name__ == "__main__":
    main()
#for creating python virtual environment
# .\.venv\Scripts\Activate
# python facial.py --mode recognize --thresh 0.012
# python face3d_recognizer.py --mode enroll --name Alice
