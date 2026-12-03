"""touchup: natural portrait retouch with no warping. Light and shading only; geometry never moves.

  python touchup.py in.jpg out.jpg [--strength 1.0] [--face-x X --face-y Y] [--debug]

Face geometry: MediaPipe Face Landmarker (478 points, Google; model in ~/dev/models/face_landmarker.task).
1. Jaw definition: a soft shadow in a band that follows the real lower jawline and falls onto the neck (the portrait
   photographer's "burn"). It reads as a sharper, slimmer jaw without moving a pixel. Photofeeler's headshot study
   found a visible jaw shadow raised ratings.
2. Face light: a gentle lift inside the real face outline.
3. Skin: edge-preserving smoothing on skin only (eyes, brows and lips excluded), blended at 25%, so pores and stubble
   stay. Redness pulled slightly on colour photos.
4. Eyes: a little local contrast inside the eye outlines.
"""
import argparse
from pathlib import Path
import numpy as np, cv2
import mediapipe as mp

MODEL = str(Path.home() / "dev/models/face_landmarker.task")
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
L_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
R_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
L_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
R_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def landmarks(rgb, fx=None, fy=None):
    opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL), num_faces=6,
                                                 min_face_detection_confidence=0.3)
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    H, W = rgb.shape[:2]
    faces = [np.array([[p.x * W, p.y * H] for p in f]) for f in res.face_landmarks]
    if not faces: return None
    if fx is not None:
        return min(faces, key=lambda f: np.hypot(*(f.mean(0) - [fx, fy])))
    return max(faces, key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]))


def poly_mask(shape, pts, blur=0):
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [pts.astype(np.int32)], 1)
    return cv2.GaussianBlur(m, (0, 0), blur) if blur else m


def touchup(rgb, P, s=1.0):
    out = rgb.astype(np.float32)
    if out.max() > 1.5: out /= 255
    face_h = np.linalg.norm(P[10] - P[152]); fw = np.linalg.norm(P[234] - P[454])
    face = poly_mask(out.shape, P[FACE_OVAL], blur=face_h * 0.03)
    hard_face = poly_mask(out.shape, P[FACE_OVAL])
    # 1. jaw shadow: band from the real jawline down onto the neck, strongest just under the jaw
    jaw = P[JAW]; down = (P[152] - P[10]) / face_h
    lower = jaw + down * face_h * 0.16
    band = poly_mask(out.shape, np.vstack([jaw, lower[::-1]]), blur=face_h * 0.035)
    band = np.clip(band - hard_face, 0, 1)
    out *= (1 - 0.18 * s * band)[..., None]
    # 2. face light
    out *= (1 + 0.05 * s * face)[..., None]
    # 3. skin only
    keep = np.clip(sum(poly_mask(out.shape, P[i], blur=face_h * 0.01) for i in (L_EYE, R_EYE, L_BROW, R_BROW, LIPS)) * 1.6, 0, 1)
    skin = np.clip(face - keep, 0, 1)
    u8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    smooth = cv2.bilateralFilter(u8, 0, 16, max(3, fw * 0.03)).astype(np.float32) / 255
    a = (0.25 * s * skin)[..., None]
    out = (out * (1 - a) + smooth * a).astype(np.float32)
    lab = cv2.cvtColor(np.clip(out, 0, 1), cv2.COLOR_RGB2LAB)
    if float(np.hypot(lab[..., 1], lab[..., 2]).mean()) > 6:      # colour photos only; would tint black-and-white
        lab[..., 1] -= 2.0 * s * skin
    # 4. eyes
    eyes = poly_mask(out.shape, P[L_EYE], blur=face_h * 0.01) + poly_mask(out.shape, P[R_EYE], blur=face_h * 0.01)
    eyes = cv2.GaussianBlur(np.clip(cv2.dilate(eyes, np.ones((5, 5), np.uint8)), 0, 1), (0, 0), face_h * 0.02)
    L = lab[..., 0]; detail = L - cv2.GaussianBlur(L, (0, 0), max(1.5, face_h * 0.008))
    lab[..., 0] = L + 0.4 * s * eyes * detail
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1), band


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--strength", type=float, default=1.0); ap.add_argument("--face-x", type=float); ap.add_argument("--face-y", type=float)
    ap.add_argument("--debug", action="store_true", help="also save the jaw-shadow mask overlay")
    a = ap.parse_args()
    rgb = cv2.cvtColor(cv2.imread(a.inp), cv2.COLOR_BGR2RGB)
    P = landmarks(rgb, a.face_x, a.face_y)
    if P is None: raise SystemExit("no face found by the landmarker")
    res, band = touchup(rgb, P, a.strength)
    cv2.imwrite(a.out, cv2.cvtColor((res * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if a.debug:
        dbg = rgb.copy(); sel = band > 0.15; dbg[sel] = (0.5 * dbg[sel] + [127, 0, 0]).astype(np.uint8)
        for x, y in P[JAW].astype(int): cv2.circle(dbg, (int(x), int(y)), 3, (0, 255, 0), -1)
        cv2.imwrite(a.out.replace(".jpg", "_debug.jpg"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
