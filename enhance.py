"""enhance: make a small or soft portrait sharp enough for a profile picture.

  python enhance.py <image> <x0> <y0> <x1> <y1> -o out.png [--face 0.65]

1. Real-ESRGAN x4 upscales the region (tiled, runs on the Apple GPU).
2. YOLO11-pose finds the face (eyes + nose) in the upscaled region.
3. GFPGAN v1.4 restores that face on an aligned 512x512 crop.
4. Face restoration is OFF by default (--face 0): even at 35% it visibly changed his features (Dec 3 2026 check),
   so faces come only from the real pixels. Pass --face 0.2-0.35 only for tiny, unrecognisable faces.
Weights live in ~/dev/models (official Real-ESRGAN v0.1.0 and GFPGAN v1.3.0 releases).
"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image
from spandrel import ModelLoader

MODELS = Path.home() / "dev/models"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
# FFHQ 512 template: left eye, right eye, nose (from the GFPGAN/facexlib alignment template)
TEMPLATE = np.float32([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02]])


def load(name):
    m = ModelLoader().load_from_file(str(MODELS / name)).eval()
    return m.to(DEV)


def to_t(x):  # HWC float 0..1 -> BCHW
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float().to(DEV)


def upscale(model, img, tile=256, pad=16):
    h, w = img.shape[:2]; s = model.scale
    out = np.zeros((h * s, w * s, 3), np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            with torch.no_grad():
                r = model(to_t(img[y0:y1, x0:x1])).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            oy, ox = (y - y0) * s, (x - x0) * s
            th, tw = min(tile, h - y) * s, min(tile, w - x) * s
            out[y * s:y * s + th, x * s:x * s + tw] = r[oy:oy + th, ox:ox + tw]
    return out


def face_points(img):
    from ultralytics import YOLO
    m = YOLO(str(Path.home() / "dev/rallycut/yolo11m-pose.pt"))
    r = m.predict((img[..., ::-1] * 255).astype(np.uint8), conf=0.3, classes=[0], verbose=False, device=DEV)[0]
    best = None
    for k in r.keypoints.data.cpu().numpy():
        if min(k[0, 2], k[1, 2], k[2, 2]) < 0.4: continue
        d = np.linalg.norm(k[1, :2] - k[2, :2])
        if best is None or d > best[0]: best = (d, k)
    if best is None: return None
    k = best[1]
    # COCO: 1 = left eye (person's left, image right), 2 = right eye; template is image-left first
    return np.float32([k[2, :2], k[1, :2], k[0, :2]])


def restore_face(gfp, img, pts, strength):
    M, _ = cv2.estimateAffinePartial2D(pts, TEMPLATE, method=cv2.LMEDS)
    crop = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    with torch.no_grad():
        out = gfp(to_t(crop))
        out = out[0] if isinstance(out, (tuple, list)) else out
        out = out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    Mi = cv2.invertAffineTransform(M)
    h, w = img.shape[:2]
    back = cv2.warpAffine(out, Mi, (w, h), flags=cv2.INTER_LANCZOS4)
    mask = np.zeros((512, 512), np.float32); cv2.ellipse(mask, (256, 280), (190, 235), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 28)
    mask = cv2.warpAffine(mask, Mi, (w, h))[..., None] * strength
    return img * (1 - mask) + back * mask, crop, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("box", nargs=4, type=int)
    ap.add_argument("-o", "--out", required=True); ap.add_argument("--face", type=float, default=0.0)
    ap.add_argument("--esrgan", type=float, default=0.5, help="share of the Real-ESRGAN result vs a plain Lanczos resize")
    a = ap.parse_args()
    im = np.asarray(Image.open(a.image).convert("RGB")).astype(np.float32) / 255
    x0, y0, x1, y1 = a.box
    region = im[y0:y1, x0:x1]
    up = upscale(load("RealESRGAN_x4plus.pth"), region)
    # Real-ESRGAN alone smooths film grain into paint; keep 20% of a plain Lanczos upscale for texture
    lz = cv2.resize(region, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    up = np.clip(a.esrgan * up + (1 - a.esrgan) * lz, 0, 1)
    pts = face_points(up)
    if pts is not None and a.face > 0:
        up, crop, out = restore_face(load("GFPGANv1.4.pth"), up, pts, a.face)
        Image.fromarray((np.hstack([crop, out]) * 255).astype(np.uint8)).save(Path(a.out).with_suffix(".face.png"))
    else:
        print("no clear face found; upscale only", file=sys.stderr)
    Image.fromarray((np.clip(up, 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.out)
    print("wrote", a.out, up.shape[1], "x", up.shape[0])


if __name__ == "__main__":
    main()
