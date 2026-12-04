"""beauty: predicted facial-attractiveness rating per photo, from a model trained on human ratings.

  python beauty.py <photos...> -o beauty.json [--face-x X --face-y Y for one photo]

Model: SCUT-FBP5500 regressor (timm ResNet-50; huggingface.co/evanlyhf/scut-fbp5500-beauty, weights in
~/dev/models/scut_beauty_resnet50.pt). SCUT-FBP5500 is 5,500 frontal faces, each rated 1-5 by about 60 people
(Liang et al., ICPR 2018); the model card reports Pearson r ~0.88 with the averaged ratings on the held-out split
(self-reported). It predicts what those raters would say about the FACE in this photo, and nothing about body,
setting or personality. The dataset is Asian and Caucasian faces, frontal, studio-like: angled or dark photos score
less reliably. Faces are found with MediaPipe and cropped square around the face, like the dataset's crops.
"""
import argparse, json
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image, ImageOps
import pillow_heif
from touchup import landmarks

pillow_heif.register_heif_opener()
W = Path.home() / "dev/models/scut_beauty_resnet50.pt"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def load():
    m = timm.create_model("resnet50", pretrained=False, num_classes=1)
    sd = torch.load(W, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd.get("model", sd)) if isinstance(sd, dict) else sd
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd); return m.eval()


def face_crop(rgb, P, pad=1.7):
    x0, y0 = P.min(0); x1, y1 = P.max(0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * pad / 2; H, W_ = rgb.shape[:2]
    box = [int(max(0, cx - s)), int(max(0, cy - s)), int(min(W_, cx + s)), int(min(H, cy + s))]
    return Image.fromarray(rgb[box[1]:box[3], box[0]:box[2]]), int(x1 - x0)


def score(m, img):
    def one(im):
        a = (np.asarray(im.resize((224, 224), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
        return m(torch.from_numpy(a.transpose(2, 0, 1)).float()[None]).item()
    with torch.no_grad():
        return (one(img) + one(ImageOps.mirror(img))) / 2      # flip test-time augmentation, as the card does


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("photos", nargs="+"); ap.add_argument("-o", "--out", default="beauty.json")
    ap.add_argument("--face-x", type=float); ap.add_argument("--face-y", type=float); a = ap.parse_args()
    m = load(); rows = []
    for p in a.photos:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        if max(rgb.shape[:2]) > 2400:
            s = 2400 / max(rgb.shape[:2]); rgb = np.asarray(Image.fromarray(rgb).resize((int(rgb.shape[1] * s), int(rgb.shape[0] * s))))
        P = landmarks(rgb, a.face_x, a.face_y)
        if P is None:
            rows.append({"file": p, "score": None, "note": "no face found"}); continue
        crop, fw = face_crop(rgb, P)
        rows.append({"file": p, "score": round(score(m, crop), 3), "face_px": fw})
    json.dump(rows, open(a.out, "w"), indent=1)
    for r in sorted(rows, key=lambda r: -(r["score"] or 0)):
        print(f"{r['score'] if r['score'] is not None else '  -  '}  {Path(r['file']).name}")


if __name__ == "__main__":
    main()
