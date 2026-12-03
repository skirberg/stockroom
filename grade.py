"""grade: rank photos of one person by how good they make him look on a dating app or as a profile picture.

  python grade.py <folder of candidate photos> -o grades.json [--raters 3]

What it measures and why (sources checked Dec 3 2026):
  * The photo matters as much as the face: the same person's rated attractiveness varies across photos about half as
    much as it varies between different people (Jenkins et al. 2011; White et al. 2017; FaceAnalyzer on Hugging Face,
    Nov 2026: SD 6.2 within a person vs 12.0 between people).
  * Facial-ratio "looksmax" geometry barely predicts human ratings (best single ratio r = 0.28 on the London Face Set),
    so this grader does NOT score bone structure. It scores the picture.
  * What moves ratings: a genuine smile (+2.6 T-points), exposure (darker photos lose up to 4.4), eye contact and
    trust (Photofeeler: open-mouth smiles +2.55 Trustworthy for men), natural light over artificial, no sunglasses,
    a slight squint and a defined jaw shadow (Photofeeler headshot study, 60k ratings).
  * Faces under ~80 px wide cannot be judged reliably, so small faces are flagged instead of guessed.

Score = panel (mean of independent vision raters on Attractive / Trustworthy / Confident, Photofeeler's 1-10 scale)
        x technical multiplier (face size, face sharpness, face exposure).
"""
import argparse, json, os, re, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
RATERS = [
    "You rate dating-profile photos for Photofeeler. You are a woman, 26 to 33, who uses Raya and Hinge in New York and Miami.",
    "You are a portrait photographer and photo editor who has judged thousands of dating and profile photos.",
    "You are a neutral Photofeeler voter. You score fast, first-impression reactions, the way most people swipe.",
]
PROMPT = """%s
Read each image file listed below. Each shows the same man (the account owner); in group photos he is the one the
crop centers on. Rate how the PHOTO makes him come across, not his bone structure. For each image give:
"attractive", "trustworthy", "confident" (1.0-10.0, Photofeeler scale, use decimals, be discriminating: 5 is average),
"smile" ("open", "closed", "none"), "eye_contact" (true/false), "light" ("natural", "artificial", "mixed"),
"issues" (short list: e.g. "too dark", "face too small", "covered mouth", "harsh shadows", "dated", "blurry"),
"best_use" ("profile picture", "dating lead", "dating middle", "skip"), "note" (one short sentence).
Return ONLY a JSON array in the same order as the files, each object with key "file" (the exact filename) plus the fields.
Files:
%s"""


def faces(paths):
    from ultralytics import YOLO
    m = YOLO(str(Path.home() / "dev/rallycut/yolo11m-pose.pt"))
    out = {}
    for p in paths:
        im = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        r = m.predict(im[..., ::-1], conf=0.3, classes=[0], verbose=False, device="mps")[0]
        best = None
        for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            if k[0, 2] < 0.4: continue
            ew = np.linalg.norm(k[1, :2] - k[2, :2])          # eye distance
            fw = max(ew * 2.6, np.linalg.norm(k[3, :2] - k[4, :2]) if min(k[3, 2], k[4, 2]) > 0.4 else 0)
            if best is None or fw > best[0]: best = (fw, k)
        if best is None:
            out[p.name] = {"face_px": 0}; continue
        fw, k = best; cx, cy = k[0, :2]; h = int(fw * 1.3)
        y0, y1 = int(max(0, cy - h * 0.6)), int(min(im.shape[0], cy + h * 0.5)); x0, x1 = int(max(0, cx - fw / 2)), int(min(im.shape[1], cx + fw / 2))
        face = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        face_n = cv2.resize(face, (160, 160)) if face.size else face
        out[p.name] = {"face_px": round(float(fw)), "face_frac": round(float(fw / im.shape[1]), 3),
                       "face_sharp": round(float(cv2.Laplacian(face_n, cv2.CV_32F).var() * 1e4), 1) if face.size else 0,
                       "face_luma": round(float(face.mean()), 3) if face.size else 0}
    return out


def panel(paths, n_raters):
    res = {p.name: [] for p in paths}
    for rater in RATERS[:n_raters]:
        for i in range(0, len(paths), 6):
            chunk = paths[i:i + 6]
            tmp = Path(tempfile.mkdtemp(prefix="grade_"))
            for p in chunk:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((1280, 1280)); im.save(tmp / (p.stem + ".jpg"), quality=90)
            (tmp / "mcp.json").write_text('{"mcpServers":{}}')
            r = subprocess.run(["claude", "-p", "--setting-sources", "project", "--model", "sonnet", "--tools", "Read",
                                "--strict-mcp-config", "--mcp-config", str(tmp / "mcp.json"), "--no-session-persistence",
                                "--output-format", "json", PROMPT % (rater, "\n".join(f"{tmp / (p.stem + '.jpg')}" for p in chunk))],
                               capture_output=True, text=True, timeout=900, cwd=tmp)
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                txt = json.loads(r.stdout)["result"]; arr = json.loads(re.search(r"\[\s*\{.*\}\s*\]", txt, re.S).group(0))
            except Exception:
                print("  rater batch failed"); continue
            for p, o in zip(chunk, arr): res[p.name].append(o)
            print(f"  rater {RATERS.index(rater) + 1}: {min(i + 6, len(paths))}/{len(paths)}", flush=True)
    return res


def technical(f):
    if not f.get("face_px"): return 0.85, ["no clear face"]
    m, why = 1.0, []
    if f["face_px"] < 80: m *= 0.85; why.append(f"face only {f['face_px']}px wide")
    if f["face_luma"] < 0.28: m *= 0.92; why.append("face underexposed")
    if f["face_luma"] > 0.85: m *= 0.95; why.append("face blown out")
    if f["face_sharp"] < 8: m *= 0.93; why.append("face soft")
    return m, why


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("-o", "--out", default="grades.json")
    ap.add_argument("--raters", type=int, default=3); a = ap.parse_args()
    paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in EXTS)
    tech = faces(paths); pan = panel(paths, a.raters); rows = []
    for p in paths:
        v = pan[p.name]
        if not v: continue
        mean = lambda k: float(np.mean([float(x.get(k, 0)) for x in v]))
        att, tru, con = mean("attractive"), mean("trustworthy"), mean("confident")
        mult, why = technical(tech[p.name])
        score = (0.5 * att + 0.3 * tru + 0.2 * con) * mult
        rows.append({"file": p.name, "score": round(score, 2), "attractive": round(att, 1), "trustworthy": round(tru, 1),
                     "confident": round(con, 1), "spread": round(float(np.std([float(x.get("attractive", 0)) for x in v])), 2),
                     "smile": [x.get("smile") for x in v], "light": [x.get("light") for x in v],
                     "best_use": [x.get("best_use") for x in v], "issues": sorted({i for x in v for i in x.get("issues", [])}),
                     "technical": tech[p.name], "technical_flags": why, "notes": [x.get("note") for x in v]})
    rows.sort(key=lambda r: -r["score"])
    json.dump(rows, open(a.out, "w"), indent=1)
    for r in rows:
        print(f"{r['score']:5.2f}  A{r['attractive']:.1f} T{r['trustworthy']:.1f} C{r['confident']:.1f} ±{r['spread']}  {r['file']}  {', '.join(r['technical_flags'])}")


if __name__ == "__main__":
    main()
