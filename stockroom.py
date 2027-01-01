"""stockroom: drop in a folder of photos, get back stock-ready JPEGs, metadata and a verdict for each.

  python stockroom.py <photos folder or files> [-o out_dir] [--no-ai]

Per photo, in order:
  1. Load (JPEG, HEIC, PNG, DNG/RAW), honour EXIF orientation, convert any colour profile (iPhone = Display P3) to sRGB.
  2. Level: find the horizon / verticals with line detection and rotate only when the evidence is strong.
  3. Tone: conservative black/white points, midtone lift, light local contrast, partial white-balance fix, gentle
     vibrance, denoise only when noise is measurable. Adobe refuses "heavily edited / over-sharpened" work,
     so every step is capped.
  4. Size: keep full resolution inside Adobe's 4-100 MP / 45 MB limits; flag files under Alamy's 17 MB-open floor.
  5. QA: sharpness, noise, clipping, resolution, near-duplicate detection across the batch.
  6. Vision pass (Claude, via the signed-in `claude` CLI or ANTHROPIC_API_KEY): title under 70 chars, up to 49
     keywords ordered by importance, Adobe category, Alamy caption, people/logo/property flags, commercial score.
  7. Embed IPTC/XMP (title, keywords, caption, camera EXIF kept for Alamy), write the Adobe CSV and an HTML review sheet.

Specs checked Dec 2 2026 against helpx.adobe.com (photo requirements + titles/keywords, updated Jun/Aug 2026)
and alamy.com contributor QC pages.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, html, csv, math  # noqa: E401
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageOps, ImageCms
import pillow_heif

pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = None

ADOBE_MIN_MP, ADOBE_MAX_MP, ADOBE_MAX_MB = 4.0, 100.0, 45.0
ALAMY_MIN_MP = 17e6 / 3 / 1e6  # 17 MB open RGB file = ~5.67 MP
ADOBE_CATEGORIES = {1: "Animals", 2: "Buildings and Architecture", 3: "Business", 4: "Drinks", 5: "The Environment",
    6: "States of Mind", 7: "Food", 8: "Graphic Resources", 9: "Hobbies and Leisure", 10: "Industry", 11: "Landscapes",
    12: "Lifestyle", 13: "People", 14: "Plants and Flowers", 15: "Culture and Religion", 16: "Science",
    17: "Social Issues", 18: "Sports", 19: "Technology", 20: "Transport", 21: "Travel"}
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf"}
RAW = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf"}
SRGB = ImageCms.createProfile("sRGB")
SRGB_BYTES = ImageCms.ImageCmsProfile(SRGB).tobytes()


# ---------- load ----------
def load(path: Path) -> np.ndarray:
    """Return float32 RGB in [0,1], sRGB-encoded, upright."""
    if path.suffix.lower() in RAW:
        import rawpy
        with rawpy.imread(str(path)) as r:
            rgb = r.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB)
        return rgb.astype(np.float32) / 65535
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    icc = im.info.get("icc_profile")
    if im.mode not in ("RGB", "RGBA", "I;16", "I;16B"):
        im = im.convert("RGB")
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(__import__("io").BytesIO(icc))
            im = ImageCms.profileToProfile(im.convert("RGB"), src, SRGB, renderingIntent=0, outputMode="RGB")
        except Exception:
            im = im.convert("RGB")
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255


def luma(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def small(x, side=1600):
    s = side / max(x.shape[:2])
    return cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else x


# ---------- level ----------
def level_angle(x):
    """Degrees to rotate (counter-clockwise positive) to level the frame; 0 if not confident."""
    g = (luma(small(x, 1600)) * 255).astype(np.uint8)
    h, w = g.shape
    edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=120, minLineLength=int(0.22 * w), maxLineGap=40)  # a tilt under 1 degree breaks into long steps; 12 missed it
    if lines is None:
        return 0.0, "no straight lines"
    hz, vt = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        L = math.hypot(x2 - x1, y2 - y1)
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 90) % 180 - 90
        if abs(a) < 6:
            hz.append((a, L))
        elif abs(abs(a) - 90) < 6:
            vt.append(((a - 90) if a > 0 else (a + 90), L))

    def wmed(v):
        v = sorted(v); tot = sum(L for _, L in v); acc = 0
        for a, L in v:
            acc += L
            if acc >= tot / 2:
                return a, tot
    cand = []
    if hz:
        a, tot = wmed(hz)
        spread = np.std([a2 for a2, _ in hz])
        if tot > 0.5 * w and spread < 1.5:
            cand.append((a, tot, "horizon"))
    if len(vt) >= 3:
        a, tot = wmed(vt)
        spread = np.std([a2 for a2, _ in vt])
        if spread < 1.0:
            cand.append((a, tot, "verticals"))
    if not cand:
        return 0.0, "no confident line"
    a, _, why = max(cand, key=lambda c: c[1])
    if abs(a) < 0.3:
        return 0.0, f"already level ({why})"
    if abs(a) > 5:
        return 0.0, f"tilt {a:.1f}° looks intentional"
    return a, why


def rotate_crop(x, deg):
    """Rotate by deg (image y-down: positive line angle means the right side is low) and crop the largest
    same-aspect rectangle with no empty corners."""
    h, w = x.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    r = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    t = math.radians(abs(deg))
    s = 1 / (math.cos(t) + max(w / h, h / w) * math.sin(t))
    cw, ch = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return r[y0:y0 + ch, x0:x0 + cw]


# ---------- tone ----------
def tone(x):
    notes = []
    Y = luma(small(x, 1200))
    lo, hi = np.percentile(Y, [0.2, 99.8])
    med = float(np.median(Y))
    # black / white points, capped so we never crush or blow out
    bp = min(max(lo - 0.01, 0), 0.06)
    wp = max(min(hi + 0.01, 1), 0.88)
    if bp > 0.005 or wp < 0.995:
        x = np.clip((x - bp) / (wp - bp), 0, 1)
        notes.append(f"levels {bp:.3f}–{wp:.3f}")
    # midtone: lift dull/dark frames, but keep golden hour and night moody (cap the shift)
    med2 = (med - bp) / (wp - bp)
    target = 0.42
    if med2 < 0.30 or med2 > 0.62:
        g = math.log(np.clip(target, 0.05, 0.95)) / math.log(np.clip(med2, 0.02, 0.98))
        g = float(np.clip(g, 0.80, 1.20))
        x = np.power(np.clip(x, 0, 1), g)
        notes.append(f"midtone γ{g:.2f}")
    # white balance: estimate cast from near-neutral midtones; correct 40%, never on strong golden/blue hour
    s = small(x, 800)
    Ys = luma(s); mx, mn = s.max(-1), s.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    m = (Ys > 0.2) & (Ys < 0.85) & (sat < 0.25)
    if m.mean() > 0.05:
        avg = s[m].mean(0)
        gain = avg.mean() / (avg + 1e-6)
        cast = float(np.abs(np.log(gain)).max())
        warm_scene = (s[..., 0].mean() - s[..., 2].mean()) > 0.12 and np.median(sat) > 0.3
        if 0.04 < cast and not warm_scene:
            gain = 1 + 0.4 * (np.clip(gain, 0.8, 1.25) - 1)
            x = np.clip(x * gain, 0, 1)
            notes.append("WB " + " ".join(f"{c}×{float(v):.2f}" for c, v in zip("RGB", gain)))
    # local contrast: CLAHE on L, blended 30%
    lab = cv2.cvtColor((x * 65535).astype(np.uint16).astype(np.float32) / 65535, cv2.COLOR_RGB2LAB)
    L = lab[..., 0] / 100
    cl = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply((L * 65535).astype(np.uint16)).astype(np.float32) / 65535
    lab[..., 0] = 100 * (0.7 * L + 0.3 * cl)
    # vibrance: lift low-chroma colours more than saturated ones
    C = np.hypot(lab[..., 1], lab[..., 2])
    c90 = float(np.percentile(C[::4, ::4], 90))
    if c90 > 55:   # already loud (phone HDR / earlier edit): pull chroma back toward natural, reviewers flag it
        k = float(np.clip(55 / c90, 0.82, 0.97)); lab[..., 1] *= k; lab[..., 2] *= k
        notes.append(f"local contrast 30%, saturation ×{k:.2f} (was over-saturated)")
    else:          # vibrance: lift low-chroma colours more than saturated ones
        boost = 1 + 0.12 * np.clip(1 - C / 60, 0, 1)
        lab[..., 1] *= boost; lab[..., 2] *= boost
        notes.append("local contrast 30%, vibrance +12%")
    x = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return x, notes


def noise_sigma(x):
    g = luma(small(x, 2000))
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    gx = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 2), cv2.CV_32F, 1, 0); gy = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 2), cv2.CV_32F, 0, 1)
    flat = np.hypot(gx, gy) < np.percentile(np.hypot(gx, gy), 30)
    return float(1.4826 * np.median(np.abs(hp[flat])) * 255) if flat.any() else 0.0


def denoise(x, sigma):
    if sigma < 2.2:
        return x, None
    h = float(np.clip(sigma * 1.1, 3, 8))
    u8 = (x * 255).astype(np.uint8)
    d = cv2.fastNlMeansDenoisingColored(u8, None, h, h * 0.8, 5, 15).astype(np.float32) / 255
    return 0.75 * d + 0.25 * x, f"denoise h={h:.1f}"


# ---------- QA ----------
def sharpness(x):
    """90th-percentile tile Laplacian energy at a fixed 2000px scale: the in-focus subject, not the whole frame."""
    g = luma(small(x, 2000))
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    h, w = g.shape; th, tw = h // 8, w // 8
    v = [lap[i:i + th, j:j + tw].var() for i in range(0, h - th + 1, th) for j in range(0, w - tw + 1, tw)]
    return float(np.percentile(v, 90) * 1e4)


def clipping(x):
    Y = luma(small(x, 1200))
    return float((Y > 0.995).mean() * 100), float((Y < 0.004).mean() * 100)


def dhash(x, n=16):
    g = cv2.resize(luma(small(x, 400)), (n + 1, n), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


# ---------- vision (Claude) ----------
PROMPT = """You are a senior Adobe Stock / Alamy reviewer and keyworder. For EACH image file below, Read it, then judge it.
Return ONLY a JSON array, one object per image in the same order, with keys:
"file" (exact path given), "title" (<=70 chars, plain descriptive, no brand names, no people's names),
"keywords" (35-49 single words or short phrases, most important first; first 10 decide ranking; include subject,
place type, mood, colours, concepts a buyer would search; no brands, no duplicates, no irrelevant words),
"adobe_category" (integer from: %s),
"alamy_caption" (one sentence, can include general location type),
"recognizable_people" (bool), "logos_or_brands" (list of strings, empty if none),
"property_release_risk" (bool: private property, artwork, distinctive architecture as main subject),
"editorial_only" (bool), "issues" (list: e.g. "soft focus", "noise", "blown sky", "tilted", "overprocessed", "dust spot"),
"commercial_score" (1-10: how likely a buyer licenses this vs. what's already on stock sites),
"verdict" ("submit", "hold", or "reject") and "why" (one short sentence).
Images:
%s"""


def vision(paths, batch=6, model="sonnet"):
    """Batches go through a temp folder with plain names (a01.jpg...), so paths with spaces or brackets can't
    trip the model, and the reply maps back by position. Failed batches retry once, then one image at a time."""
    cats = ", ".join(f"{k}={v}" for k, v in ADOBE_CATEGORIES.items())
    out = {}

    def ask(chunk):
        tmp = Path(tempfile.mkdtemp(prefix="stock_"))
        names = []
        for j, p in enumerate(chunk):
            n = tmp / f"a{j + 1:02d}.jpg"; shutil.copy(p, n); names.append(n)
        prompt = PROMPT % (cats, "\n".join(str(n) for n in names))
        if os.environ.get("ANTHROPIC_API_KEY"):
            txt = _vision_api(names, prompt)
        else:
            mcp = tmp / "mcp.json"; mcp.write_text('{"mcpServers":{}}')
            r = subprocess.run(["claude", "-p", "--setting-sources", "project", "--model", model, "--tools", "Read", "--strict-mcp-config",
                                "--mcp-config", str(mcp), "--no-session-persistence", "--output-format", "json", prompt],
                               capture_output=True, text=True, timeout=900, cwd=tmp)
            try: txt = json.loads(r.stdout)["result"]
            except Exception: txt = r.stdout + r.stderr
        shutil.rmtree(tmp, ignore_errors=True)
        m = re.search(r"\[\s*\{.*\}\s*\]", txt or "", re.S)
        try: arr = json.loads(m.group(0)) if m else None
        except Exception: arr = None
        if not arr or len(arr) != len(chunk):
            print("  vision batch failed:", (txt or "")[:200].replace("\n", " ")); return False
        for p, obj in zip(chunk, arr): out[p.name] = obj
        return True

    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        if not (ask(chunk) or ask(chunk)):
            for p in chunk: ask([p])
        print(f"  vision {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    return out


def _vision_api(chunk, prompt):
    import anthropic, base64
    content = []
    for p in chunk:
        content += [{"type": "text", "text": str(p)},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                  "data": base64.b64encode(p.read_bytes()).decode()}}]
    content.append({"type": "text", "text": prompt.replace("Read it, then judge it", "judge it")})
    msg = anthropic.Anthropic().messages.create(model="claude-sonnet-5-5", max_tokens=8000,
                                                messages=[{"role": "user", "content": content}])
    return msg.content[0].text


# ---------- write ----------
def save_jpeg(x, path, q=95):
    im = Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))
    im.save(path, "JPEG", quality=q, subsampling=0, icc_profile=SRGB_BYTES, optimize=True)
    while path.stat().st_size / 1e6 > ADOBE_MAX_MB and q > 80:
        q -= 3; im.save(path, "JPEG", quality=q, subsampling=0, icc_profile=SRGB_BYTES, optimize=True)


def embed(path, src, meta, author):
    # keep the camera EXIF (Alamy checks it), but the pixels are already upright
    args = ["exiftool", "-q", "-overwrite_original", "-TagsFromFile", str(src), "-EXIF:all", "--Orientation",
            "-Orientation#=1", "-codedcharacterset=utf8"]
    if meta:
        t = meta["title"][:200]
        args += [f"-XMP-dc:Title={t}", f"-IPTC:ObjectName={t[:64]}", f"-IPTC:Headline={t}",
                 f"-XMP-dc:Description={meta.get('alamy_caption', t)}", f"-IPTC:Caption-Abstract={meta.get('alamy_caption', t)}"]
        for k in meta["keywords"][:49]:
            args += [f"-IPTC:Keywords={k}", f"-XMP-dc:Subject={k}"]
    if author:
        args += [f"-XMP-dc:Creator={author}", f"-IPTC:By-line={author}", f"-EXIF:Artist={author}"]
    subprocess.run(args + [str(path)], check=False)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="stock_out")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--author", default=os.environ.get("STOCKROOM_AUTHOR", ""), help="creator name embedded in IPTC/XMP")
    ap.add_argument("--max-mp", type=float, default=24.0)
    ap.add_argument("--exclude", default=r"(?i)\b(id|headshot|passport|license|licence|badge|screenshot)\b",
                    help="regex of filenames to never touch (private documents)")
    a = ap.parse_args()
    files = []
    for p in map(Path, a.inputs):
        files += sorted(f for f in (p.rglob("*") if p.is_dir() else [p]) if f.suffix.lower() in EXTS and not f.name.startswith(".")
                      and not re.search(a.exclude, f.stem.replace("_", " ")))
    out = Path(a.out); (out / "edited").mkdir(parents=True, exist_ok=True); (out / "review").mkdir(exist_ok=True)
    rows = []
    cache = out / ".cache"; cache.mkdir(exist_ok=True)
    for f in files:
        ck = cache / (f.stem + ".json")
        if ck.exists():  # resume after a crash: this photo is already done
            rec = json.load(open(ck)); rec["hash"] = np.array(rec["hash"]); rows.append(rec)
            print("✓", f.name, "(already done)"); continue
        print("•", f.name)
        x0 = load(f)
        h, w = x0.shape[:2]; mp = w * h / 1e6
        # 48 MP iPhone files are binned up from 12 MP sensors: 24 MP holds the real detail, looks sharper at
        # 100% (what reviewers check) and keeps a full float copy under ~300 MB on an 8 GB Mac.
        if mp > a.max_mp:
            s = math.sqrt(a.max_mp / mp)
            x0 = cv2.resize(x0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            h, w = x0.shape[:2]; mp = w * h / 1e6
        rec = {"src": str(f), "name": f.stem, "w": w, "h": h, "mp": round(mp, 1), "steps": []}
        ang, why = level_angle(x0)
        x = rotate_crop(x0, ang) if ang else x0
        rec["steps"].append(f"level {ang:+.2f}° ({why})" if ang else f"level: {why}")
        sig = noise_sigma(x)
        x, dn = denoise(x, sig)
        if dn: rec["steps"].append(dn)
        x, tn = tone(x)
        rec["steps"] += tn
        if mp > ADOBE_MAX_MP:
            s = math.sqrt(ADOBE_MAX_MP * 0.98 / mp); x = cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            rec["steps"].append("downsized to 98 MP")
        rec.update(sharp_before=round(sharpness(x0), 1), sharp=round(sharpness(x), 1), noise=round(sig, 2))
        rec["clip_hi"], rec["clip_lo"] = map(lambda v: round(v, 2), clipping(x))
        rec["out_mp"] = round(x.shape[0] * x.shape[1] / 1e6, 1)
        rec["hash"] = dhash(x)
        dst = out / "edited" / (re.sub(r"[^\w\-]+", "_", f.stem).strip("_")[:80] + ".jpg")
        save_jpeg(x, dst); rec["out"] = str(dst); rec["mb"] = round(dst.stat().st_size / 1e6, 1)
        bw = 900
        Image.fromarray((small(x0, bw) * 255).astype(np.uint8)).save(out / "review" / (dst.stem + "_before.jpg"), quality=85)
        Image.fromarray((small(x, bw) * 255).astype(np.uint8)).save(out / "review" / (dst.stem + "_after.jpg"), quality=85)
        Image.fromarray((small(x, 1024) * 255).astype(np.uint8)).save(out / "review" / (dst.stem + "_ai.jpg"), quality=88)
        json.dump({**rec, "hash": rec["hash"].tolist()}, open(ck, "w"))
        rows.append(rec)
        del x0, x; import gc; gc.collect()

    # near-duplicates: Adobe refuses "slight color changes or zoom levels" of the same shot
    for i, r in enumerate(rows):
        r["dupe_of"] = None
        for q in rows[:i]:
            if q["dupe_of"] is None and np.count_nonzero(r["hash"] != q["hash"]) < 40:
                r["dupe_of"] = q["name"]; break

    meta = {} if a.no_ai else vision([out / "review" / (Path(r["out"]).stem + "_ai.jpg") for r in rows])

    # verdicts: hard technical gates first, then the reviewer's judgment
    sharp_floor = float(np.median([r["sharp"] for r in rows]) * 0.12) if rows else 0
    for r in rows:
        m = meta.get(Path(r["out"]).stem + "_ai.jpg")
        r["meta"] = m
        gates = []
        if r["out_mp"] < ADOBE_MIN_MP: gates.append(f"{r['out_mp']} MP is under Adobe's 4 MP")
        if r["sharp"] < sharp_floor: gates.append("soft compared with the rest of the batch")
        if r["clip_hi"] > 3: gates.append(f"{r['clip_hi']}% blown highlights")
        if r["noise"] > 6: gates.append("noisy")
        if r["dupe_of"]: gates.append(f"near-duplicate of {r['dupe_of']}")
        r["alamy_ok"] = r["out_mp"] >= ALAMY_MIN_MP
        if m:
            if m.get("recognizable_people"): gates.append("recognisable person: needs a model release")
            if m.get("logos_or_brands"): gates.append("logos/brands: " + ", ".join(m["logos_or_brands"]))
            if m.get("property_release_risk"): gates.append("may need a property release")
        r["gates"] = gates
        v = (m or {}).get("verdict", "hold")
        if any("under Adobe" in g for g in gates): v = "reject"
        elif gates and v == "submit": v = "hold"
        r["verdict"] = v
        embed(Path(r["out"]), Path(r["src"]), m, a.author)

    # Adobe Stock CSV (Filename, Title, Keywords, Category, Releases)
    with open(out / "adobe_stock.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["Filename", "Title", "Keywords", "Category", "Releases"])
        for r in rows:
            if r["meta"] and r["verdict"] == "submit":
                wr.writerow([Path(r["out"]).name, r["meta"]["title"][:200], ", ".join(r["meta"]["keywords"][:49]),
                             r["meta"].get("adobe_category", ""), ""])
    for r in rows: r.pop("hash")
    json.dump(rows, open(out / "results.json", "w"), indent=1, default=str)
    report(rows, out)
    n = {v: sum(r["verdict"] == v for r in rows) for v in ("submit", "hold", "reject")}
    print(f"\n{len(rows)} photos → {n['submit']} submit, {n['hold']} hold, {n['reject']} reject.  Review: {out / 'review.html'}")


def report(rows, out):
    order = {"submit": 0, "hold": 1, "reject": 2}
    cards = []
    for r in sorted(rows, key=lambda r: (order[r["verdict"]], -((r["meta"] or {}).get("commercial_score") or 0))):
        m = r["meta"] or {}
        st = Path(r["out"]).stem
        kw = ", ".join(m.get("keywords", [])[:49])
        cards.append(f"""
<article class="{r['verdict']}">
  <div class="pair"><figure><img src="review/{st}_before.jpg"><figcaption>original</figcaption></figure>
  <figure><img src="review/{st}_after.jpg"><figcaption>edited</figcaption></figure></div>
  <div class="meta">
    <div class="top"><span class="v">{r['verdict']}</span><span class="score">{m.get('commercial_score', '–')}<small>/10</small></span></div>
    <h2>{html.escape(m.get('title', r['name']))}</h2>
    <p class="why">{html.escape(m.get('why', ''))}</p>
    {''.join(f'<p class="gate">{html.escape(g)}</p>' for g in r['gates'])}
    <dl><dt>Size</dt><dd>{r['out_mp']} MP · {r['mb']} MB · Adobe {'✓' if r['out_mp'] >= 4 else '✗'} · Alamy {'✓' if r['alamy_ok'] else '✗ under 17 MB open'}</dd>
    <dt>Category</dt><dd>{ADOBE_CATEGORIES.get(m.get('adobe_category'), '–')}</dd>
    <dt>Edits</dt><dd>{html.escape(' · '.join(r['steps']))}</dd>
    <dt>QA</dt><dd>sharpness {r['sharp']} · noise σ {r['noise']} · clipped {r['clip_hi']}% / {r['clip_lo']}%{(' · ' + html.escape(', '.join(m.get('issues', [])))) if m.get('issues') else ''}</dd>
    <dt>Keywords</dt><dd class="kw">{html.escape(kw)}</dd></dl>
  </div>
</article>""")
    n = {v: sum(r["verdict"] == v for r in rows) for v in order}
    (out / "review.html").write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock review</title>
<style>
:root{{--bg:#0e0e0d;--fg:#ecebe6;--dim:#8d8b84;--line:#26251f;--go:#b7f36a;--hold:#f3c86a;--no:#f37a6a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 ui-sans-serif,-apple-system,"Helvetica Neue",sans-serif}}
header{{padding:48px 5vw 24px;border-bottom:1px solid var(--line)}}h1{{font:600 clamp(32px,5vw,64px)/1 ui-serif,Georgia,serif;margin:0;letter-spacing:-.02em}}
header p{{color:var(--dim);margin:12px 0 0}}header b{{color:var(--fg)}}
article{{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(280px,1fr);gap:32px;padding:40px 5vw;border-bottom:1px solid var(--line)}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}figure{{margin:0}}img{{width:100%;display:block;border-radius:2px}}
figcaption{{color:var(--dim);font-size:12px;margin-top:6px;text-transform:uppercase;letter-spacing:.08em}}
.top{{display:flex;justify-content:space-between;align-items:baseline}}.v{{text-transform:uppercase;letter-spacing:.12em;font-size:12px;font-weight:700}}
.submit .v{{color:var(--go)}}.hold .v{{color:var(--hold)}}.reject .v{{color:var(--no)}}
.score{{font:600 40px/1 ui-serif,Georgia,serif}}.score small{{font-size:16px;color:var(--dim)}}
h2{{font:600 24px/1.2 ui-serif,Georgia,serif;margin:8px 0}}.why{{color:var(--dim);margin:0 0 12px}}
.gate{{color:var(--hold);margin:4px 0;font-size:14px}}dl{{display:grid;grid-template-columns:80px 1fr;gap:6px 12px;margin:16px 0 0;font-size:13px}}
dt{{color:var(--dim)}}dd{{margin:0}}.kw{{color:#c9c7bf}}
@media(max-width:800px){{article{{grid-template-columns:1fr}}}}
</style>
<header><h1>Stock review</h1><p><b>{n['submit']}</b> ready to submit · <b>{n['hold']}</b> on hold · <b>{n['reject']}</b> rejected. Ready files are in <code>edited/</code> with title and keywords embedded; <code>adobe_stock.csv</code> uploads the metadata in one go.</p></header>
{''.join(cards)}""")


if __name__ == "__main__":
    main()
