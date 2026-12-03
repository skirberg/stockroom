"""screen: fast first-pass rating of a whole library with one vision rater per batch, several batches in parallel.

  python screen.py items.json mode -o out.json [--workers 3] [--batch 8] [--ref ref.jpg]

items.json: [{"id": "...", "image": "/path/to/preview.jpg"}, ...]
modes:
  me     - photos of the owner: is he in it, private-document check, dating/profile potential (1-10), best use
  stock  - photos for Adobe Stock / Alamy: commercial potential (1-10), people/logo/property risk, private check
  video  - poster frames of videos: what it is (tennis / him / people / scenery / other), quality, highlight potential
The full 3-rater panel (grade.py) and stockroom.py run only on what survives this pass.
"""
import argparse, json, re, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

PROMPTS = {
"me": """You screen a man's camera roll for his dating profile (Raya) and Instagram profile picture.
First Read the reference image REF.jpg: it shows him (the account owner). Then Read each numbered image.
For each numbered image return: "id", "him" (true if the reference man is clearly in it), "private" (true if it shows an ID card,
passport, badge, document, medical setting, bed/bathroom intimacy, or anything that should never be posted),
"solo" (true if he is the clear main subject), "score" (1.0-10.0: how good this photo makes HIM look for dating; 5 = average,
use decimals, be discriminating; 0 if he is not in it), "use" ("profile picture", "dating lead", "dating middle", "skip"),
"why" (max 12 words).""",
"stock": """You screen a camera roll for photos that could sell on Adobe Stock and Alamy.
Read each numbered image. For each return: "id", "score" (1.0-10.0 commercial stock potential: subject buyers search for,
clean composition, light, no clutter; 5 = average), "private" (ID/document/screen/receipt/medical or personal content),
"people" (recognizable people present), "logos" (brands/logos prominent), "subject" (3-6 words), "why" (max 12 words).""",
"video": """You screen poster frames of a man's videos. First Read REF.jpg (the account owner). Then each numbered frame.
For each return: "id", "kind" ("tennis", "him", "friends/people", "event", "scenery", "screen recording", "other"),
"him" (true if the reference man appears), "private" (anything that should never be posted),
"score" (1.0-10.0: how promising this video is for an Instagram/Raya clip or highlight; 5 = average), "why" (max 12 words).""",
}
TAIL = "\nReturn ONLY a JSON array with one object per numbered image, same order. Images:\n"


def run_batch(batch, mode, ref):
    tmp = Path(tempfile.mkdtemp(prefix="screen_"))
    files = []
    if ref: shutil.copy(ref, tmp / "REF.jpg"); files.append(str(tmp / "REF.jpg"))
    for i, it in enumerate(batch):
        try:
            im = ImageOps.exif_transpose(Image.open(it["image"])).convert("RGB"); im.thumbnail((768, 768))
            p = tmp / f"{i + 1:02d}.jpg"; im.save(p, quality=85); files.append(f"{p}  (id={it['id']})")
        except Exception as e:
            files.append(f"(missing image, id={it['id']})")
    (tmp / "mcp.json").write_text('{"mcpServers":{}}')
    prompt = PROMPTS[mode] + TAIL + "\n".join(files)
    try:
        r = subprocess.run(["claude", "-p", "--setting-sources", "project", "--model", "sonnet", "--tools", "Read",
                            "--strict-mcp-config", "--mcp-config", str(tmp / "mcp.json"), "--no-session-persistence",
                            "--output-format", "json", prompt], capture_output=True, text=True, timeout=900, cwd=tmp)
        txt = json.loads(r.stdout)["result"]
        arr = json.loads(re.search(r"\[\s*\{.*\}\s*\]", txt, re.S).group(0))
    except Exception:
        arr = []
    shutil.rmtree(tmp, ignore_errors=True)
    out = {}
    for o in arr:
        oid = str(o.get("id", ""))
        if oid in {it["id"] for it in batch}: out[oid] = o
    if not out and arr and len(arr) == len(batch):          # fall back to position
        out = {it["id"]: o for it, o in zip(batch, arr)}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items"); ap.add_argument("mode", choices=PROMPTS)
    ap.add_argument("-o", "--out", required=True); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--ref")
    a = ap.parse_args()
    items = json.load(open(a.items))
    done = json.load(open(a.out)) if Path(a.out).exists() else {}        # resumable
    todo = [it for it in items if it["id"] not in done]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{len(items)} items, {len(todo)} to screen in {len(batches)} batches", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for n, res in enumerate(ex.map(lambda b: run_batch(b, a.mode, a.ref), batches), 1):
            done.update(res); json.dump(done, open(a.out, "w"))
            print(f"  batch {n}/{len(batches)}: {len(res)} rated, total {len(done)}", flush=True)
    print("done", len(done))


if __name__ == "__main__":
    main()
