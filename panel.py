"""panel: simulate how different people on a dating app would react to each photo of one person.

  python panel.py <folder of photos> -o panel.json

Six personas modelled on Raya's membership (creative, finance, fashion, athletic, medicine, hospitality; NYC / Miami /
LA; 24-33). Each rates every photo independently: attractiveness 1-10, swipe yes/no, what works, what doesn't, and
which single photo she'd want first. This is a simulation by one vision model with different briefs, not real people;
for real votes use Photofeeler, and for real outcomes use your Tinder / Hinge "Download My Data" exports.
"""
import argparse, json, re, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

PERSONAS = [
    "Maya, 27, art director in Brooklyn. Likes men who look interesting and self-assured; allergic to try-hard and corporate.",
    "Sofia, 29, private-equity associate in Manhattan. Wants polished, ambitious, socially fluent; notices grooming and fit.",
    "Chloe, 25, model and content creator in Miami. Very visual; rates on vibe, style, physique, and whether he looks fun.",
    "Jess, 31, former D1 swimmer, physical therapist in LA. Likes athletic, outdoorsy, warm men; notices fitness and posture.",
    "Priya, 30, resident physician in Boston. Wants kind, grounded, smart; reads eyes and smiles for warmth and sincerity.",
    "Ava, 33, restaurant group owner in Miami Beach. Has dated everyone; wants confidence, taste, charisma, a real life.",
]
PROMPT = """You are {p}
You are swiping on Raya. Read each numbered photo below; they are all the same man (29). Judge him the way you
honestly would from that photo. For EACH photo return: "id", "attractive" (1.0-10.0, decimals, 5.5 = typical guy on
the app, be honest not polite), "swipe" (true/false), "likes" (max 10 words), "dislikes" (max 10 words).
Then add one final object {{"id":"overall","best_photo": "<id>", "overall_attractive": 1-10, "would_match": true/false,
"type_she_sees": "<6 words: how he comes across>", "advice": "<max 20 words>"}}.
Return ONLY a JSON array. Photos:
{files}"""


def ask(persona, files, tmp):
    (tmp / "mcp.json").write_text('{"mcpServers":{}}')
    r = subprocess.run(["claude", "-p", "--setting-sources", "project", "--model", "sonnet", "--tools", "Read",
                        "--strict-mcp-config", "--mcp-config", str(tmp / "mcp.json"), "--no-session-persistence",
                        "--output-format", "json", PROMPT.format(p=persona, files="\n".join(files))],
                       capture_output=True, text=True, timeout=1200, cwd=tmp)
    try:
        return json.loads(re.search(r"\[\s*\{.*\}\s*\]", json.loads(r.stdout)["result"], re.S).group(0))
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("-o", "--out", required=True); a = ap.parse_args()
    paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"})
    tmp = Path(tempfile.mkdtemp(prefix="panel_")); files = []
    for p in paths:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((1024, 1024))
        q = tmp / (p.stem + ".jpg"); im.save(q, quality=88); files.append(f"{q}  (id={p.stem})")
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda pr: (pr, ask(pr, files, tmp)), PERSONAS))
    shutil.rmtree(tmp, ignore_errors=True)
    json.dump([{"persona": p, "ratings": r} for p, r in res], open(a.out, "w"), indent=1)
    print("done", [len(r) for _, r in res])


if __name__ == "__main__":
    main()
