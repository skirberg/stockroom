# stockroom

**Your camera roll, made sellable.** Point stockroom at a folder of photos. It edits each one, checks it against what stock sites refuse, writes the title and keywords, and tells you which ones to submit.

<p align="center"><img src="docs/before-after.gif" width="560" alt="Wipe between an iPhone sunset with heavy baked-in HDR and stockroom's calmer, natural edit."></p>

```bash
python stockroom.py ~/Pictures/trip -o ~/Pictures/trip-stock
```

Every run ends in a review sheet: before and after, the verdict, why, and the keywords it wrote.

<p align="center"><img src="docs/review.jpg" width="720" alt="stockroom review sheet: a photo marked SUBMIT 6/10 with its title, edits, QA numbers and 49 keywords."></p>

## What you get

| File | What it is |
|---|---|
| `edited/` | Upload-ready JPEGs in sRGB, with title, keywords and caption embedded (IPTC/XMP) and the camera EXIF kept |
| `adobe_stock.csv` | Bulk metadata for Adobe Stock's CSV upload, covering only the photos marked *submit* |
| `review.html` | Before and after for every photo, with its verdict, score, edits, QA numbers and keywords |
| `results.json` | Everything above, machine-readable |

## What it does to each photo

1. **Loads it right.** JPEG, HEIC and RAW (DNG, CR2/CR3, NEF, ARW, RAF) are all read, with EXIF orientation honoured. iPhone Display P3 is converted to the sRGB Adobe requires.
2. **Levels it.** Line detection finds the horizon or the verticals. It rotates only when the lines agree and the tilt looks like a mistake (0.3°–5°), then crops the empty corners.
3. **Edits like a careful human.** The edit is conservative:
   - black and white points;
   - a midtone lift for flat frames;
   - 30% local contrast;
   - a white-balance fix that leaves golden hour alone;
   - vibrance on dull photos, a saturation pull-back on photos already over-cooked by phone HDR;
   - denoise only when noise is measurable.

   Every step is capped, because "heavily edited" is a top refusal reason.
4. **Sizes it.** 48 MP phone files come down to 24 MP, which is the real detail and looks sharper at the 100% view reviewers use. Output stays within Adobe's 4–100 MP and 45 MB limits; anything under Alamy's 17 MB-open floor is flagged.
5. **Checks it like a reviewer.** It measures sharpness, noise and clipped highlights and shadows. It also finds near-duplicates across the batch, which Adobe refuses as "slight variations".
6. **Keywords it.** Claude looks at each photo and writes:
   - a title under 70 characters;
   - up to 49 keywords, strongest first (Adobe ranks on the first 10);
   - an Adobe category and an Alamy caption;
   - flags for recognisable people, logos and property-release risk;
   - a commercial score and a verdict: **submit**, **hold** or **reject**.
7. **Keeps private files out.** Filenames matching ID, headshot, passport, licence, badge or screenshot are never touched (`--exclude` to change).

Rules checked Dec 2 2026 against Adobe's contributor help pages (photo requirements, refusal reasons, titles and keywords) and Alamy's contributor QC pages. Both change, so re-check them each quarter.

## Setup

```bash
brew install exiftool
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python stockroom.py <folder> -o <out>
```

Keywording runs through the signed-in `claude` CLI, at about $0.03 per batch of six. If `ANTHROPIC_API_KEY` is set, it uses the API instead. `--no-ai` skips it, and you still get the edits and QA.

Set `STOCKROOM_AUTHOR="Your Name"` (or pass `--author`) to embed the creator name.

## Profile and dating photos

Same engine, pointed at photos of one person instead of stock.

| Tool | What it does |
|---|---|
| `screen.py items.json me --ref you.jpg` | First pass over a whole library: is it you, is it private, how good is it for a profile. Resumable. |
| `grade.py folder/` | Three independent vision raters (Photofeeler's attractive / trustworthy / confident scale) times a technical check on face size, sharpness and exposure. |
| `panel.py folder/` | Six simulated dating-app personas rate each photo and pick the one they'd want first. A simulation, not real people. |
| `enhance.py` | Real-ESRGAN upscale blended with Lanczos. Face restoration is off by default: GFPGAN visibly changed features even at 35%. |
| `beauty.py photos...` | Predicted face-attractiveness rating (1-5) per photo from a ResNet-50 trained on SCUT-FBP5500 (5,500 faces, ~60 human raters each; card reports r ~0.88). Face only: it can't see body, lens distortion or setting. |
| `touchup.py in.jpg out.jpg` | MediaPipe 478-point landmarks drive light and shading only: a jaw shadow, gentle face light, skin smoothing at 25% that skips eyes, brows and lips. Geometry never moves. |

What we learned building it:

- **The photo matters more than the face.** Ratings of one person vary across photos about half as much as they vary between people (Jenkins 2011, White 2017), and facial-ratio "looksmax" scores barely predict ratings. So the tools score the picture, not bone structure.
- **Swipe-likability is not the bar on curated apps.** Raters happily score a flash snapshot or a dog on a couch highly; Raya-style profiles want frames that look shot on purpose. Use the scores to rank, then pick by eye.
- **A set needs range, not six of the same.** One editorial lead, one daylight face, one real activity, one candid, one selfie at most. Six black-tie photos read as no personality.
- **Your best photos are rarely in one library.** Check the phone library, Google Photos face groups, Lightroom, old Instagram posts and photographer deliveries. The vision screener also misses younger versions of you, so look at old folders by eye.
- **Never reshape a face.** Warping a crop or running face restoration is the fastest way to look "off". Check every crop's aspect ratio.

## Good to know

- **Start from originals.** Phone JPEGs that already have heavy HDR baked in get held for "over-processed" no matter what. Start from untouched originals or ProRAW.
- **Alamy doesn't accept AI-generated images.** Keep generative fills out of anything going there.
- **Releases.** Anything with recognisable people or property needs a release. stockroom flags these and doesn't submit them.
- **Low memory?** On 8 GB Macs, run one batch at a time. `--max-mp` lowers the working size further if needed.

## License

MIT.
