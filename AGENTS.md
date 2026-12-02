# stockroom: agent notes

Folder of photos in; stock-ready JPEGs, metadata and verdicts out. Python 3.12, OpenCV, Pillow, exiftool, Claude.

## Commands
- Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt` (plus `brew install exiftool`).
- Run: `.venv/bin/python stockroom.py <folder> -o <out> [--no-ai] [--max-mp 24] [--author NAME]`.
- Re-running with the same `-o` reuses `<out>/.cache` per photo (crash-safe), so only keywording and the reports re-run. Delete `.cache` after changing the edit code.

## How it's built
- Load (P3 to sRGB), then level (Hough, rotate only on agreement), then tone (capped), then QA (sharpness, noise, clipping, dHash duplicates), then the vision pass, then exiftool embed, the CSV and review.html.
- Vision batches copy images to a temp dir as a01.jpg... and call `claude -p --setting-sources project`. Without that flag a user's own Claude hooks fire inside the headless call and derail it. Paths with spaces or brackets also broke batches before the temp-dir step.

## Rules that matter
- Adobe: JPEG sRGB, 4–100 MP, 45 MB max, up to 49 keywords (first 10 rank), title under 70 characters, no brands or names. Alamy: over 17 MB open, no AI-generated images, valid camera EXIF.
- Never process ID or document photos; `--exclude` defaults protect against that. Never submit photos on the user's behalf: submission is theirs.
