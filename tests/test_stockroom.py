"""The edit, checked on pictures drawn here, so no photo and no key is needed.  python -m pytest"""
import json, subprocess, sys
from pathlib import Path

import cv2, numpy as np, pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import stockroom as s  # noqa: E402


def scene(deg=0.0, w=2600, h=1800):
    """Sea under a sky that brightens toward the sun, the horizon tilted by deg, and glints for the sharpness check."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    below = np.clip((yy - h * 0.55 - (xx - w / 2) * np.tan(np.radians(deg))) / 2.4 + 0.5, 0, 1)[..., None]
    x = (below * (0.10, 0.25, 0.35) + (1 - below) * (0.55, 0.65, 0.80)).astype(np.float32)
    x *= (0.8 + 0.25 * xx / w)[..., None]
    x += rng.normal(0, 0.004, (h, w, 1)).astype(np.float32)
    for cx, cy in rng.integers((100, int(h * 0.75)), (w - 100, h - 60), (60, 2)):
        cv2.circle(x, (int(cx), int(cy)), 14, (0.8, 0.8, 0.7), -1)
    return x.clip(0, 1)


@pytest.mark.parametrize("deg", [-2.5, -0.75, 0.5, 1.0, 3.0])
def test_a_tilted_horizon_is_found_and_leveled(deg):
    x = scene(deg)
    found, _ = s.level_angle(x)
    assert found == pytest.approx(deg, abs=0.1)
    assert s.level_angle(s.rotate_crop(x, found))[0] == 0


def test_a_level_frame_and_a_steep_one_are_left_alone():
    assert s.level_angle(scene(0))[0] == 0
    assert s.level_angle(scene(5.6))[0] == 0


def test_a_picture_with_no_horizon_is_never_turned():
    rng = np.random.default_rng(1)
    x = np.full((1200, 1600, 3), 0.5, np.float32)
    for _ in range(500):
        c, r = rng.integers((0, 0), (1600, 1200)), rng.integers(6, 60, 2)
        cv2.ellipse(x, tuple(map(int, c)), tuple(map(int, r)), float(rng.integers(180)), 0, 360, (float(rng.random()),) * 3, -1)
    assert s.level_angle(x)[0] == 0


def test_blown_highlights_are_counted():
    x = scene()
    x[: x.shape[0] // 10] = 1
    assert s.clipping(x)[0] == pytest.approx(10, abs=0.5)


def test_the_whole_run_without_ai(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    for name, x in {"sea": scene(2), "sea_darker": scene(2) * 0.97, "small": scene(0, 1200, 800), "passport": scene(0)}.items():
        cv2.imwrite(str(src / f"{name}.jpg"), (x[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "stockroom.py"), str(src), "-o", str(out), "--no-ai"], check=True)
    rows = {r["name"]: r for r in json.loads((out / "results.json").read_text())}
    assert set(rows) == {"sea", "sea_darker", "small"}, "an ID photo is never touched"
    assert rows["sea_darker"]["dupe_of"] == "sea"
    assert rows["small"]["verdict"] == "reject", "under Adobe's 4 MP"
    assert all(r["verdict"] != "submit" for r in rows.values()), "nothing is sent on without a review"
    assert (out / "review.html").exists() and len(list((out / "edited").glob("*.jpg"))) == 3
