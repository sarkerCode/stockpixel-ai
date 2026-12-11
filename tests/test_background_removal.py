"""Tests for offline background removal engine and batch window."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from stockpixel.config import (
    BG_MODE_AI,
    BG_MODE_AUTO,
    BG_MODE_PURE_WHITE,
    BG_MODE_SMART,
    BACKGROUND_MODES,
    bg_output_dir,
)
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.engine import ai_matting
from stockpixel.engine.ai_matting import MODNET_MODEL_PATH, _guided_filter
from stockpixel.engine.background_remover import (
    _looks_like_photo,
    detect_background_color,
    remove_background,
)
from stockpixel.ui.background_dialog import BackgroundBatchWorker, BackgroundDialog


def test_detect_background_color():
    """A uniform white image is detected as a white background."""
    img = Image.new("RGB", (100, 100), "white")
    assert detect_background_color(img) == (255, 255, 255)


def test_detect_background_color_smart_beats_border_subject():
    """Smart detection uses the whole image, not only edge-touching motifs."""
    img = Image.new("RGB", (200, 200), (245, 240, 225))
    draw = ImageDraw.Draw(img)
    for box in [
        (0, 70, 60, 130),
        (140, 70, 200, 130),
        (70, 0, 130, 60),
        (70, 140, 130, 200),
    ]:
        draw.rectangle(box, fill=(210, 40, 40))

    assert detect_background_color(img, mode=BG_MODE_SMART) == (245, 240, 225)


def test_detect_background_color_pure_white_mode_is_fixed():
    """Pure-white mode never guesses from the image content."""
    img = Image.new("RGB", (100, 100), (30, 90, 40))
    assert detect_background_color(img, mode=BG_MODE_PURE_WHITE) == (255, 255, 255)


def test_remove_background_uniform_white():
    """A subject on white becomes opaque RGBA while the background goes transparent."""
    img = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(img).ellipse([50, 50, 150, 150], fill=(220, 30, 40))

    out = remove_background(img, tolerance=32, feather=2, use_grabcut=True)
    arr = np.asarray(out)

    assert out.mode == "RGBA"
    assert arr[0, 0, 3] == 0
    assert arr[100, 100, 3] > 240
    assert abs(int(arr[100, 100, 0]) - 220) <= 5


def test_pure_white_mode_removes_near_white_without_haze():
    """Pure-white mode clears JPEG-whitened backgrounds while keeping artwork solid."""
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    arr[:, :] = [248, 246, 240]
    img = Image.fromarray(arr, mode="RGB")
    ImageDraw.Draw(img).ellipse([50, 50, 150, 150], fill=(30, 90, 60))

    out = remove_background(img, tolerance=32, feather=2, mode=BG_MODE_PURE_WHITE)
    alpha = np.asarray(out)[:, :, 3]

    assert out.mode == "RGBA"
    assert alpha[0, 0] == 0
    assert alpha[100, 100] == 255
    assert (alpha == 0).mean() > 0.7
    assert ((alpha > 0) & (alpha < 255)).mean() < 0.03


def test_smart_mode_preserves_existing_alpha_matte():
    """A source alpha matte is authoritative; black vector holes become solid."""
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    arr[:, :] = [168, 216, 184]  # large mint motif color
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([80, 50, 160, 130], fill=(200, 90, 70))

    rgba = np.dstack((np.asarray(img), np.full((200, 200), 255, dtype=np.uint8)))
    rgba[:70, :, :3] = 0  # black RGB under transparent vector-export holes
    rgba[:70, :, 3] = 0
    rgba[190:, :, :3] = 255  # white RGB under a genuine transparent area
    rgba[190:, :, 3] = 0
    img = Image.fromarray(rgba, mode="RGBA")

    out = remove_background(img, tolerance=32, feather=2, mode=BG_MODE_SMART)
    result = np.asarray(out)

    assert result[20, 100, 3] == 255  # black vector hole filled like Pixelcut
    assert result[195, 100, 3] == 0  # genuine transparency preserved
    assert result[100, 100, 3] == 255  # red motif preserved
    assert result[80, 20, 3] == 255  # mint motif preserved, not erased


def test_smart_mode_preserves_large_same_color_motif_on_dark_background():
    """Low-coverage colors are ambiguous; enclosed motifs must stay opaque."""
    dark = (62, 72, 36)
    img = Image.new("RGB", (300, 300), dark)
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 270, 270], fill=(220, 120, 50))
    draw.ellipse([95, 90, 205, 220], fill=dark)  # large enclosed same-color motif

    out = remove_background(img, tolerance=32, feather=1, mode=BG_MODE_SMART)
    result = np.asarray(out)

    assert result[5, 5, 3] == 0  # border-connected background removed
    assert result[150, 150, 3] == 255  # same-color motif preserved
    assert result[50, 50, 3] == 255  # distinct subject color preserved


def test_enclosed_background_color_is_removed():
    """Pixelcut-style removal also clears background-colored gaps inside patterns."""
    img = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 170, 170], fill=(220, 30, 40))
    draw.rectangle([80, 80, 120, 120], fill=(255, 255, 255))

    for use_grabcut in (False, True):
        out = remove_background(img, tolerance=32, feather=1, use_grabcut=use_grabcut)
        arr = np.asarray(out)

        assert arr[0, 0, 3] == 0, f"corner with grabcut={use_grabcut}"
        assert arr[100, 100, 3] == 0, f"enclosed white with grabcut={use_grabcut}"


def test_flat_color_pattern_is_not_destroyed():
    """Flat-color artwork on cream must keep every leaf; only cream gaps go clear."""
    img = Image.new("RGB", (400, 300), (245, 240, 225))
    draw = ImageDraw.Draw(img)
    colors = [(20, 60, 50), (200, 90, 60), (160, 205, 190)]
    for i in range(24):
        x, y = (i % 6) * 65, (i // 6) * 75
        draw.ellipse([x, y, x + 70, y + 70], fill=colors[i % 3])

    out = remove_background(img, tolerance=32, feather=1)
    arr = np.asarray(out)

    assert arr[0, 0, 3] == 0  # cream background removed

    for position, expected in (((35, 35), colors[0]), ((165, 35), colors[2])):
        x, y = position
        assert arr[y, x, 3] > 200  # subject pixel survived
        assert tuple(arr[y, x, :3]) == expected

    assert (arr[:, :, 3] == 255).mean() > 0.3  # large artwork area preserved


def test_large_flat_art_has_no_global_alpha_haze():
    """Large JPEG-like artwork must stay crisp, not become mostly semi-transparent."""
    rng = np.random.default_rng(7)
    base = np.array([247, 243, 237], dtype=np.int16)
    arr = base + rng.integers(-3, 4, size=(1200, 3400, 3), dtype=np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    colors = [(188, 156, 68), (76, 84, 52), (108, 124, 76)]
    for i in range(60):
        x, y = (i % 12) * 270, (i // 12) * 220
        draw.ellipse([x, y, x + 190, y + 150], fill=colors[i % 3])

    out = remove_background(img, tolerance=32, feather=2)
    alpha = np.asarray(out)[:, :, 3]

    assert (alpha == 0).mean() > 0.3  # cream removed
    assert (alpha == 255).mean() > 0.15  # solid artwork preserved
    # The old global feather left >40% of pixels partially transparent.
    assert ((alpha > 0) & (alpha < 255)).mean() < 0.03
    assert (alpha == 254).mean() < 0.005


def test_bg_output_dir_is_sibling_of_upscaled(tmp_path: Path):
    """BG-Removed always sits beside the upscaled folder in the source folder."""
    upscaled = tmp_path / "upscaled"
    upscaled.mkdir()
    assert bg_output_dir(upscaled / "art_upscaled.png") == tmp_path / "BG-Removed"
    assert bg_output_dir(tmp_path / "art.png") == tmp_path / "BG-Removed"


def test_background_batch_writes_to_bg_removed(qtbot, tmp_path: Path):
    """Batch background removal saves into the auto-created BG-Removed folder."""
    source = tmp_path / "art.png"
    Image.new("RGB", (80, 80), "white").save(source)

    worker = BackgroundBatchWorker(
        jobs=[(source, source.name)], tolerance=32, feather=1, use_grabcut=False
    )
    with qtbot.waitSignal(worker.finished, timeout=15000):
        worker.start()

    assert (tmp_path / "BG-Removed" / "art_nobg.png").exists()


def test_background_batch_does_not_overwrite_existing_output(qtbot, tmp_path: Path):
    """Existing *_nobg.png files receive a numeric suffix instead of being replaced."""
    source = tmp_path / "art.png"
    Image.new("RGB", (80, 80), "white").save(source)
    out_dir = tmp_path / "BG-Removed"
    out_dir.mkdir()
    (out_dir / "art_nobg.png").write_bytes(b"original")

    worker = BackgroundBatchWorker(
        jobs=[(source, source.name)],
        tolerance=32,
        feather=1,
        mode=BG_MODE_PURE_WHITE,
    )
    with qtbot.waitSignal(worker.finished, timeout=15000):
        worker.start()

    assert (out_dir / "art_nobg_1.png").exists()
    assert (out_dir / "art_nobg.png").read_bytes() == b"original"


def _make_queue(tmp_path: Path) -> QueueManager:
    manager = QueueManager()
    for name in ("a.png", "b.png"):
        path = tmp_path / name
        Image.new("RGB", (60, 60), "white").save(path)
        manager.add_file(path)
    return manager


def test_background_dialog_initialization(qapp, tmp_path: Path):
    """The window lists every queued image, all checked, ready for one-click start."""
    manager = _make_queue(tmp_path)
    dialog = BackgroundDialog(manager.items[0], manager)

    assert dialog.table.rowCount() == 2
    assert dialog._selected_count() == 2
    assert dialog.btn_start.isEnabled()
    assert dialog.btn_bulk is dialog.btn_start
    assert dialog._batch_worker is None

    modes = [dialog.combo_mode.itemData(i) for i in range(dialog.combo_mode.count())]
    assert set(modes) == {BG_MODE_AUTO, BG_MODE_SMART, BG_MODE_PURE_WHITE, BG_MODE_AI}
    assert dialog.combo_mode.currentData() == BG_MODE_AUTO


def test_background_batch_button_enabled_for_queue(qapp, tmp_path: Path):
    """The primary start button replaces the old hidden bulk button."""
    manager = _make_queue(tmp_path)
    dialog = BackgroundDialog(manager.items[0], manager)

    assert dialog.btn_bulk.isEnabled()
    assert dialog.btn_bulk.text().startswith("▶")
    assert len(BACKGROUND_MODES) == 4


def test_background_dialog_batches_only_selected_images(
    qapp, qtbot, monkeypatch, tmp_path: Path
):
    """One click processes all checked images and skips unchecked ones."""
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    manager = _make_queue(tmp_path)
    dialog = BackgroundDialog(manager.items[0], manager)
    dialog.table.item(1, BackgroundDialog.COL_CHECK).setCheckState(Qt.Unchecked)
    dialog.combo_mode.setCurrentIndex(dialog.combo_mode.findData(BG_MODE_PURE_WHITE))

    dialog._on_start()
    worker = dialog._batch_worker
    assert worker.mode == BG_MODE_PURE_WHITE
    if worker.isRunning():
        with qtbot.waitSignal(worker.finished, timeout=15000):
            pass
    else:
        worker.wait(15000)

    out_dir = tmp_path / "BG-Removed"
    assert (out_dir / "a_nobg.png").exists()
    assert not (out_dir / "b_nobg.png").exists()
    assert "1 PNG" in dialog.lbl_status.text()

def test_pure_white_mode_removes_drop_shadow():
    """Pure-white mode removes neutral drop shadows; Smart keeps them."""
    img = Image.new("RGB", (300, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([120, 70, 220, 150], fill=(205, 205, 205))  # offset shadow
    draw.ellipse([100, 50, 200, 130], fill=(220, 60, 80))  # pink subject on top

    pure = np.asarray(
        remove_background(img, tolerance=32, feather=2, mode=BG_MODE_PURE_WHITE)
    )
    # Shadow-only crescent pixel (right of the subject, inside shadow ellipse)
    assert pure[128, 195, 3] == 0  # shadow fully removed
    assert pure[90, 150, 3] == 255  # subject preserved

    smart = np.asarray(
        remove_background(img, tolerance=32, feather=2, mode=BG_MODE_SMART)
    )
    assert smart[128, 195, 3] > 150  # Smart mode leaves shadows untouched


def test_smart_solidifies_tinted_white_petal():
    """Tinted near-white petals enclosed by shading stay opaque (Pixelcut parity)."""
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    for dx, dy in [(0, 0), (55, 10), (-55, 10), (25, -45), (-25, -45)]:
        draw.ellipse(
            [150 + dx - 38, 150 + dy - 24, 150 + dx + 38, 150 + dy + 24],
            fill=(248, 250, 253),
            outline=(196, 212, 230),
            width=3,
        )
    draw.ellipse([134, 134, 166, 166], fill=(245, 200, 40))

    out = np.asarray(remove_background(img, tolerance=32, feather=2))
    assert out[160, 205, 3] > 200  # right petal interior
    assert out[150, 150, 3] == 255  # flower center
    assert out[20, 20, 3] == 0  # surrounding white background


def test_smart_keeps_cream_envelope_opaque_on_white():
    """A cream envelope is subject, not background, on a white canvas."""
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([150, 130, 450, 350], fill=(243, 234, 211), outline=(205, 185, 140), width=3)
    draw.line([150, 350, 300, 220], fill=(205, 185, 140), width=3)
    draw.line([450, 350, 300, 220], fill=(205, 185, 140), width=3)
    draw.ellipse([240, 60, 360, 180], fill=(220, 60, 80))
    draw.ellipse([120, 80, 240, 170], fill=(60, 140, 70))

    out = np.asarray(remove_background(img, tolerance=32, feather=2))
    assert out[300, 300, 3] > 200  # envelope interior solid
    assert out[120, 300, 3] == 255  # bouquet flower preserved
    assert out[30, 30, 3] == 0  # outer white removed


def test_smart_keeps_wreath_center_transparent():
    """A wreath ring stays opaque while its enclosed center stays transparent."""
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([180, 60, 420, 340], outline=(70, 110, 60), width=22)
    draw.ellipse([393, 188, 417, 212], fill=(220, 60, 80))

    out = np.asarray(remove_background(img, tolerance=32, feather=2))
    assert out[200, 300, 3] == 0  # wreath center is background
    assert out[65, 300, 3] == 255  # ring preserved


def test_auto_mode_keeps_scattered_pattern_opaque():
    """Auto must not route scattered flat patterns to the AI matting model."""
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    centers = [(60, 60), (170, 90), (300, 70), (90, 190), (220, 170), (340, 230)]
    colors = [(220, 60, 80), (60, 140, 70), (240, 180, 40), (90, 120, 220)]
    for i, (cx, cy) in enumerate(centers):
        draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=colors[i % len(colors)])

    out = np.asarray(remove_background(img, tolerance=32, feather=2, mode=BG_MODE_AUTO))
    for cx, cy in centers:
        assert out[cy, cx, 3] > 200
    assert out[10, 10, 3] == 0


def test_ai_mode_falls_back_when_model_fails(monkeypatch):
    """A failing/unavailable AI model must never produce an empty image."""
    def _boom(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(ai_matting, "predict_alpha", _boom)
    img = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(img).ellipse([90, 90, 210, 210], fill=(220, 60, 80))

    out = np.asarray(remove_background(img, tolerance=32, feather=2, mode=BG_MODE_AI))
    assert out[150, 150, 3] == 255
    assert out[10, 10, 3] == 0


def test_guided_filter_sharpens_alpha_at_guide_edge():
    """Guided filtering pulls a smooth alpha ramp onto the guide's true edge."""
    guide = np.zeros((100, 100), dtype=np.float32)
    guide[:, 50:] = 1.0
    xs = np.tile(np.arange(100, dtype=np.float32), (100, 1))
    p = np.clip((xs - 45.0) / 20.0, 0.0, 1.0).astype(np.float32)

    q = _guided_filter(guide, p, radius_px=4, eps=1e-4)
    assert float(q[50, 49]) < float(p[50, 49]) - 0.04  # pushed down pre-edge
    assert float(q[50, 51]) > float(p[50, 51]) + 0.04  # pushed up post-edge


def test_looks_like_photo_router():
    """Fabricated photo texture routes to AI; scattered discs stay artwork."""
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    dist_photo = np.zeros((200, 200), dtype=np.float32)
    dist_photo[:, 100:] = 90
    dist_photo[60:140, 60:140] = 150
    assert _looks_like_photo(photo, dist_photo, radius=10.0, edge_width=10.0) is True

    pattern_img = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(pattern_img)
    dist_pattern = np.zeros((200, 200), dtype=np.float32)
    yy, xx = np.mgrid[0:200, 0:200]
    for cx, cy in [(40, 40), (120, 60), (60, 140), (160, 160)]:
        draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(220, 60, 80))
        dist_pattern[(xx - cx) ** 2 + (yy - cy) ** 2 <= 18**2] = 100
    assert _looks_like_photo(np.asarray(pattern_img), dist_pattern, 10.0, 10.0) is False


def test_ai_matting_real_model_smoke():
    """Bundled MODNet segments a salient red subject on white (skipped if absent)."""
    import pytest

    if not MODNET_MODEL_PATH.is_file():
        pytest.skip("MODNet model not bundled")
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).ellipse([120, 80, 280, 220], fill=(220, 60, 80))

    alpha = ai_matting.predict_alpha(np.asarray(img), feather=2)
    assert float(alpha[150, 200]) > 0.8
    assert float(alpha[10, 10]) < 0.2
