"""main.py için testler (kamera gerekmez, repo'daki ornek1.png kullanılır)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main  # noqa: E402

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def cascade():
    return main.load_cascade(os.path.join(ROOT, main.DEFAULT_CASCADE))


def test_missing_cascade_falls_back_to_opencv_builtin():
    builtin = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.isfile(builtin):
        assert not main.load_cascade("yok_boyle_bir_dosya.xml").empty()
    else:  # bazı OpenCV paketleri cascade dosyalarını içermez
        with pytest.raises(RuntimeError):
            main.load_cascade("yok_boyle_bir_dosya.xml")


def test_invalid_cascade_raises(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<opencv_storage></opencv_storage>")
    with pytest.raises(RuntimeError):
        main.load_cascade(str(bad))


def test_blank_image_has_no_faces(cascade):
    assert main.detect_faces(np.zeros((240, 320, 3), dtype=np.uint8), cascade) == []


def test_sample_image_faces_are_inside_frame(cascade):
    img = cv2.imread(os.path.join(ROOT, "ornek1.png"))
    faces = main.detect_faces(img, cascade)
    assert len(faces) >= 1
    h, w = img.shape[:2]
    for x, y, fw, fh in faces:
        assert 0 <= x and 0 <= y and x + fw <= w and y + fh <= h


def test_run_image_writes_output(cascade, tmp_path):
    out = tmp_path / "sonuc.png"
    n = main.run_image(os.path.join(ROOT, "ornek1.png"), cascade, str(out))
    assert n >= 1 and out.exists()


def test_blur_faces_changes_only_face_region():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    original = frame.copy()
    main.blur_faces(frame, [(20, 30, 40, 40)], kernel=10)  # çift kernel tek sayıya yuvarlanır
    assert not np.array_equal(frame[30:70, 20:60], original[30:70, 20:60])
    outside = np.ones(frame.shape[:2], dtype=bool)
    outside[30:70, 20:60] = False
    assert np.array_equal(frame[outside], original[outside])


def test_blur_faces_clips_boxes_outside_image():
    frame = np.full((50, 50, 3), 128, dtype=np.uint8)
    frame[0:5, 0:5] = 255
    main.blur_faces(frame, [(-10, -10, 20, 20), (60, 60, 10, 10)])  # ikinci kutu tamamen dışarıda
    assert frame.shape == (50, 50, 3)
    with pytest.raises(ValueError):
        main.blur_faces(frame, [], kernel=0)


class _FakeEyeCascade:
    """Records the ROI it receives and returns fixed boxes in ROI coordinates."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.roi_shapes = []

    def detectMultiScale(self, roi, **kwargs):
        self.roi_shapes.append(roi.shape)
        return self.boxes


def test_detect_eyes_searches_upper_half_and_offsets_to_frame():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    fake = _FakeEyeCascade([(5, 6, 10, 10), (40, 6, 12, 12), (20, 20, 4, 4)])
    eyes = main.detect_eyes(frame, [(50, 60, 80, 80)], fake, max_per_face=2)
    assert fake.roi_shapes == [(40, 80)]  # upper half of the 80x80 face
    # two largest eyes kept, shifted by the face origin (50, 60)
    assert eyes == [(90, 66, 12, 12), (55, 66, 10, 10)]


def test_detect_eyes_skips_faces_outside_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    fake = _FakeEyeCascade([(0, 0, 5, 5)])
    assert main.detect_eyes(frame, [(150, 150, 20, 20)], fake) == []
    assert fake.roi_shapes == []


def test_builtin_eye_cascade_loads():
    if not os.path.isfile(os.path.join(cv2.data.haarcascades, main.EYE_CASCADE)):
        pytest.skip("OpenCV paketi göz cascade dosyasını içermiyor")
    eye = main.load_eye_cascade()
    assert main.detect_eyes(np.zeros((120, 120, 3), dtype=np.uint8), [(10, 10, 100, 100)], eye) == []


def test_missing_eye_cascade_raises():
    with pytest.raises(RuntimeError):
        main.load_eye_cascade("yok_boyle_goz.xml")


@pytest.mark.parametrize("text, expected", [("40", (40, 40)), ("40x60", (40, 60)), ("40X60", (40, 60))])
def test_parse_min_size_accepts_square_and_rectangle(text, expected):
    assert main.parse_min_size(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "0", "-5", "40x", "10x20x30", "40x0"])
def test_parse_min_size_rejects_invalid(text):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        main.parse_min_size(text)


@pytest.mark.parametrize("text, expected", [("1.1", 1.1), ("1.3", 1.3), ("2", 2.0)])
def test_parse_scale_factor_accepts_values_above_one(text, expected):
    assert main.parse_scale_factor(text) == expected


@pytest.mark.parametrize("text", ["1", "1.0", "0.9", "-1.2", "abc", "", "nan"])
def test_parse_scale_factor_rejects_values_opencv_cannot_use(text):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        main.parse_scale_factor(text)


def test_parse_min_neighbors_accepts_zero_and_positive():
    assert main.parse_min_neighbors("0") == 0
    assert main.parse_min_neighbors("6") == 6


@pytest.mark.parametrize("text", ["-1", "2.5", "abc", ""])
def test_parse_min_neighbors_rejects_invalid(text):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        main.parse_min_neighbors(text)


@pytest.mark.parametrize("script", ["main.py", "evaluate.py"])
def test_cli_rejects_scale_factor_of_one_before_running_opencv(script):
    import subprocess
    import sys

    args = [sys.executable, os.path.join(ROOT, script), "--scale-factor", "1.0"]
    if script == "evaluate.py":
        args += ["--annotations", "yok.json", "--image-dir", "."]
    else:
        args += ["--image", os.path.join(ROOT, "ornek1.png"), "--output", "unused.png"]
    proc = subprocess.run(args, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 2  # argparse kullanım hatası, cv2.error değil
    assert "scale-factor" in proc.stderr


def test_min_size_filters_out_smaller_detections(cascade):
    img = cv2.imread(os.path.join(ROOT, "ornek1.png"))
    faces = main.detect_faces(img, cascade)
    assert faces
    smallest = min(min(w, h) for _, _, w, h in faces)
    bigger = main.detect_faces(img, cascade, min_size=(smallest + 1, smallest + 1))
    assert all(w > smallest and h > smallest for _, _, w, h in bigger)
    h, w = img.shape[:2]
    assert main.detect_faces(img, cascade, min_size=(w + 1, h + 1)) == []


def _write_video(path, frames, fps=12.0):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        pytest.skip("Bu OpenCV kurulumu mp4v video yazamıyor")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_run_stream_writes_annotated_video_with_same_frames_and_fps(cascade, tmp_path, monkeypatch):
    sample = cv2.imread(os.path.join(ROOT, "ornek1.png"))
    sample = cv2.resize(sample, (sample.shape[1] // 2 * 2, sample.shape[0] // 2 * 2))
    blank = np.zeros_like(sample)
    src, out = tmp_path / "girdi.mp4", tmp_path / "cikti.mp4"
    _write_video(src, [sample, blank, sample])
    monkeypatch.setattr(cv2, "imshow", lambda *a: pytest.fail("--output ile pencere açılmamalı"))

    stats = main.run_stream(str(src), cascade, output=str(out))

    assert stats["frames"] == 3
    assert stats["frames_with_faces"] <= 2  # boş karede yüz olamaz
    result = cv2.VideoCapture(str(out))
    assert result.isOpened()
    assert int(result.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert result.get(cv2.CAP_PROP_FPS) == pytest.approx(12.0, abs=0.5)
    assert int(result.get(cv2.CAP_PROP_FRAME_WIDTH)) == sample.shape[1]
    result.release()


def test_open_video_writer_falls_back_to_30_fps(tmp_path):
    out = tmp_path / "v.mp4"
    writer = main.open_video_writer(str(out), 0.0, (64, 48))
    for _ in range(2):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    assert cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FPS) == pytest.approx(30.0, abs=0.5)


def test_run_stream_missing_source_exits(cascade, tmp_path):
    with pytest.raises(SystemExit):
        main.run_stream(str(tmp_path / "yok.mp4"), cascade, output=str(tmp_path / "o.mp4"))


def test_read_image_supports_turkish_file_names(tmp_path):
    path = tmp_path / "yüz_şğıİ.png"
    cv2.imencode(".png", np.full((8, 6, 3), 200, np.uint8))[1].tofile(str(path))
    assert main.read_image(str(path)).shape == (8, 6, 3)


def test_read_image_returns_none_for_missing_or_invalid_files(tmp_path):
    broken = tmp_path / "bozuk.png"
    broken.write_bytes(b"resim degil")
    empty = tmp_path / "bos.png"
    empty.write_bytes(b"")
    assert [main.read_image(str(p)) for p in (tmp_path / "yok.png", broken, empty)] == [None] * 3


def test_write_image_round_trips_and_reports_failures(tmp_path):
    frame = np.full((8, 6, 3), 90, np.uint8)
    target = tmp_path / "sonuç.png"
    main.write_image(str(target), frame)
    assert (main.read_image(str(target)) == frame).all()
    for bad in (tmp_path / "yok" / "a.png", tmp_path / "uzantisiz", tmp_path / "a.xyz"):
        with pytest.raises(SystemExit, match="kaydedilemedi"):
            main.write_image(str(bad), frame)


def test_broken_eye_cascade_gives_a_clear_error(tmp_path):
    broken = tmp_path / "goz.xml"
    broken.write_text("<bozuk", encoding="utf-8")
    with pytest.raises(RuntimeError, match="yüklenemedi"):
        main.load_eye_cascade(str(broken))


def test_detect_smiles_searches_lower_half_and_keeps_largest():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    fake = _FakeEyeCascade([(5, 6, 20, 8), (10, 10, 30, 12)])
    smiles = main.detect_smiles(frame, [(50, 60, 80, 80)], fake)
    assert fake.roi_shapes == [(40, 80)]  # lower half of the 80x80 face
    # only the largest box, shifted by (50, 60 + 40)
    assert smiles == [(60, 110, 30, 12)]


def test_detect_smiles_returns_nothing_for_non_smiling_face():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    assert main.detect_smiles(frame, [(10, 10, 80, 80)], _FakeEyeCascade([])) == []


def test_builtin_smile_cascade_loads():
    if not os.path.isfile(os.path.join(cv2.data.haarcascades, main.SMILE_CASCADE)):
        pytest.skip("OpenCV paketi gülümseme cascade dosyasını içermiyor")
    smile = main.load_smile_cascade()
    assert main.detect_smiles(np.zeros((120, 120, 3), dtype=np.uint8), [(10, 10, 100, 100)], smile) == []


def test_missing_smile_cascade_raises():
    with pytest.raises(RuntimeError, match="--smile-cascade"):
        main.load_smile_cascade("yok_boyle_gulumseme.xml")


def test_run_image_boxes_json_matches_evaluate_format(cascade, tmp_path, monkeypatch):
    from evaluate import load_annotations

    # --output olmadan pencere açılmamalı (headless etiketleme)
    monkeypatch.setattr(main.cv2, "imshow", lambda *a: pytest.fail("pencere açılmamalı"))
    out = tmp_path / "etiket" / "ornek1.json"
    n = main.run_image(os.path.join(ROOT, "ornek1.png"), cascade, None, boxes_json=str(out))
    items = load_annotations(str(out))
    assert items[0]["file"] == "ornek1.png"
    assert len(items[0]["boxes"]) == n >= 1
    assert all(isinstance(v, int) for box in items[0]["boxes"] for v in box)


def test_write_boxes_json_handles_no_faces(tmp_path):
    out = tmp_path / "bos.json"
    main.write_boxes_json(str(out), "klasor/bos.jpg", [])
    assert out.read_text(encoding="utf-8").count('"boxes": []') == 1


def test_to_gray_equalize_modes_stretch_low_contrast():
    # Loş, düşük kontrastlı görüntü: değerler 100-119 arasında.
    rng = np.random.default_rng(0)
    dim = rng.integers(100, 120, size=(64, 64, 3), dtype=np.uint8)
    plain = main.to_gray(dim)
    assert plain.shape == (64, 64) and plain.dtype == np.uint8
    assert np.array_equal(plain, cv2.cvtColor(dim, cv2.COLOR_BGR2GRAY))
    for mode in ("hist", "clahe"):
        out = main.to_gray(dim, mode)
        assert out.shape == plain.shape and out.dtype == np.uint8
        assert int(out.max()) - int(out.min()) > int(plain.max()) - int(plain.min())


def test_to_gray_accepts_gray_input_and_rejects_unknown_mode():
    gray = np.full((10, 10), 50, dtype=np.uint8)
    assert np.array_equal(main.to_gray(gray), gray)
    with pytest.raises(ValueError):
        main.to_gray(gray, "gamma")


def test_detect_faces_with_equalize_runs_on_sample(cascade):
    img = cv2.imread(os.path.join(ROOT, "ornek1.png"))
    h, w = img.shape[:2]
    for mode in main.EQUALIZE_MODES:
        for x, y, fw, fh in main.detect_faces(img, cascade, equalize=mode):
            assert 0 <= x and 0 <= y and x + fw <= w and y + fh <= h
    assert main.detect_faces_scored(np.zeros((120, 120, 3), dtype=np.uint8), cascade, equalize="clahe") == []
