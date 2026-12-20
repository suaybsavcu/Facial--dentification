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


def test_min_size_filters_out_smaller_detections(cascade):
    img = cv2.imread(os.path.join(ROOT, "ornek1.png"))
    faces = main.detect_faces(img, cascade)
    assert faces
    smallest = min(min(w, h) for _, _, w, h in faces)
    bigger = main.detect_faces(img, cascade, min_size=(smallest + 1, smallest + 1))
    assert all(w > smallest and h > smallest for _, _, w, h in bigger)
    h, w = img.shape[:2]
    assert main.detect_faces(img, cascade, min_size=(w + 1, h + 1)) == []
