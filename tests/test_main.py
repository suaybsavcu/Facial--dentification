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
