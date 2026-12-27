"""convert_wider.py testleri (gerçek WIDER FACE dosyası gerektirmez)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convert_wider import main, parse_wider, to_annotations  # noqa: E402

SAMPLE = """0--Parade/a.jpg
2
449 330 122 149 0 0 0 0 0 0
10 20 8 8 2 0 0 0 0 0
0--Parade/empty.jpg
0
0 0 0 0 0 0 0 0 0 0
1--Handshaking/b.jpg
1
5 5 50 60 0 0 0 1 0 0
""".splitlines()


def test_parse_wider_reads_boxes_and_zero_face_images():
    items = parse_wider(SAMPLE)
    assert [i["file"] for i in items] == ["0--Parade/a.jpg", "0--Parade/empty.jpg", "1--Handshaking/b.jpg"]
    assert items[0]["boxes"] == [[449, 330, 122, 149], [10, 20, 8, 8]]
    assert items[1]["boxes"] == []
    assert items[2]["invalid"] == [True]


def test_to_annotations_filters_small_and_invalid_faces():
    ann = to_annotations(parse_wider(SAMPLE), min_face=30)
    assert ann == [{"file": "0--Parade/a.jpg", "boxes": [[449, 330, 122, 149]]}]


def test_to_annotations_keep_options_and_limit():
    items = parse_wider(SAMPLE)
    ann = to_annotations(items, drop_invalid=False, keep_empty=True)
    assert [a["file"] for a in ann] == ["0--Parade/a.jpg", "0--Parade/empty.jpg", "1--Handshaking/b.jpg"]
    assert len(to_annotations(items, drop_invalid=False, limit=1)) == 1


def test_parse_wider_reports_truncated_file():
    with pytest.raises(ValueError, match="erken bitti"):
        parse_wider(["x.jpg", "2", "1 2 3 4 0 0 0 0 0 0"])


def test_main_writes_json_that_evaluate_can_load(tmp_path):
    from evaluate import load_annotations

    gt = tmp_path / "gt.txt"
    gt.write_text("\n".join(SAMPLE), encoding="utf-8")
    out = tmp_path / "out" / "wider.json"
    main(["--gt", str(gt), "--output", str(out), "--min-face", "30"])
    assert load_annotations(str(out)) == json.loads(out.read_text(encoding="utf-8"))
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 1
