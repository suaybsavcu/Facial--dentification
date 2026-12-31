"""evaluate.py için testler (IoU, eşleştirme, metrikler, uçtan uca çalıştırma)."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluate import (  # noqa: E402
    bootstrap_metrics,
    COLOR_FN, COLOR_FP, COLOR_TP, draw_errors, evaluate, iou, load_annotations, match_boxes,
    match_pairs, summarize, worst_images,
)


def test_iou_identical_disjoint_and_partial():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    # 5x10 kesişim / (100 + 100 - 50)
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_match_boxes_counts_tp_fp_fn():
    gts = [(0, 0, 10, 10), (50, 50, 10, 10)]
    preds = [(1, 1, 10, 10), (100, 100, 10, 10)]
    assert match_boxes(preds, gts, iou_threshold=0.5) == (1, 1, 1)


def test_each_ground_truth_matches_only_once():
    gts = [(0, 0, 10, 10)]
    preds = [(0, 0, 10, 10), (1, 0, 10, 10)]
    assert match_boxes(preds, gts) == (1, 1, 0)


def test_empty_inputs():
    assert match_boxes([], [(0, 0, 10, 10)]) == (0, 0, 1)
    assert match_boxes([(0, 0, 10, 10)], []) == (0, 1, 0)
    assert summarize(0, 0, 0)["f1"] == 0.0


def test_summarize_values():
    m = summarize(tp=8, fp=2, fn=8)
    assert m["precision"] == pytest.approx(0.8)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 * 0.8 * 0.5 / 1.3)


def test_load_annotations_validates_format(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"file": "a.jpg", "boxes": [[1, 2, 3]]}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_annotations(str(bad))


def test_evaluate_on_blank_image_counts_missed_faces(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import main

    cv2.imwrite(str(tmp_path / "bos.png"), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [{"file": "bos.png", "boxes": [[10, 10, 40, 40]]}, {"file": "yok.png", "boxes": []}]
    cascade = main.load_cascade(os.path.join(ROOT, main.DEFAULT_CASCADE))
    metrics = evaluate(annotations, str(tmp_path), cascade)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (0, 0, 1)
    assert metrics["images"] == 1 and metrics["skipped"] == ["yok.png"]


class _FakeCascade:
    """minNeighbors >= 5 ise yüzü bulur; scaleFactor < 1.2 ise fazladan yanlış kutu ekler."""

    def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
        boxes = [(10, 10, 40, 40)] if minNeighbors >= 5 else []
        if scaleFactor < 1.2:
            boxes.append((70, 70, 30, 30))
        return boxes


def test_sweep_ranks_settings_by_f1(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from evaluate import sweep

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [{"file": "a.png", "boxes": [[10, 10, 40, 40]]}]
    results = sweep(annotations, str(tmp_path), _FakeCascade(), [1.1, 1.3], [3, 5])
    assert len(results) == 4
    best = results[0]
    assert (best["scale_factor"], best["min_neighbors"]) == (1.3, 5)
    assert best["f1"] == pytest.approx(1.0)
    assert [r["f1"] for r in results] == sorted((r["f1"] for r in results), reverse=True)


def test_sweep_passes_min_size_to_detector(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from evaluate import sweep

    seen = []

    class _RecordingCascade(_FakeCascade):
        def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
            seen.append(tuple(minSize))
            return super().detectMultiScale(gray, scaleFactor, minNeighbors, minSize)

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [{"file": "a.png", "boxes": [[10, 10, 40, 40]]}]
    sweep(annotations, str(tmp_path), _RecordingCascade(), [1.3], [3, 5], min_size=(48, 64))
    assert seen == [(48, 64), (48, 64)]


def test_sweep_rejects_invalid_scale_factor(tmp_path):
    from evaluate import sweep

    with pytest.raises(ValueError):
        sweep([], str(tmp_path), _FakeCascade(), [1.0], [5])


def test_matched_ious_returns_iou_per_true_positive():
    from evaluate import matched_ious

    gts = [(0, 0, 10, 10), (50, 50, 10, 10)]
    preds = [(0, 0, 10, 10), (55, 50, 10, 10), (100, 100, 10, 10)]
    assert matched_ious(preds, gts, iou_threshold=0.5) == [pytest.approx(1.0)]
    ious = matched_ious(preds, gts, iou_threshold=0.3)
    assert sorted(ious) == [pytest.approx(50 / 150), pytest.approx(1.0)]


class _ShiftedCascade:
    """Yüzü 5 piksel sağa kaymış olarak bulan sahte cascade."""

    def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
        return [(15, 10, 40, 40)]


def test_evaluate_reports_mean_iou_of_true_positives(tmp_path):
    cv2 = pytest.importorskip("cv2")

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [{"file": "a.png", "boxes": [[10, 10, 40, 40]]}]
    metrics = evaluate(annotations, str(tmp_path), _ShiftedCascade())
    assert metrics["tp"] == 1
    # 35x40 kesişim / (1600 + 1600 - 1400)
    assert metrics["mean_iou"] == pytest.approx(1400 / 1800)


def test_evaluate_mean_iou_is_none_without_true_positives(tmp_path):
    cv2 = pytest.importorskip("cv2")

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((120, 120, 3), dtype=np.uint8))
    metrics = evaluate([{"file": "a.png", "boxes": []}], str(tmp_path), _ShiftedCascade())
    assert metrics["mean_iou"] is None and metrics["fp"] == 1


def test_evaluate_reports_per_image_counts(tmp_path):
    cv2 = pytest.importorskip("cv2")

    for name in ("a.png", "b.png"):
        cv2.imwrite(str(tmp_path / name), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [
        {"file": "a.png", "boxes": [[10, 10, 40, 40]]},   # kaymış ama IoU>=0.5 -> TP
        {"file": "yok.png", "boxes": [[0, 0, 5, 5]]},     # okunamaz, atlanır
        {"file": "b.png", "boxes": []},                   # tespit FP olur
    ]
    metrics = evaluate(annotations, str(tmp_path), _ShiftedCascade())
    assert metrics["per_image"] == [
        {"file": "a.png", "tp": 1, "fp": 0, "fn": 0},
        {"file": "b.png", "tp": 0, "fp": 1, "fn": 0},
    ]


def test_worst_images_sorts_by_errors_and_skips_perfect():
    per_image = [
        {"file": "ok.png", "tp": 2, "fp": 0, "fn": 0},
        {"file": "x.png", "tp": 0, "fp": 1, "fn": 0},
        {"file": "y.png", "tp": 0, "fp": 1, "fn": 2},
    ]
    assert [r["file"] for r in worst_images(per_image, 5)] == ["y.png", "x.png"]
    assert [r["file"] for r in worst_images(per_image, 1)] == ["y.png"]


def test_match_pairs_returns_indices_and_iou():
    gts = [(0, 0, 10, 10), (50, 50, 10, 10)]
    preds = [(100, 100, 10, 10), (0, 0, 10, 10)]
    assert match_pairs(preds, gts) == [(1, 0, pytest.approx(1.0))]


def test_draw_errors_colors_tp_fp_and_missed_faces():
    pytest.importorskip("cv2")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    gts = [(10, 10, 20, 20), (60, 60, 20, 20)]          # ikincisi kaçırılıyor (FN)
    preds = [(10, 10, 20, 20), (60, 10, 20, 20)]        # ikincisi FP
    out = draw_errors(frame, preds, gts)
    assert frame.sum() == 0                              # orijinal değişmez
    assert tuple(out[10, 10]) == COLOR_TP
    assert tuple(out[10, 60]) == COLOR_FP
    assert tuple(out[60, 60]) == COLOR_FN


def test_save_errors_writes_only_images_with_errors(tmp_path):
    cv2 = pytest.importorskip("cv2")
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(img_dir / name), np.zeros((120, 120, 3), dtype=np.uint8))
    annotations = [
        {"file": "a.png", "boxes": [[10, 10, 40, 40]]},   # TP, hatasız
        {"file": "b.png", "boxes": []},                   # FP
    ]
    out_dir = tmp_path / "hatalar"
    evaluate(annotations, str(img_dir), _ShiftedCascade(), errors_dir=str(out_dir))
    assert sorted(p.name for p in out_dir.iterdir()) == ["b.png"]


def test_evaluate_loaded_reports_detection_time_per_image():
    pytest.importorskip("cv2")
    import time as _time

    from evaluate import evaluate_loaded

    class _SlowCascade(_FakeCascade):
        def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
            _time.sleep(0.01)
            return super().detectMultiScale(gray, scaleFactor, minNeighbors, minSize)

    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    loaded = [(frame, [(10, 10, 40, 40)]), (frame, [(10, 10, 40, 40)])]
    result = evaluate_loaded(loaded, _SlowCascade(), scale_factor=1.3, min_neighbors=5)
    assert result["ms_per_image"] >= 10.0
    assert evaluate_loaded([], _FakeCascade())["ms_per_image"] is None


def test_metrics_by_iou_drops_true_positives_at_stricter_thresholds():
    from evaluate import metrics_by_iou

    gts = [(0, 0, 10, 10)]
    preds = [(5, 0, 10, 10)]  # IoU = 50/150 ≈ 0.33
    rows = metrics_by_iou([(preds, gts)], [0.5, 0.3])
    assert [r["iou"] for r in rows] == [0.3, 0.5]
    assert (rows[0]["tp"], rows[0]["fp"], rows[0]["fn"]) == (1, 0, 0)
    assert (rows[1]["tp"], rows[1]["fp"], rows[1]["fn"]) == (0, 1, 1)
    with pytest.raises(ValueError):
        metrics_by_iou([(preds, gts)], [0.0])


def test_evaluate_loaded_reports_by_iou_from_single_detection_pass():
    pytest.importorskip("cv2")
    from evaluate import evaluate_loaded

    calls = []

    class _CountingCascade(_FakeCascade):
        def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
            calls.append(1)
            return [(14, 10, 40, 40)]  # etiketle IoU = 36*40 / (2*1600 - 1440) ≈ 0.82

    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    loaded = [(frame, [(10, 10, 40, 40)])]
    result = evaluate_loaded(loaded, _CountingCascade(), iou_levels=[0.5, 0.9])
    assert len(calls) == 1
    assert [r["f1"] for r in result["by_iou"]] == [1.0, 0.0]
    assert "by_iou" not in evaluate_loaded(loaded, _CountingCascade())


def test_face_size_and_recall_by_size_buckets():
    from evaluate import face_size, recall_by_size

    assert face_size((0, 0, 40, 40)) == pytest.approx(40.0)
    assert face_size((0, 0, 20, 80)) == pytest.approx(40.0)
    rows = recall_by_size([(30, False), (40, True), (60, True), (120, False)], (48, 96))
    assert [r["range"] for r in rows] == ["<48", "48-96", ">=96"]
    assert [(r["found"], r["faces"]) for r in rows] == [(1, 2), (1, 1), (0, 1)]
    assert rows[0]["recall"] == pytest.approx(0.5) and rows[2]["max"] is None
    assert recall_by_size([], (48,))[0]["recall"] is None


@pytest.mark.parametrize("edges", [(96, 48), (0, 48), (48, 48)])
def test_recall_by_size_rejects_bad_edges(edges):
    from evaluate import recall_by_size

    with pytest.raises(ValueError):
        recall_by_size([], edges)


def test_evaluate_reports_recall_by_size(tmp_path):
    cv2 = pytest.importorskip("cv2")

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((200, 200, 3), dtype=np.uint8))
    # _ShiftedCascade yalnızca 40 px yüzü bulur; 100 px yüz kaçırılır
    annotations = [{"file": "a.png", "boxes": [[10, 10, 40, 40], [80, 80, 100, 100]]}]
    metrics = evaluate(annotations, str(tmp_path), _ShiftedCascade(), size_bins=(48, 96))
    by_size = {r["range"]: r for r in metrics["recall_by_size"]}
    assert by_size["<48"]["recall"] == pytest.approx(1.0)
    assert by_size["48-96"]["recall"] is None
    assert by_size[">=96"]["recall"] == 0.0


def test_average_precision_perfect_ranking_is_one():
    from evaluate import average_precision

    images = [([((0, 0, 10, 10), 0.9), ((50, 50, 10, 10), 0.1)], [(0, 0, 10, 10)])]
    result = average_precision(images)
    assert result["ap"] == pytest.approx(1.0)
    assert result["n_gt"] == 1 and result["n_pred"] == 2
    assert result["precision"] == [pytest.approx(1.0), pytest.approx(0.5)]


def test_average_precision_penalizes_confident_false_positive():
    from evaluate import average_precision

    images = [
        ([((50, 50, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)], [(0, 0, 10, 10)]),
        ([((0, 0, 20, 20), 0.5)], [(0, 0, 20, 20), (100, 100, 20, 20)]),
    ]
    # Sıra: FP(0.9), TP(0.8), TP(0.5) -> recall 0, 1/3, 2/3; precision 0, 1/2, 2/3
    # Enterpolasyonlu precision: 2/3, 2/3, 2/3 -> AP = 2/3 * 2/3
    result = average_precision(images)
    assert result["recall"] == [0.0, pytest.approx(1 / 3), pytest.approx(2 / 3)]
    assert result["ap"] == pytest.approx(4 / 9)


def test_average_precision_matches_each_ground_truth_once_and_handles_no_labels():
    from evaluate import average_precision

    duplicate = [([((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)], [(0, 0, 10, 10)])]
    assert average_precision(duplicate)["precision"][1] == pytest.approx(0.5)
    assert average_precision([([((0, 0, 10, 10), 0.9)], [])])["ap"] is None
    with pytest.raises(ValueError):
        average_precision(duplicate, iou_threshold=0)


class _ScoredCascade:
    def detectMultiScale3(self, gray, scaleFactor, minNeighbors, minSize, outputRejectLevels):
        assert outputRejectLevels is True
        return [(10, 10, 40, 40), (70, 70, 30, 30)], [[25], [25]], [[3.5], [-0.4]]


def test_average_precision_loaded_uses_cascade_level_weights():
    from evaluate import average_precision_loaded

    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    pytest.importorskip("cv2")
    result = average_precision_loaded([(frame, [(10, 10, 40, 40)])], _ScoredCascade())
    assert result["ap"] == pytest.approx(1.0)
    assert result["n_pred"] == 2


def test_detect_faces_scored_runs_on_real_cascade():
    pytest.importorskip("cv2")
    import main

    cascade = main.load_cascade(os.path.join(ROOT, main.DEFAULT_CASCADE))
    assert main.detect_faces_scored(np.zeros((120, 120, 3), dtype=np.uint8), cascade) == []


def test_evaluate_loaded_reports_false_positives_per_image():
    pytest.importorskip("cv2")
    from evaluate import evaluate_loaded

    class _TwoBoxCascade(_FakeCascade):
        def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
            return [(10, 10, 40, 40), (70, 70, 40, 40)]  # one TP, one FP per labeled image

    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    loaded = [(frame, [(10, 10, 40, 40)]), (frame, [(10, 10, 40, 40)]), (frame, [])]
    result = evaluate_loaded(loaded, _TwoBoxCascade())
    assert result["fp"] == 4
    assert result["fppi"] == pytest.approx(4 / 3)
    assert evaluate_loaded([], _FakeCascade())["fppi"] is None


def test_bootstrap_metrics_brackets_point_estimate_and_is_reproducible():
    per_image = [{"tp": 2, "fp": 0, "fn": 0}, {"tp": 1, "fp": 1, "fn": 1},
                 {"tp": 0, "fp": 0, "fn": 2}, {"tp": 3, "fp": 1, "fn": 0}]
    ci = bootstrap_metrics(per_image, n_resamples=500, seed=1)
    assert set(ci) == {"precision", "recall", "f1"}
    # point estimates: P = 6/8, R = 6/9
    assert ci["precision"]["low"] <= 6 / 8 <= ci["precision"]["high"]
    assert ci["recall"]["low"] <= 6 / 9 <= ci["recall"]["high"]
    for v in ci.values():
        assert 0.0 <= v["low"] <= v["high"] <= 1.0
    assert bootstrap_metrics(per_image, n_resamples=500, seed=1) == ci


def test_bootstrap_metrics_is_tight_when_every_image_is_perfect():
    ci = bootstrap_metrics([{"tp": 1, "fp": 0, "fn": 0}] * 5, n_resamples=50)
    assert ci["f1"] == {"low": 1.0, "high": 1.0}


def test_bootstrap_metrics_edge_cases():
    assert bootstrap_metrics([], n_resamples=10) is None
    with pytest.raises(ValueError):
        bootstrap_metrics([{"tp": 1, "fp": 0, "fn": 0}], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_metrics([{"tp": 1, "fp": 0, "fn": 0}], confidence=1.0)
