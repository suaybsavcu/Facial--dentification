"""Haar Cascade yüz tespitini etiketli görüntülerde değerlendirir (precision / recall / F1).

Kullanım:
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ \
        --scale-factor 1.1 --min-neighbors 6 --iou 0.5 --output-json metrics.json

Etiket dosyası biçimi (kutular piksel cinsinden x, y, w, h):
    [{"file": "aile.jpg", "boxes": [[34, 50, 80, 80], [200, 48, 76, 76]]}, ...]

Bir tespit, henüz eşleşmemiş bir etiket kutusuyla IoU >= eşik ise doğru (TP) sayılır.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

Box = Tuple[int, int, int, int]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """(x, y, w, h) biçimindeki iki kutunun Intersection-over-Union değeri."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    inter_w = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    inter_h = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_boxes(preds: Sequence[Box], gts: Sequence[Box], iou_threshold: float = 0.5) -> Tuple[int, int, int]:
    """Tahminleri etiketlerle açgözlü (en yüksek IoU önce) eşleştirir.

    Her etiket en fazla bir tahminle eşleşir. Döndürür: (TP, FP, FN).
    """
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
        reverse=True,
    )
    used_p, used_g = set(), set()
    for score, i, j in pairs:
        if score < iou_threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
    tp = len(used_p)
    return tp, len(preds) - tp, len(gts) - tp


def summarize(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """TP/FP/FN toplamlarından precision, recall ve F1 hesaplar (tanımsızsa 0.0)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def load_annotations(path: str) -> List[dict]:
    """Etiket JSON'unu okur ve biçimini doğrular."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError("Etiket dosyası bir liste olmalı")
    for k, item in enumerate(items):
        if not isinstance(item, dict) or "file" not in item or "boxes" not in item:
            raise ValueError(f"{k}. öğede 'file' ve 'boxes' zorunlu")
        if any(len(b) != 4 for b in item["boxes"]):
            raise ValueError(f"{item['file']}: her kutu [x, y, w, h] olmalı")
    return items


def evaluate(annotations: List[dict], image_dir: str, cascade, iou_threshold: float = 0.5,
             **detect_params) -> Dict[str, float]:
    """Tüm görüntülerde tespit yapıp toplam precision / recall / F1 döndürür."""
    import cv2

    from main import detect_faces

    tp = fp = fn = 0
    skipped = []
    for item in annotations:
        frame = cv2.imread(str(Path(image_dir) / item["file"]))
        if frame is None:
            skipped.append(item["file"])
            continue
        preds = detect_faces(frame, cascade, **detect_params)
        t, f, n = match_boxes(preds, [tuple(b) for b in item["boxes"]], iou_threshold)
        tp, fp, fn = tp + t, fp + f, fn + n
    result = summarize(tp, fp, fn)
    result["images"] = len(annotations) - len(skipped)
    result["skipped"] = skipped
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Haar Cascade yüz tespiti değerlendirmesi")
    parser.add_argument("--annotations", required=True, help="Etiket JSON dosyası")
    parser.add_argument("--image-dir", required=True, help="Görüntülerin bulunduğu klasör")
    parser.add_argument("--cascade", default="haarcascadefrontalface.xml")
    parser.add_argument("--scale-factor", type=float, default=1.3)
    parser.add_argument("--min-neighbors", type=int, default=5)
    parser.add_argument("--iou", type=float, default=0.5, help="TP için IoU eşiği")
    parser.add_argument("--output-json", help="Metrikleri JSON olarak kaydet")
    args = parser.parse_args()

    from main import load_cascade

    metrics = evaluate(
        load_annotations(args.annotations), args.image_dir, load_cascade(args.cascade),
        iou_threshold=args.iou, scale_factor=args.scale_factor, min_neighbors=args.min_neighbors,
    )
    print(f"Görüntü: {metrics['images']}  TP: {metrics['tp']}  FP: {metrics['fp']}  FN: {metrics['fn']}")
    print(f"Precision: {metrics['precision']:.3f}  Recall: {metrics['recall']:.3f}  F1: {metrics['f1']:.3f}")
    if metrics["skipped"]:
        print(f"Okunamayan görüntüler atlandı: {', '.join(metrics['skipped'])}")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
