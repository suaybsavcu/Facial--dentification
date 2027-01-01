"""Haar Cascade yüz tespitini etiketli görüntülerde değerlendirir (precision / recall / F1).

Kullanım:
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ \
        --scale-factor 1.1 --min-neighbors 6 --min-size 40 --iou 0.5 --output-json metrics.json
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --sweep
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --worst 5
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --save-errors hatalar/
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --iou-levels 0.3,0.5,0.7
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --size-bins 48,96
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --ap --min-neighbors 1
    python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --bootstrap 1000

Etiket dosyası biçimi (kutular piksel cinsinden x, y, w, h):
    [{"file": "aile.jpg", "boxes": [[34, 50, 80, 80], [200, 48, 76, 76]]}, ...]

Bir tespit, henüz eşleşmemiş bir etiket kutusuyla IoU >= eşik ise doğru (TP) sayılır.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Box = Tuple[int, int, int, int]

# Yüz boyutu (sqrt(w*h) piksel) grup sınırları: küçük / orta / büyük
DEFAULT_SIZE_BINS = (48, 96)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """(x, y, w, h) biçimindeki iki kutunun Intersection-over-Union değeri."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    inter_w = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    inter_h = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_pairs(preds: Sequence[Box], gts: Sequence[Box],
                iou_threshold: float = 0.5) -> List[Tuple[int, int, float]]:
    """Tahminleri etiketlerle açgözlü (en yüksek IoU önce) eşleştirir.

    Her etiket ve her tahmin en fazla bir kez eşleşir; IoU < eşik olan çiftler eşleşmez.
    Döndürür: [(tahmin_indeksi, etiket_indeksi, iou), ...].
    """
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
        reverse=True,
    )
    used_p, used_g, matches = set(), set(), []
    for score, i, j in pairs:
        if score < iou_threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, score))
    return matches


def matched_ious(preds: Sequence[Box], gts: Sequence[Box], iou_threshold: float = 0.5) -> List[float]:
    """Eşleşen (TP) tahmin-etiket çiftlerinin IoU değerleri (bkz. ``match_pairs``)."""
    return [score for _, _, score in match_pairs(preds, gts, iou_threshold)]


# BGR renkler: hata görselleştirmesi
COLOR_TP = (255, 0, 0)    # mavi: doğru tespit
COLOR_FP = (0, 0, 255)    # kırmızı: yanlış tespit
COLOR_FN = (0, 255, 255)  # sarı: kaçırılan yüz (etiket)


def draw_errors(frame, preds: Sequence[Box], gts: Sequence[Box], iou_threshold: float = 0.5):
    """Görüntünün kopyasına TP (mavi), FP (kırmızı) ve kaçırılan etiketleri (sarı) çizer."""
    import cv2

    out = frame.copy()
    matches = match_pairs(preds, gts, iou_threshold)
    tp_preds = {i for i, _, _ in matches}
    found_gts = {j for _, j, _ in matches}
    for k, (x, y, w, h) in enumerate(preds):
        color = COLOR_TP if k in tp_preds else COLOR_FP
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
    for k, (x, y, w, h) in enumerate(gts):
        if k not in found_gts:
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), COLOR_FN, 2)
    return out


def match_boxes(preds: Sequence[Box], gts: Sequence[Box], iou_threshold: float = 0.5) -> Tuple[int, int, int]:
    """Tahminleri etiketlerle açgözlü (en yüksek IoU önce) eşleştirir.

    Her etiket en fazla bir tahminle eşleşir. Döndürür: (TP, FP, FN).
    """
    tp = len(matched_ious(preds, gts, iou_threshold))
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


def load_images(annotations: List[dict], image_dir: str) -> Tuple[List[Tuple[object, List[Box]]], List[str]]:
    """Etiketli görüntüleri bir kez okur. Döndürür: ([(frame, kutular), ...], okunamayanlar)."""
    import cv2

    loaded, skipped = [], []
    for item in annotations:
        frame = cv2.imread(str(Path(image_dir) / item["file"]))
        if frame is None:
            skipped.append(item["file"])
            continue
        loaded.append((frame, [tuple(b) for b in item["boxes"]]))
    return loaded, skipped


def evaluate_loaded(loaded: List[Tuple[object, List[Box]]], cascade, iou_threshold: float = 0.5,
                    names: Optional[Sequence[str]] = None, errors_dir: Optional[str] = None,
                    iou_levels: Optional[Sequence[float]] = None,
                    size_bins: Sequence[float] = DEFAULT_SIZE_BINS,
                    **detect_params) -> Dict[str, float]:
    """Önceden okunmuş görüntülerde tespit yapıp toplam metrikleri döndürür.

    `mean_iou`: doğru (TP) eşleşmelerin ortalama IoU'su, yani kutu yerleşim kalitesi
    (hiç TP yoksa None). Recall aynı kalırken mean_iou düşükse kutular yüzü kaymış/geniş çiziyordur.
    `names` (``loaded`` ile aynı sırada dosya adları) verilirse görüntü bazlı
    TP/FP/FN listesi `per_image` anahtarında döner (hata analizi için).
    `errors_dir` (``names`` ile birlikte) verilirse FP ya da FN içeren her görüntü,
    kutuları renklendirilmiş olarak bu klasöre aynı adla kaydedilir (bkz. ``draw_errors``).
    `fppi`: görüntü başına ortalama yanlış pozitif (FP / görüntü). Yüz tespitinde precision'dan
    daha okunur: 0.2 ise her 5 görüntüde bir sahte kutu çiziliyor demektir (görüntü yoksa None).
    `ms_per_image`: yalnızca ``detect_faces`` çağrısının görüntü başına ortalama süresi
    (ms; okuma ve çizim hariç). Parametre seçiminde hız / doğruluk dengesini görmek içindir.
    `iou_levels` verilirse aynı tespitler bu IoU eşiklerinde de puanlanır ve sonuçlar
    `by_iou` anahtarında döner (bkz. ``metrics_by_iou``); tespit yalnızca bir kez yapılır.
    `recall_by_size`: etiketli yüzlerin `size_bins` sınırlarına göre boyut gruplarındaki
    recall değerleri (bkz. ``recall_by_size``).
    """
    from main import detect_faces

    if names is not None and len(names) != len(loaded):
        raise ValueError("names ve loaded aynı uzunlukta olmalı")
    if errors_dir is not None:
        if names is None:
            raise ValueError("errors_dir için names gerekli")
        import cv2

        Path(errors_dir).mkdir(parents=True, exist_ok=True)
    fp = fn = 0
    detect_seconds = 0.0
    ious: List[float] = []
    sized_faces: List[Tuple[float, bool]] = []
    per_image = []
    all_pairs: List[Tuple[List[Box], List[Box]]] = []
    for k, (frame, gts) in enumerate(loaded):
        t0 = time.perf_counter()
        preds = detect_faces(frame, cascade, **detect_params)
        detect_seconds += time.perf_counter() - t0
        if iou_levels:
            all_pairs.append((list(preds), list(gts)))
        pairs = match_pairs(preds, gts, iou_threshold)
        matched = [score for _, _, score in pairs]
        ious.extend(matched)
        found_gts = {j for _, j, _ in pairs}
        sized_faces.extend((face_size(g), j in found_gts) for j, g in enumerate(gts))
        img_fp, img_fn = len(preds) - len(matched), len(gts) - len(matched)
        fp += img_fp
        fn += img_fn
        if names is not None:
            per_image.append({"file": names[k], "tp": len(matched), "fp": img_fp, "fn": img_fn})
        if errors_dir is not None and img_fp + img_fn > 0:
            out_path = Path(errors_dir) / Path(names[k]).name
            cv2.imwrite(str(out_path), draw_errors(frame, preds, gts, iou_threshold))
    result = summarize(len(ious), fp, fn)
    result["mean_iou"] = sum(ious) / len(ious) if ious else None
    result["images"] = len(loaded)
    result["fppi"] = fp / len(loaded) if loaded else None
    result["ms_per_image"] = 1000.0 * detect_seconds / len(loaded) if loaded else None
    result["recall_by_size"] = recall_by_size(sized_faces, size_bins)
    if iou_levels:
        result["by_iou"] = metrics_by_iou(all_pairs, iou_levels)
    if names is not None:
        result["per_image"] = per_image
    return result


def metrics_by_iou(pairs: Sequence[Tuple[Sequence[Box], Sequence[Box]]],
                   thresholds: Sequence[float]) -> List[Dict[str, float]]:
    """Aynı (tahminler, etiketler) çiftlerini birden çok IoU eşiğinde puanlar.

    Eşik yükseldikçe F1'in ne kadar düştüğü kutu yerleşiminin hassasiyetini gösterir:
    0.3'te iyi, 0.7'de kötüyse dedektör yüzü buluyor ama kutuyu kaydırıyordur.
    Döndürür: eşiğe göre artan sırada [{"iou": t, "tp", "fp", "fn", "precision", "recall", "f1"}, ...].
    """
    rows = []
    for t in sorted(thresholds):
        if not 0.0 < t <= 1.0:
            raise ValueError(f"IoU eşiği (0, 1] aralığında olmalı, verilen: {t}")
        tp = fp = fn = 0
        for preds, gts in pairs:
            img_tp, img_fp, img_fn = match_boxes(preds, gts, t)
            tp, fp, fn = tp + img_tp, fp + img_fp, fn + img_fn
        row = {"iou": t}
        row.update(summarize(tp, fp, fn))
        rows.append(row)
    return rows


def average_precision(images: Sequence[Tuple[Sequence[Tuple[Box, float]], Sequence[Box]]],
                      iou_threshold: float = 0.5) -> Dict[str, object]:
    """Skorlu tahminlerden precision-recall eğrisi ve AP (Average Precision) hesaplar.

    `images`: her görüntü için ([(kutu, skor), ...], [etiket_kutusu, ...]). Tüm tahminler skora
    göre azalan sırada gezilir; her tahmin, kendi görüntüsünde henüz eşleşmemiş ve IoU'su en
    yüksek etiketle (IoU >= eşik) eşleşirse TP, değilse FP olur. AP, PASCAL VOC (2010+) gibi
    tüm noktalarda enterpolasyonlu precision ile recall eğrisinin altındaki alandır.
    Tek bir eşikteki F1'den farklı olarak dedektörün tüm güven eşiklerindeki başarısını özetler.
    Döndürür: {"ap", "n_gt", "n_pred", "precision": [...], "recall": [...]}; etiket yoksa ap None.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"IoU eşiği (0, 1] aralığında olmalı, verilen: {iou_threshold}")
    n_gt = sum(len(gts) for _, gts in images)
    ranked = sorted(((score, k, box) for k, (preds, _) in enumerate(images) for box, score in preds),
                    key=lambda t: t[0], reverse=True)
    used = [set() for _ in images]
    tp_flags = []
    for _, k, box in ranked:
        gts = images[k][1]
        best_j, best_iou = None, iou_threshold
        for j, g in enumerate(gts):
            if j in used[k]:
                continue
            score = iou(box, g)
            if score >= best_iou:
                best_j, best_iou = j, score
        if best_j is not None:
            used[k].add(best_j)
        tp_flags.append(best_j is not None)
    precision, recall = [], []
    tp = 0
    for i, hit in enumerate(tp_flags, 1):
        tp += hit
        precision.append(tp / i)
        recall.append(tp / n_gt if n_gt else 0.0)
    if n_gt == 0:
        return {"ap": None, "n_gt": 0, "n_pred": len(ranked), "precision": precision, "recall": recall}
    # Enterpolasyon: her noktadaki precision, sağındaki en yüksek precision olur.
    interp = precision[:]
    for i in range(len(interp) - 2, -1, -1):
        interp[i] = max(interp[i], interp[i + 1])
    ap, prev_recall = 0.0, 0.0
    for r, p in zip(recall, interp):
        ap += (r - prev_recall) * p
        prev_recall = r
    return {"ap": ap, "n_gt": n_gt, "n_pred": len(ranked), "precision": precision, "recall": recall}


def average_precision_loaded(loaded: List[Tuple[object, List[Box]]], cascade, iou_threshold: float = 0.5,
                             **detect_params) -> Dict[str, object]:
    """Okunmuş görüntülerde skorlu tespit (``detect_faces_scored``) yapıp AP döndürür."""
    from main import detect_faces_scored

    images = [(detect_faces_scored(frame, cascade, **detect_params), gts) for frame, gts in loaded]
    return average_precision(images, iou_threshold)


def face_size(box: Sequence[float]) -> float:
    """Kutunun boyutu: alanın karekökü (piksel). Dikdörtgen kutuları tek sayıya indirir."""
    return (max(0.0, box[2]) * max(0.0, box[3])) ** 0.5


def recall_by_size(faces: Sequence[Tuple[float, bool]],
                   edges: Sequence[float] = DEFAULT_SIZE_BINS) -> List[Dict[str, object]]:
    """Etiketli yüzleri boyuta göre gruplayıp her grupta recall hesaplar.

    `faces`: [(yüz_boyutu, bulundu_mu), ...] (boyut: ``face_size``). `edges` artan sınırlar;
    ör. (48, 96) -> [0, 48), [48, 96), [96, inf). Haar Cascade küçük yüzleri sık kaçırır;
    bu tablo kaçırılan yüzlerin boyuttan mı kaynaklandığını gösterir.
    Döndürür: [{"range", "min", "max", "faces", "found", "recall"}, ...]; boş grupta recall None.
    """
    edges = list(edges)
    if any(e <= 0 for e in edges) or edges != sorted(set(edges)):
        raise ValueError(f"Boyut sınırları pozitif ve kesin artan olmalı, verilen: {edges}")
    bounds = [0.0] + [float(e) for e in edges] + [float("inf")]
    rows = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        hits = [found for size, found in faces if lo <= size < hi]
        label = f"<{hi:g}" if lo == 0 else (f">={lo:g}" if hi == float("inf") else f"{lo:g}-{hi:g}")
        rows.append({"range": label, "min": lo, "max": None if hi == float("inf") else hi,
                     "faces": len(hits), "found": sum(hits),
                     "recall": sum(hits) / len(hits) if hits else None})
    return rows


def worst_images(per_image: List[dict], n: int) -> List[dict]:
    """En çok hata (FP + FN) yapılan `n` görüntüyü döndürür; hatasız görüntüler dahil edilmez."""
    with_errors = [r for r in per_image if r["fp"] + r["fn"] > 0]
    return sorted(with_errors, key=lambda r: (r["fp"] + r["fn"], r["fn"]), reverse=True)[:n]


def bootstrap_metrics(per_image: Sequence[dict], n_resamples: int = 1000, seed: int = 0,
                      confidence: float = 0.95) -> Optional[Dict[str, Dict[str, float]]]:
    """Görüntüleri yerine koyarak yeniden örnekleyip precision / recall / F1 için güven aralığı verir.

    `per_image` ``evaluate_loaded``'ın görüntü bazlı TP/FP/FN listesidir. Her tekrarda aynı
    sayıda görüntü rastgele (tekrarlı) seçilir ve metrikler seçilen görüntülerin toplam
    TP/FP/FN'inden yeniden hesaplanır; yüzler değil görüntüler örneklenir, çünkü aynı
    görüntüdeki yüzler bağımsız değildir. Döndürür: ``{"precision": {"low", "high"}, ...}``
    (yüzdelik yöntemi). Görüntü yoksa None.
    """
    import numpy as np

    if n_resamples <= 0:
        raise ValueError(f"n_resamples pozitif olmalı, verilen: {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence (0, 1) aralığında olmalı, verilen: {confidence}")
    if not per_image:
        return None
    counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in per_image], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    totals = counts[idx].sum(axis=1)  # (n_resamples, 3)
    tp, fp, fn = totals[:, 0], totals[:, 1], totals[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    alpha = (1.0 - confidence) / 2
    return {name: {"low": float(np.quantile(v, alpha)), "high": float(np.quantile(v, 1 - alpha))}
            for name, v in [("precision", precision), ("recall", recall), ("f1", f1)]}


def evaluate(annotations: List[dict], image_dir: str, cascade, iou_threshold: float = 0.5,
             errors_dir: Optional[str] = None, iou_levels: Optional[Sequence[float]] = None,
             size_bins: Sequence[float] = DEFAULT_SIZE_BINS, **detect_params) -> Dict[str, float]:
    """Tüm görüntülerde tespit yapıp toplam precision / recall / F1 döndürür.

    `errors_dir` verilirse hatalı görüntüler renklendirilmiş kutularla oraya kaydedilir.
    `iou_levels` verilirse ek IoU eşiklerindeki metrikler `by_iou` anahtarında döner.
    """
    loaded, skipped = load_images(annotations, image_dir)
    skipped_set = set(skipped)
    names = [item["file"] for item in annotations if item["file"] not in skipped_set]
    result = evaluate_loaded(loaded, cascade, iou_threshold, names=names, errors_dir=errors_dir,
                             iou_levels=iou_levels, size_bins=size_bins, **detect_params)
    result["skipped"] = skipped
    return result


def sweep(annotations: List[dict], image_dir: str, cascade, scale_factors: Sequence[float],
          min_neighbors_list: Sequence[int], iou_threshold: float = 0.5,
          min_size: Tuple[int, int] = (30, 30), equalize: str = "none") -> List[Dict[str, float]]:
    """scaleFactor x minNeighbors ızgarasını dener; sonuçları F1'e göre (eşitlikte precision) sıralar.

    `min_size` ve `equalize` tüm kombinasyonlarda sabit tutulur. Görüntüler yalnızca bir kez okunur. Not: aynı veride hem ayar yapıp hem rapor
    vermek iyimser sonuç verir; seçilen ayarı ayrı bir test kümesinde doğrulayın.
    """
    for sf in scale_factors:
        if sf <= 1.0:
            raise ValueError(f"scale_factor 1.0'dan büyük olmalı, verilen: {sf}")
    loaded, _ = load_images(annotations, image_dir)
    results = []
    for sf in scale_factors:
        for mn in min_neighbors_list:
            r = evaluate_loaded(loaded, cascade, iou_threshold, scale_factor=sf, min_neighbors=mn,
                                min_size=min_size, equalize=equalize)
            r.update(scale_factor=sf, min_neighbors=mn)
            results.append(r)
    return sorted(results, key=lambda r: (r["f1"], r["precision"]), reverse=True)


def _parse_list(text: str, cast):
    return [cast(v) for v in text.split(",") if v.strip()]


def main() -> None:
    from main import parse_min_neighbors, parse_min_size, parse_scale_factor

    parser = argparse.ArgumentParser(description="Haar Cascade yüz tespiti değerlendirmesi")
    parser.add_argument("--annotations", required=True, help="Etiket JSON dosyası")
    parser.add_argument("--image-dir", required=True, help="Görüntülerin bulunduğu klasör")
    parser.add_argument("--cascade", default="haarcascadefrontalface.xml")
    parser.add_argument("--scale-factor", type=parse_scale_factor, default=1.3,
                        help="Her ölçek adımındaki küçültme oranı, > 1.0 (varsayılan: 1.3)")
    parser.add_argument("--min-neighbors", type=parse_min_neighbors, default=5,
                        help="Bir tespitin tutulması için gereken komşu sayısı, >= 0 (varsayılan: 5)")
    parser.add_argument("--min-size", type=parse_min_size, default=(30, 30), metavar="N|GxY",
                        help="Bundan küçük tespitleri at, ör. 60 ya da 60x80 piksel (varsayılan: 30)")
    parser.add_argument("--equalize", choices=("none", "hist", "clahe"), default="none",
                        help="Tespitten önce kontrast dengeleme (main.py --equalize ile aynı); "
                             "none / hist / clahe sonuçlarını karşılaştırmak için")
    parser.add_argument("--iou", type=float, default=0.5, help="TP için IoU eşiği")
    parser.add_argument("--iou-levels", default=None, metavar="T1,T2,...",
                        help="Aynı tespitleri bu IoU eşiklerinde de puanla, ör. 0.3,0.5,0.7 "
                             "(kutu yerleşim hassasiyeti)")
    parser.add_argument("--size-bins", default="48,96", metavar="S1,S2,...",
                        help="Yüz boyutu (sqrt(w*h) piksel) grup sınırları; her grupta recall yazdırılır "
                             "(varsayılan: 48,96 -> küçük / orta / büyük)")
    parser.add_argument("--ap", action="store_true",
                        help="Cascade güven skorlarıyla precision-recall eğrisi ve AP@--iou hesapla "
                             "(düşük --min-neighbors eğrinin daha çok eşiği kapsamasını sağlar)")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="Görüntüleri N kez yeniden örnekleyip precision / recall / F1 için "
                             "%%95 güven aralığı yazdır (küçük etiket setlerinde sonucun oynaklığı)")
    parser.add_argument("--output-json", help="Metrikleri JSON olarak kaydet")
    parser.add_argument("--worst", type=int, default=0, metavar="N",
                        help="En çok FP + FN yapılan N görüntüyü listele (hata analizi)")
    parser.add_argument("--save-errors", metavar="DIR", default=None,
                        help="FP/FN içeren görüntüleri kutular renklendirilmiş olarak DIR'e kaydet "
                             "(mavi=TP, kırmızı=FP, sarı=kaçırılan yüz)")
    parser.add_argument("--sweep", action="store_true",
                        help="--sweep-scale x --sweep-neighbors ızgarasını dene ve F1'e göre sırala")
    parser.add_argument("--sweep-scale", default="1.05,1.1,1.2,1.3", help="Virgülle ayrılmış scaleFactor değerleri")
    parser.add_argument("--sweep-neighbors", default="3,4,5,6,8", help="Virgülle ayrılmış minNeighbors değerleri")
    args = parser.parse_args()
    iou_levels = _parse_list(args.iou_levels, float) if args.iou_levels else None
    if iou_levels and any(not 0.0 < t <= 1.0 for t in iou_levels):
        parser.error("--iou-levels değerleri (0, 1] aralığında olmalı")
    try:
        size_bins = _parse_list(args.size_bins, float)
        recall_by_size([], size_bins)
    except ValueError as exc:
        parser.error(f"--size-bins: {exc}")
    if iou_levels and args.sweep:
        parser.error("--iou-levels --sweep ile birlikte kullanılamaz")
    if args.ap and args.sweep:
        parser.error("--ap --sweep ile birlikte kullanılamaz")
    if args.bootstrap < 0:
        parser.error("--bootstrap negatif olamaz")
    if args.bootstrap and args.sweep:
        parser.error("--bootstrap --sweep ile birlikte kullanılamaz")

    from main import load_cascade

    if args.sweep:
        results = sweep(
            load_annotations(args.annotations), args.image_dir, load_cascade(args.cascade),
            _parse_list(args.sweep_scale, float), _parse_list(args.sweep_neighbors, int), args.iou,
            min_size=args.min_size, equalize=args.equalize,
        )
        print(f"{'scale':>6} {'neigh':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'fppi':>6} {'ms/img':>7}")
        for r in results:
            ms, fppi = r["ms_per_image"], r["fppi"]
            print(f"{r['scale_factor']:>6.2f} {r['min_neighbors']:>6d} "
                  f"{r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} "
                  f"{'n/a' if fppi is None else f'{fppi:.2f}':>6} "
                  f"{'n/a' if ms is None else f'{ms:.1f}':>7}")
        best = results[0]
        print(f"En iyi: --scale-factor {best['scale_factor']} --min-neighbors {best['min_neighbors']} (F1={best['f1']:.3f})")
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Kaydedildi: {args.output_json}")
        return

    metrics = evaluate(
        load_annotations(args.annotations), args.image_dir, load_cascade(args.cascade),
        iou_threshold=args.iou, errors_dir=args.save_errors, iou_levels=iou_levels, size_bins=size_bins,
        scale_factor=args.scale_factor, min_neighbors=args.min_neighbors, min_size=args.min_size,
        equalize=args.equalize,
    )
    metrics["equalize"] = args.equalize
    print(f"Görüntü: {metrics['images']}  TP: {metrics['tp']}  FP: {metrics['fp']}  FN: {metrics['fn']}")
    print(f"Precision: {metrics['precision']:.3f}  Recall: {metrics['recall']:.3f}  F1: {metrics['f1']:.3f}")
    if args.bootstrap:
        ci = bootstrap_metrics(metrics["per_image"], args.bootstrap)
        metrics["bootstrap"] = None if ci is None else dict(ci, n_resamples=args.bootstrap, confidence=0.95)
        if ci is not None:
            print(f"%95 güven aralığı ({args.bootstrap} bootstrap, görüntü bazlı): "
                  + "  ".join(f"{k}=[{v['low']:.3f}, {v['high']:.3f}]" for k, v in ci.items()))
    fppi = metrics["fppi"]
    print(f"Görüntü başına yanlış pozitif (FPPI): {'n/a' if fppi is None else f'{fppi:.3f}'}")
    mean_iou = metrics["mean_iou"]
    print(f"TP eşleşmelerinin ortalama IoU'su: {'n/a' if mean_iou is None else f'{mean_iou:.3f}'}")
    ms = metrics["ms_per_image"]
    if ms is not None:
        print(f"Tespit süresi: {ms:.1f} ms/görüntü (~{1000.0 / ms:.0f} FPS)" if ms > 0
              else "Tespit süresi: < 0.1 ms/görüntü")
    if iou_levels:
        print(f"{'IoU':>5} {'prec':>6} {'rec':>6} {'f1':>6}")
        for r in metrics["by_iou"]:
            print(f"{r['iou']:>5.2f} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f}")
    if args.ap:
        loaded, _ = load_images(load_annotations(args.annotations), args.image_dir)
        ap = average_precision_loaded(loaded, load_cascade(args.cascade), args.iou,
                                      scale_factor=args.scale_factor, min_neighbors=args.min_neighbors,
                                      min_size=args.min_size, equalize=args.equalize)
        metrics["ap"] = ap
        ap_text = "n/a" if ap["ap"] is None else f"{ap['ap']:.3f}"
        print(f"AP@{args.iou:g}: {ap_text}  ({ap['n_pred']} skorlu tespit, {ap['n_gt']} etiket)")
    print("Yüz boyutuna göre recall:")
    for r in metrics["recall_by_size"]:
        rec = "n/a" if r["recall"] is None else f"{r['recall']:.3f}"
        print(f"  {r['range']:>8} px: {r['found']}/{r['faces']}  recall={rec}")
    if args.worst > 0:
        worst = worst_images(metrics["per_image"], args.worst)
        print(f"En çok hata yapılan görüntüler ({len(worst)}):" if worst else "Hatalı görüntü yok.")
        for r in worst:
            print(f"  {r['file']}: TP={r['tp']} FP={r['fp']} FN={r['fn']}")
    if args.save_errors:
        n_err = sum(1 for r in metrics["per_image"] if r["fp"] + r["fn"] > 0)
        print(f"Hatalı {n_err} görüntü kaydedildi: {args.save_errors}")
    if metrics["skipped"]:
        print(f"Okunamayan görüntüler atlandı: {', '.join(metrics['skipped'])}")
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
