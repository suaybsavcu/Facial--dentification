"""WIDER FACE etiketlerini evaluate.py'nin JSON biçimine çevirir.

WIDER FACE (http://shuoyang1213.me/WIDERFACE/) açık bir yüz tespiti veri setidir.
`wider_face_split/wider_face_val_bbx_gt.txt` dosyası şu bloklardan oluşur:

    0--Parade/0_Parade_marchingband_1_849.jpg
    1
    449 330 122 149 0 0 0 0 0 0

İlk satır görüntü yolu, ikincisi yüz sayısı, sonraki satırlar
`x y w h blur expression illumination invalid occlusion pose`. Yüz sayısı 0 olan
görüntülerde yine tek bir sıfır satırı bulunur.

Kullanım:
    python convert_wider.py --gt wider_face_split/wider_face_val_bbx_gt.txt \\
        --output wider_val.json --min-face 30 --limit 200
    python evaluate.py --annotations wider_val.json --image-dir WIDER_val/images --min-size 30
"""
import argparse
import json
import math
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


def parse_wider(lines: Iterable[str]) -> List[dict]:
    """WIDER FACE bbx_gt satırlarını [{"file", "boxes", "invalid"}] listesine çevirir.

    ``boxes`` her yüz için ``[x, y, w, h]``; ``invalid`` aynı sıradaki invalid bayrakları.
    Biçim bozuksa satır numarasıyla ``ValueError`` fırlatır.
    """
    rows = [line.strip() for line in lines]
    items, i = [], 0
    while i < len(rows):
        if not rows[i]:
            i += 1
            continue
        file_name = rows[i]
        try:
            count = int(rows[i + 1])
        except (IndexError, ValueError):
            raise ValueError(f"{i + 2}. satır: '{file_name}' için yüz sayısı bekleniyordu") from None
        if count < 0:
            raise ValueError(f"{i + 2}. satır: yüz sayısı negatif olamaz")
        n_lines = max(count, 1)  # 0 yüzlü görüntülerde de bir sıfır satırı vardır
        boxes, invalid = [], []
        for j in range(n_lines):
            k = i + 2 + j
            if k >= len(rows):
                raise ValueError(f"'{file_name}': {count} yüz bekleniyordu, dosya erken bitti")
            parts = rows[k].split()
            if len(parts) < 4:
                raise ValueError(f"{k + 1}. satır: en az 'x y w h' bekleniyordu")
            if count == 0:
                continue
            x, y, w, h = (int(float(v)) for v in parts[:4])
            boxes.append([x, y, w, h])
            invalid.append(len(parts) > 7 and parts[7] == "1")
        items.append({"file": file_name, "boxes": boxes, "invalid": invalid})
        i += 2 + n_lines
    return items


def to_annotations(items: Sequence[dict], min_face: float = 0.0, drop_invalid: bool = True,
                   keep_empty: bool = False, limit: Optional[int] = None) -> List[dict]:
    """``parse_wider`` çıktısını evaluate.py etiketlerine çevirir.

    ``min_face``: ``sqrt(w*h)`` bu değerden küçük yüzler atılır (Haar Cascade'in
    ``--min-size`` altında kalan yüzleri zaten bulamaz; recall'u adil ölçmek için).
    Görüntüde atılan bir yüz kalmasına rağmen hiç etiket kalmazsa, o görüntü de atlanır
    (aksi halde orada doğru bulunan küçük yüzler FP sayılırdı). ``keep_empty`` yalnızca
    orijinalde de yüz içermeyen görüntüleri tutar.
    """
    out = []
    for item in items:
        boxes = [b for b, bad in zip(item["boxes"], item["invalid"])
                 if b[2] > 0 and b[3] > 0 and not (drop_invalid and bad)
                 and math.sqrt(b[2] * b[3]) >= min_face]
        if not boxes and not (keep_empty and not item["boxes"]):
            continue
        out.append({"file": item["file"], "boxes": boxes})
        if limit is not None and len(out) >= limit:
            break
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="WIDER FACE bbx_gt.txt -> evaluate.py etiket JSON'u")
    parser.add_argument("--gt", required=True, help="wider_face_*_bbx_gt.txt dosyası")
    parser.add_argument("--output", required=True, help="Yazılacak JSON dosyası")
    parser.add_argument("--min-face", type=float, default=0.0, metavar="PIKSEL",
                        help="sqrt(w*h) bu değerden küçük yüzleri at (ör. --min-size ile aynı, 30)")
    parser.add_argument("--keep-invalid", action="store_true", help="WIDER'ın invalid işaretli yüzlerini de tut")
    parser.add_argument("--keep-empty", action="store_true", help="Hiç yüz içermeyen görüntüleri de tut")
    parser.add_argument("--limit", type=int, default=None, metavar="N", help="En fazla N görüntü yaz")
    args = parser.parse_args(argv)
    if args.min_face < 0:
        parser.error("--min-face negatif olamaz")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit pozitif olmalı")

    with open(args.gt, encoding="utf-8") as f:
        items = parse_wider(f)
    annotations = to_annotations(items, args.min_face, not args.keep_invalid, args.keep_empty, args.limit)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(annotations, indent=1), encoding="utf-8")
    n_faces = sum(len(a["boxes"]) for a in annotations)
    print(f"{len(items)} görüntü okundu, {len(annotations)} görüntü / {n_faces} yüz yazıldı: {out}")


if __name__ == "__main__":
    main()
