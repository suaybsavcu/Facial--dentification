"""OpenCV Haar Cascade ile canlı (kamera/video) veya tek görüntü üzerinde yüz tespiti.

Kullanım:
    python main.py                          # varsayılan kamera
    python main.py --source video.mp4       # video dosyası
    python main.py --image ornek1.png --output sonuc.png   # tek görüntü
    python main.py --blur                   # yüzleri bulanıklaştır (anonimleştirme)
    python main.py --source video.mp4 --blur --output anonim.mp4  # anonim videoyu kaydet
    python main.py --eyes                   # yüzlerin içinde gözleri de işaretle
    python main.py --min-size 60            # 60x60 pikselden küçük tespitleri at
    python main.py --image aile.jpg --boxes-json aile.json  # kutuları evaluate.py etiket biçiminde yaz
    python main.py --equalize clahe         # loş / düşük kontrastlı görüntüde CLAHE ile ön işleme
"""
import argparse
import json
import os
import time
from typing import List, Optional, Sequence, Tuple

# OpenCV kütüphanesini projeye dahil ediyoruz.
import cv2
import numpy as np

DEFAULT_CASCADE = "haarcascadefrontalface.xml"
EYE_CASCADE = "haarcascade_eye.xml"  # OpenCV ile birlikte gelir (cv2.data.haarcascades)
SMILE_CASCADE = "haarcascade_smile.xml"  # OpenCV ile birlikte gelir (cv2.data.haarcascades)
Box = Tuple[int, int, int, int]
EQUALIZE_MODES = ("none", "hist", "clahe")


def to_gray(frame: np.ndarray, equalize: str = "none") -> np.ndarray:
    """BGR görüntüyü cascade için griye çevirir, istenirse kontrastı dengeler.

    ``equalize``: ``"none"`` (dokunma), ``"hist"`` (global histogram eşitleme,
    ``cv2.equalizeHist``) ya da ``"clahe"`` (8x8 karolarda kontrast sınırlı uyarlamalı
    eşitleme, clipLimit=2.0). Loş ya da arkadan aydınlatmalı karelerde yüz dokusu
    belirginleşir; hangisinin işe yaradığı ``evaluate.py --equalize`` ile ölçülmelidir.
    """
    if equalize not in EQUALIZE_MODES:
        raise ValueError(f"equalize {EQUALIZE_MODES} içinden biri olmalı, verilen: {equalize!r}")
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if equalize == "hist":
        return cv2.equalizeHist(gray)
    if equalize == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def load_cascade(path: str = DEFAULT_CASCADE) -> cv2.CascadeClassifier:
    """Haar Cascade modelini yükler.

    Dosya yoksa OpenCV ile birlikte gelen `haarcascade_frontalface_default.xml`
    kullanılır. Model yüklenemezse (bozuk/yanlış dosya) açık bir hata verir;
    aksi halde `detectMultiScale` sessizce hiç yüz bulamazdı.
    """
    if not os.path.isfile(path):
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.isfile(path):
        raise RuntimeError(f"Haar Cascade dosyası bulunamadı: {path}")
    try:
        cascade = cv2.CascadeClassifier(path)
    except (cv2.error, SystemError) as exc:  # bozuk XML bazı sürümlerde istisna fırlatır
        raise RuntimeError(f"Haar Cascade modeli yüklenemedi: {path}") from exc
    if cascade.empty():
        raise RuntimeError(f"Haar Cascade modeli yüklenemedi: {path}")
    return cascade


def detect_faces(frame: np.ndarray, cascade: cv2.CascadeClassifier,
                 scale_factor: float = 1.3, min_neighbors: int = 5,
                 min_size: Tuple[int, int] = (30, 30), equalize: str = "none") -> Sequence[Box]:
    """BGR görüntüdeki yüzleri (x, y, w, h) kutuları olarak döndürür (ön işleme: ``to_gray``)."""
    # Haar Cascade gri görüntü üzerinde çalışır.
    gray = to_gray(frame, equalize)
    faces = cascade.detectMultiScale(gray, scaleFactor=scale_factor,
                                     minNeighbors=min_neighbors, minSize=min_size)
    return [tuple(int(v) for v in f) for f in faces]


def detect_faces_scored(frame: np.ndarray, cascade: cv2.CascadeClassifier,
                        scale_factor: float = 1.3, min_neighbors: int = 5,
                        min_size: Tuple[int, int] = (30, 30),
                        equalize: str = "none") -> List[Tuple[Box, float]]:
    """``detect_faces`` ile aynı kutuları, cascade'in son aşama ağırlığıyla (güven skoru) döndürür.

    Haar Cascade olasılık vermez; ``detectMultiScale3(outputRejectLevels=True)`` her kutu için
    ``levelWeights`` döndürür. Değer büyüdükçe tespit daha emindir; precision-recall eğrisi
    ve AP hesabında sıralama için kullanılır. Döndürür: [((x, y, w, h), skor), ...].
    """
    gray = to_gray(frame, equalize)
    faces, _levels, weights = cascade.detectMultiScale3(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size,
        outputRejectLevels=True)
    return [(tuple(int(v) for v in f), float(w)) for f, w in zip(faces, np.ravel(weights))]


def parse_min_size(text: str) -> Tuple[int, int]:
    """`--min-size` değerini (genişlik, yükseklik) olarak çözer: "40" -> (40, 40), "40x60" -> (40, 60).

    Bu boyuttan küçük tespitler atılır; uzaktaki küçük "yüz" yanlış pozitiflerini
    azaltmanın ve taramayı hızlandırmanın en basit yoludur. Değerler pozitif olmalı.
    """
    parts = text.lower().split("x")
    try:
        if len(parts) not in (1, 2):
            raise ValueError
        sizes = [int(v) for v in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"min-size 'N' ya da 'GxY' olmalı, verilen: {text!r}") from None
    if any(v <= 0 for v in sizes):
        raise argparse.ArgumentTypeError(f"min-size pozitif olmalı, verilen: {text!r}")
    return (sizes[0], sizes[-1])


def parse_scale_factor(text: str) -> float:
    """`--scale-factor` değerini doğrular: 1.0'dan büyük bir sayı olmalı.

    OpenCV `detectMultiScale` scaleFactor <= 1 için anlaşılması zor bir
    assertion hatasıyla çöker; bu yüzden değer argparse aşamasında reddedilir.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"scale-factor bir sayı olmalı, verilen: {text!r}") from None
    if not value > 1.0:  # NaN da reddedilir
        raise argparse.ArgumentTypeError(f"scale-factor 1.0'dan büyük olmalı (ör. 1.1), verilen: {text!r}")
    return value


def parse_min_neighbors(text: str) -> int:
    """`--min-neighbors` değerini doğrular: 0 ya da pozitif tam sayı olmalı.

    Negatif değer OpenCV'de hata vermez ama tespitler gruplanmadan döner
    (tek yüz için onlarca kutu); sessiz yanlış sonuç yerine açık hata verilir.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"min-neighbors tam sayı olmalı, verilen: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"min-neighbors negatif olamaz, verilen: {text!r}")
    return value


def _load_part_cascade(path: Optional[str], default_name: str, label: str, flag: str) -> cv2.CascadeClassifier:
    """Yüz parçası (göz, gülümseme) modeli: verilen dosya, yoksa OpenCV ile gelen `default_name`."""
    path = path or os.path.join(cv2.data.haarcascades, default_name)
    if not os.path.isfile(path):
        raise RuntimeError(f"{label} cascade dosyası bulunamadı: {path} ({flag} ile yol verin)")
    try:
        cascade = cv2.CascadeClassifier(path)
    except (cv2.error, SystemError) as exc:  # bozuk XML bazı sürümlerde istisna fırlatır
        raise RuntimeError(f"{label} cascade modeli yüklenemedi: {path}") from exc
    if cascade.empty():
        raise RuntimeError(f"{label} cascade modeli yüklenemedi: {path}")
    return cascade


def load_eye_cascade(path: Optional[str] = None) -> cv2.CascadeClassifier:
    """Göz modeli: verilen dosya, yoksa OpenCV ile gelen `haarcascade_eye.xml`.

    Bazı OpenCV paketleri (ör. 5.x pip tekerlekleri) cascade dosyalarını içermez;
    o durumda dosyayı OpenCV deposundan indirip `--eye-cascade` ile verin.
    """
    return _load_part_cascade(path, EYE_CASCADE, "Göz", "--eye-cascade")


def load_smile_cascade(path: Optional[str] = None) -> cv2.CascadeClassifier:
    """Gülümseme modeli: verilen dosya, yoksa OpenCV ile gelen `haarcascade_smile.xml`."""
    return _load_part_cascade(path, SMILE_CASCADE, "Gülümseme", "--smile-cascade")


def detect_eyes(frame: np.ndarray, faces: Sequence[Box], eye_cascade,
                scale_factor: float = 1.1, min_neighbors: int = 5,
                max_per_face: int = 2) -> Sequence[Box]:
    """Her yüz kutusunun üst yarısında göz arar, kutuları tam görüntü koordinatında döndürür.

    Aramayı yüzün üst yarısıyla sınırlamak ağız/burun gibi yanlış pozitifleri azaltır
    ve tüm karede aramaktan çok daha hızlıdır. Yüz başına en büyük `max_per_face` göz tutulur.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    eyes = []
    for (x, y, w, h) in faces:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h // 2)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = gray[y0:y1, x0:x1]
        found = eye_cascade.detectMultiScale(roi, scaleFactor=scale_factor, minNeighbors=min_neighbors)
        found = sorted((tuple(int(v) for v in e) for e in found), key=lambda b: b[2] * b[3], reverse=True)
        eyes.extend((ex + x0, ey + y0, ew, eh) for (ex, ey, ew, eh) in found[:max_per_face])
    return eyes


def detect_smiles(frame: np.ndarray, faces: Sequence[Box], smile_cascade,
                  scale_factor: float = 1.7, min_neighbors: int = 20) -> Sequence[Box]:
    """Her yüz kutusunun alt yarısında gülümseme arar; yüz başına en büyük tek kutuyu döndürür.

    Gülümseme cascade'i dişler / dudak çizgisi gibi küçük desenlere çok sık tepki verdiği
    için göz aramasından çok daha yüksek `min_neighbors` (varsayılan 20) gerekir; aramayı
    ağzın bulunduğu alt yarıyla sınırlamak da göz / kaş kaynaklı yanlış pozitifleri önler.
    Dönen kutular tam görüntü koordinatındadır; listenin uzunluğu gülümseyen yüz sayısıdır.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    smiles = []
    for (x, y, w, h) in faces:
        x0, y0 = max(0, x), max(0, y + h // 2)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        found = smile_cascade.detectMultiScale(gray[y0:y1, x0:x1], scaleFactor=scale_factor,
                                               minNeighbors=min_neighbors)
        if len(found):
            sx, sy, sw, sh = max((tuple(int(v) for v in b) for b in found), key=lambda b: b[2] * b[3])
            smiles.append((sx + x0, sy + y0, sw, sh))
    return smiles


def draw_smiles(frame: np.ndarray, smiles: Sequence[Box]) -> np.ndarray:
    """Gülümsemelerin etrafına sarı dikdörtgen çizer."""
    for (x, y, w, h) in smiles:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 1)
    return frame


def draw_eyes(frame: np.ndarray, eyes: Sequence[Box]) -> np.ndarray:
    """Gözlerin etrafına yeşil dikdörtgen çizer."""
    for (x, y, w, h) in eyes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)
    return frame


def draw_faces(frame: np.ndarray, faces: Sequence[Box], fps: Optional[float] = None) -> np.ndarray:
    """Yüzlerin etrafına mavi dikdörtgen, sol üste yüz sayısı (ve varsa FPS) yazar."""
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    label = f"Yuz: {len(faces)}" + (f"  FPS: {fps:.1f}" if fps else "")
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def blur_faces(frame: np.ndarray, faces: Sequence[Box], kernel: int = 51) -> np.ndarray:
    """Tespit edilen yüz bölgelerini Gaussian blur ile anonimleştirir (yerinde değiştirir).

    Kutular görüntü sınırlarına kırpılır; `kernel` tek sayıya yuvarlanır (OpenCV şartı).
    Gizlilik için kullanılır: ör. paylaşılacak bir video/fotoğraftaki yüzleri bulanıklaştırmak.
    """
    if kernel < 1:
        raise ValueError(f"kernel must be >= 1, got {kernel}")
    kernel = kernel if kernel % 2 == 1 else kernel + 1
    height, width = frame.shape[:2]
    for (x, y, w, h) in faces:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(frame[y0:y1, x0:x1], (kernel, kernel), 0)
    return frame


def annotate(frame: np.ndarray, faces: Sequence[Box], fps: Optional[float] = None,
             blur: bool = False, eye_cascade=None, smile_cascade=None) -> np.ndarray:
    """`blur=True` ise önce yüzleri bulanıklaştırır, sonra kutu ve sayacı çizer.

    `eye_cascade` / `smile_cascade` verilirse gözler / gülümsemeler bulanıklaştırmadan
    ÖNCE tespit edilip işaretlenir; gülümseme varsa sayaca gülümseyen yüz sayısı eklenir.
    """
    eyes = detect_eyes(frame, faces, eye_cascade) if eye_cascade is not None else []
    smiles = detect_smiles(frame, faces, smile_cascade) if smile_cascade is not None else []
    if blur:
        blur_faces(frame, faces)
    draw_eyes(frame, eyes)
    draw_smiles(frame, smiles)
    draw_faces(frame, faces, fps)
    if smile_cascade is not None:
        cv2.putText(frame, f"Gulumseyen: {len(smiles)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


def read_image(path: str) -> Optional[np.ndarray]:
    """`cv2.imread` yerine kullanılır: Windows'ta "yüz.jpg" gibi ASCII dışı yolları da açar.

    Dosya yoksa ya da görüntü değilse `cv2.imread` gibi None döner.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: str, frame: np.ndarray) -> None:
    """Görüntüyü kaydeder; `cv2.imwrite` hatada sessizce False döndüğü için açık hata verir."""
    extension = os.path.splitext(path)[1]
    try:
        ok, data = cv2.imencode(extension, frame)
        if ok:
            data.tofile(path)
    except (cv2.error, OSError) as exc:
        raise SystemExit(f"Görüntü kaydedilemedi: {path} ({exc})") from exc
    if not ok:
        raise SystemExit(f"Görüntü kaydedilemedi: {path}")


def write_boxes_json(path: str, image_path: str, faces: Sequence[Box]) -> None:
    """Tespit edilen yüzleri ``evaluate.py`` etiket biçiminde JSON'a yazar.

    Biçim: ``[{"file": "<görüntü adı>", "boxes": [[x, y, w, h], ...]}]``. Bu dosya elle
    düzeltilip etiket seti başlangıcı olarak kullanılabilir (tamamen sıfırdan kutu çizmek yerine).
    Klasör yoksa oluşturulur.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    item = {"file": os.path.basename(image_path), "boxes": [[int(v) for v in box] for box in faces]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump([item], f, indent=2, ensure_ascii=False)


def run_image(path: str, cascade, output: Optional[str], blur: bool = False,
              eye_cascade=None, smile_cascade=None, boxes_json: Optional[str] = None, **params) -> int:
    """Tek görüntüde yüz tespiti yapar ve bulunan yüz sayısını döndürür.

    ``output`` verilirse işaretli görüntü kaydedilir; ``boxes_json`` verilirse kutular JSON'a
    yazılır. İkisi de yoksa sonuç pencerede gösterilir.
    """
    frame = read_image(path)
    if frame is None:
        raise SystemExit(f"Görüntü okunamadı: {path}")
    faces = detect_faces(frame, cascade, **params)
    print(f"{path}: {len(faces)} yüz bulundu")
    if boxes_json:
        write_boxes_json(boxes_json, path, faces)
        print(f"Kutular kaydedildi: {boxes_json}")
    if smile_cascade is not None:
        print(f"{len(detect_smiles(frame, faces, smile_cascade))} yüz gülümsüyor")
    annotate(frame, faces, blur=blur, eye_cascade=eye_cascade, smile_cascade=smile_cascade)
    if output:
        write_image(output, frame)
        print(f"Sonuç kaydedildi: {output}")
    elif not boxes_json:
        cv2.imshow("Yuz Tespiti", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return len(faces)


def open_video_writer(path: str, fps: float, frame_size: Tuple[int, int]) -> cv2.VideoWriter:
    """Annotated kareleri yazmak için `mp4v` (MPEG-4) kodlu bir VideoWriter açar.

    `fps` geçersizse (kameralar sıklıkla 0 bildirir) 30 kullanılır. Yazıcı
    açılamazsa (desteklenmeyen uzantı/codec, yazılamayan klasör) açık hata verir.
    """
    fps = fps if fps and fps > 0 else 30.0
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise SystemExit(f"Video dosyası yazılamadı: {path} (ör. .mp4 uzantısı kullanın)")
    return writer


def run_stream(source: str, cascade, blur: bool = False, eye_cascade=None,
               output: Optional[str] = None, smile_cascade=None, **params) -> dict:
    """Kamera/video karelerinde yüz tespiti yapar.

    `output` verilmezse sonuç pencerede gösterilir (Q ile çıkılır). Verilirse
    işaretlenmiş (ve `blur=True` ise anonimleştirilmiş) kareler pencere açmadan bu
    video dosyasına yazılır; kaynak videonun FPS değeri korunur.
    Dönüş: `{"frames": işlenen kare, "frames_with_faces": yüz bulunan kare, "max_faces": karedeki en çok yüz}`.
    """
    # Sayı verilirse kamera index'i, değilse video dosyası olarak aç.
    camera = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not camera.isOpened():
        raise SystemExit(f"Video kaynağı açılamadı: {source}")

    stats = {"frames": 0, "frames_with_faces": 0, "max_faces": 0}
    writer = None
    prev = time.time()
    try:
        while True:
            ret, frame = camera.read()
            if not ret:  # Kamera görüntü vermezse / video biterse çık
                break

            now = time.time()
            fps = 1.0 / (now - prev) if now > prev else 0.0
            prev = now

            faces = detect_faces(frame, cascade, **params)
            stats["frames"] += 1
            stats["frames_with_faces"] += bool(faces)
            stats["max_faces"] = max(stats["max_faces"], len(faces))

            if output:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = open_video_writer(output, camera.get(cv2.CAP_PROP_FPS), (width, height))
                # Dosyaya yazılan videoda anlık işlem FPS'i anlamsız olduğundan gösterilmez.
                writer.write(annotate(frame, faces, blur=blur, eye_cascade=eye_cascade,
                                     smile_cascade=smile_cascade))
                continue

            cv2.imshow("Canli Yuz Tespiti", annotate(frame, faces, fps, blur=blur, eye_cascade=eye_cascade,
                                                     smile_cascade=smile_cascade))
            # Q tuşuna basılırsa çık
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        if not output:
            cv2.destroyAllWindows()

    if output:
        print(f"{stats['frames']} kare işlendi, {stats['frames_with_faces']} karede yüz bulundu "
              f"(karede en çok {stats['max_faces']}). Sonuç kaydedildi: {output}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Haar Cascade ile yüz tespiti")
    parser.add_argument("--source", default="0", help="Kamera index'i ya da video dosyası (varsayılan: 0)")
    parser.add_argument("--image", help="Kamera yerine tek bir görüntüde tespit yap")
    parser.add_argument("--output", help="Sonucu pencere yerine bu dosyaya kaydet: --image ile görüntü, "
                             "kamera/video ile .mp4 video")
    parser.add_argument("--boxes-json", default=None, metavar="DOSYA.json",
                        help="--image ile: yüz kutularını evaluate.py etiket biçiminde JSON'a yaz")
    parser.add_argument("--cascade", default=DEFAULT_CASCADE, help="Haar Cascade XML dosyası")
    parser.add_argument("--scale-factor", type=parse_scale_factor, default=1.3,
                        help="Her ölçek adımındaki küçültme oranı, > 1.0 (varsayılan: 1.3)")
    parser.add_argument("--min-neighbors", type=parse_min_neighbors, default=5,
                        help="Bir tespitin tutulması için gereken komşu sayısı, >= 0 (varsayılan: 5)")
    parser.add_argument("--min-size", type=parse_min_size, default=(30, 30), metavar="N|GxY",
                        help="Bundan küçük tespitleri at, ör. 60 ya da 60x80 piksel (varsayılan: 30)")
    parser.add_argument("--equalize", choices=EQUALIZE_MODES, default="none",
                        help="Tespitten önce gri görüntüde kontrast dengeleme: hist (global) ya da "
                             "clahe (uyarlamalı, loş ışıkta); varsayılan: none")
    parser.add_argument("--blur", action="store_true", help="Bulunan yüzleri bulanıklaştır (anonimleştirme)")
    parser.add_argument("--eyes", action="store_true", help="Yüzlerin içinde gözleri de tespit et ve işaretle")
    parser.add_argument("--eye-cascade", default=None,
                        help="Göz cascade XML dosyası (varsayılan: OpenCV ile gelen haarcascade_eye.xml)")
    parser.add_argument("--smiles", action="store_true",
                        help="Yüzlerin alt yarısında gülümseme tespit et, işaretle ve gülümseyen yüzleri say")
    parser.add_argument("--smile-cascade", default=None,
                        help="Gülümseme cascade XML dosyası (varsayılan: OpenCV ile gelen haarcascade_smile.xml)")
    args = parser.parse_args()
    if args.boxes_json and not args.image:
        parser.error("--boxes-json yalnızca --image ile kullanılabilir")

    cascade = load_cascade(args.cascade)
    eye_cascade = load_eye_cascade(args.eye_cascade) if args.eyes else None
    smile_cascade = load_smile_cascade(args.smile_cascade) if args.smiles else None
    params = {"scale_factor": args.scale_factor, "min_neighbors": args.min_neighbors,
              "min_size": args.min_size, "equalize": args.equalize}
    if args.image:
        run_image(args.image, cascade, args.output, blur=args.blur, eye_cascade=eye_cascade,
                  smile_cascade=smile_cascade, boxes_json=args.boxes_json, **params)
    else:
        run_stream(args.source, cascade, blur=args.blur, eye_cascade=eye_cascade,
                   output=args.output, smile_cascade=smile_cascade, **params)


if __name__ == "__main__":
    main()
