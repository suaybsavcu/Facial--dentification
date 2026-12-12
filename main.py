"""OpenCV Haar Cascade ile canlı (kamera/video) veya tek görüntü üzerinde yüz tespiti.

Kullanım:
    python main.py                          # varsayılan kamera
    python main.py --source video.mp4       # video dosyası
    python main.py --image ornek1.png --output sonuc.png   # tek görüntü
"""
import argparse
import os
import time
from typing import Optional, Sequence, Tuple

# OpenCV kütüphanesini projeye dahil ediyoruz.
import cv2
import numpy as np

DEFAULT_CASCADE = "haarcascadefrontalface.xml"
Box = Tuple[int, int, int, int]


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
                 min_size: Tuple[int, int] = (30, 30)) -> Sequence[Box]:
    """BGR görüntüdeki yüzleri (x, y, w, h) kutuları olarak döndürür."""
    # Haar Cascade gri görüntü üzerinde çalışır.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=scale_factor,
                                     minNeighbors=min_neighbors, minSize=min_size)
    return [tuple(int(v) for v in f) for f in faces]


def draw_faces(frame: np.ndarray, faces: Sequence[Box], fps: Optional[float] = None) -> np.ndarray:
    """Yüzlerin etrafına mavi dikdörtgen, sol üste yüz sayısı (ve varsa FPS) yazar."""
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    label = f"Yuz: {len(faces)}" + (f"  FPS: {fps:.1f}" if fps else "")
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def run_image(path: str, cascade, output: Optional[str], **params) -> int:
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Görüntü okunamadı: {path}")
    faces = detect_faces(frame, cascade, **params)
    print(f"{path}: {len(faces)} yüz bulundu")
    draw_faces(frame, faces)
    if output:
        cv2.imwrite(output, frame)
        print(f"Sonuç kaydedildi: {output}")
    else:
        cv2.imshow("Yuz Tespiti", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return len(faces)


def run_stream(source: str, cascade, **params) -> None:
    # Sayı verilirse kamera index'i, değilse video dosyası olarak aç.
    camera = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not camera.isOpened():
        raise SystemExit(f"Video kaynağı açılamadı: {source}")

    prev = time.time()
    while True:
        ret, frame = camera.read()
        if not ret:  # Kamera görüntü vermezse / video biterse çık
            break

        now = time.time()
        fps = 1.0 / (now - prev) if now > prev else 0.0
        prev = now

        faces = detect_faces(frame, cascade, **params)
        cv2.imshow("Canli Yuz Tespiti", draw_faces(frame, faces, fps))

        # Q tuşuna basılırsa çık
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Haar Cascade ile yüz tespiti")
    parser.add_argument("--source", default="0", help="Kamera index'i ya da video dosyası (varsayılan: 0)")
    parser.add_argument("--image", help="Kamera yerine tek bir görüntüde tespit yap")
    parser.add_argument("--output", help="--image ile: sonucu pencere yerine bu dosyaya kaydet")
    parser.add_argument("--cascade", default=DEFAULT_CASCADE, help="Haar Cascade XML dosyası")
    parser.add_argument("--scale-factor", type=float, default=1.3)
    parser.add_argument("--min-neighbors", type=int, default=5)
    args = parser.parse_args()

    cascade = load_cascade(args.cascade)
    params = {"scale_factor": args.scale_factor, "min_neighbors": args.min_neighbors}
    if args.image:
        run_image(args.image, cascade, args.output, **params)
    else:
        run_stream(args.source, cascade, **params)


if __name__ == "__main__":
    main()
