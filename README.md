# OpenCV Canlı Yüz Tespiti (Haar Cascade)

Bu proje, **Python ve OpenCV** kullanılarak bilgisayar kamerası üzerinden **gerçek zamanlı yüz tespiti** yapılmasını sağlar. Projede, OpenCV’nin klasik ve hâlâ yaygın olarak kullanılan **Haar Cascade (CascadeClassifier)** yöntemi kullanılmıştır.

Proje; bilgisayarlı görü (Computer Vision) alanına giriş yapmak isteyenler için **temel–orta seviye**, öğretici ve sade bir örnek sunar.

---

## 🚀 Özellikler

* Gerçek zamanlı kamera görüntüsü veya video dosyası (`--source`)
* Tek görüntü üzerinde tespit ve sonucu dosyaya kaydetme (`--image`, `--output`); kutuları `evaluate.py` etiket biçiminde JSON'a yazma (`--boxes-json`, elle düzeltilip etiket seti başlangıcı olarak kullanılabilir; `--output` yoksa pencere açılmaz)
* Ekranda yüz sayısı ve FPS gösterimi
* Yüzleri bulanıklaştırarak anonimleştirme (`--blur`), kamera/video ve tek görüntüde
* Kamera/video sonucunu pencere yerine `.mp4` dosyasına kaydetme (`--source video.mp4 --output sonuc.mp4`); kaynak FPS korunur, işlenen/yüz bulunan kare sayısı yazdırılır
* Haar Cascade algoritması ile yüz tespiti
* Gülümseme tespiti ve gülümseyen yüz sayımı (`--smiles`): yalnızca yüzün alt yarısında aranır, yüz başına tek kutu (sarı)
* Etiketli görüntülerde IoU tabanlı precision / recall / F1 ve doğru tespitlerin ortalama IoU'su (kutu yerleşim kalitesi) değerlendirmesi (`evaluate.py`)
* Görüntü başına yanlış pozitif sayısı (FPPI; `evaluate.py` çıktısında ve `--sweep` tablosunda)
* Birden çok IoU eşiğinde (ör. 0.3 / 0.5 / 0.7) tek geçişte metrik tablosu (`evaluate.py --iou-levels`)
* Yüz boyutuna göre recall (küçük / orta / büyük yüz; `evaluate.py --size-bins`)
* Cascade güven skorlarıyla precision-recall eğrisi ve AP (Average Precision; `evaluate.py --ap`)
* Precision / recall / F1 için görüntü bazlı bootstrap ile %95 güven aralığı (`evaluate.py --bootstrap`)
* Hata görselleştirme: FP/FN içeren görüntüleri renkli kutularla kaydetme (`evaluate.py --save-errors`)
* Loş / düşük kontrastlı görüntüler için tespit öncesi kontrast dengeleme (`--equalize hist|clahe`, varsayılan `none`), `main.py` ve `evaluate.py`'de
* Minimum yüz boyutu filtresi (`--min-size N` ya da `GxY`, varsayılan 30): küçük yanlış pozitifleri azaltır, `main.py` ve `evaluate.py`'de
* Açık WIDER FACE veri setinin etiketlerini değerlendirme biçimine çevirme (`convert_wider.py`)
* `scaleFactor` × `minNeighbors` parametre taraması, F1'e göre sıralı tablo (`evaluate.py --sweep`)
* Aynı anda birden fazla yüz algılama
* Düşük donanım gereksinimi
* Anlaşılır ve düzenli kod yapısı

---

## 🧠 Kullanılan Teknolojiler

* **Python 3.x**
* **OpenCV (cv2)**
* **Haar Cascade Classifier**

---

## 📂 Proje Yapısı

```
.
├── main.py
├── evaluate.py
├── convert_wider.py
├── haarcascadefrontalface.xml
├── ornek1.png
├── tests/
├── requirements.txt
├── README.md
```

* `main.py` : Ana Python uygulama dosyası
* `haarcascadefrontalface.xml` : Eğitilmiş yüz tespit modeli
* `ornek1.png` : Örnek çıktı görüntüsü
* `evaluate.py` : Etiketli görüntülerde precision / recall / F1 ölçümü
* `convert_wider.py` : WIDER FACE `bbx_gt.txt` etiketlerini `evaluate.py` JSON biçimine çevirir
* `tests/` : Kamera gerektirmeyen birim testleri
* `README.md` : Proje dokümantasyonu

---

## ⚙️ Kurulum

### 1️⃣ Gerekli Kütüphaneyi Yükle

```bash
pip install -r requirements.txt
```

### 2️⃣ Haar Cascade Modelini İndir

`haarcascadefrontalface.xml` repoda hazır gelir. Dosya bulunamazsa program OpenCV ile birlikte kurulan `haarcascade_frontalface_default.xml` modeline düşer; farklı bir model için `--cascade yol/model.xml` kullanın.

---

## ▶️ Kullanım

Projeyi çalıştırmak için terminal veya komut satırında aşağıdaki komutu kullanın:

```bash
python main.py                                        # varsayılan kamera (0)
python main.py --source 1                             # farklı kamera
python main.py --source video.mp4                     # video dosyası
python main.py --image ornek1.png --output sonuc.png  # tek görüntü, sonucu kaydet
python main.py --scale-factor 1.1 --min-neighbors 6   # tespit parametreleri
python main.py --min-size 60                          # 60x60 pikselden küçük tespitleri at (60x80 de olur)
python main.py --image ornek1.png --blur --output anonim.png  # yüzleri bulanıklaştır
python main.py --source video.mp4 --blur --output anonim.mp4  # anonimleştirilmiş videoyu kaydet (pencere açılmaz)
python main.py --image ornek1.png --eyes --output gozler.png  # gözleri de işaretle (yeşil)
python main.py --eyes --eye-cascade haarcascade_eye.xml       # göz modelini elle ver
python main.py --image ornek1.png --smiles --output gulumseme.png  # gülümsemeleri işaretle (sarı) ve say
python main.py --image ornek1.png --boxes-json ornek1.json  # yüz kutularını evaluate.py etiket biçiminde kaydet
python main.py --smiles --smile-cascade haarcascade_smile.xml     # gülümseme modelini elle ver
python main.py --equalize clahe                                   # loş ortamda CLAHE ile kontrast dengele
```

`--equalize`, gri görüntüyü cascade'e vermeden önce kontrastını dengeler: `hist` global histogram eşitleme (`cv2.equalizeHist`), `clahe` 8x8 karolarda kontrast sınırlı uyarlamalı eşitleme (`clipLimit=2.0`; yerel aydınlatma farklarında daha güvenli). Her veri setinde işe yaramayabilir; etkisini `evaluate.py --equalize none|hist|clahe` ile aynı etiketlerde karşılaştırarak ölçün.

`--smiles`, OpenCV ile gelen `haarcascade_smile.xml` modelini kullanır ve her yüzün yalnızca alt yarısında (ağız bölgesi) arar; gülümseme cascade'i küçük desenlere çok tepki verdiği için `minNeighbors=20` ve `scaleFactor=1.7` ile çalışır, yüz başına en büyük tek kutu tutulur. Ekrana / çıktıya gülümseyen yüz sayısı (`Gulumseyen: N`) yazılır, `--image` ile terminale de basılır.

`--eyes`, varsayılan olarak OpenCV ile gelen `haarcascade_eye.xml` modelini kullanır (OpenCV paketiniz cascade dosyalarını içermiyorsa dosyayı [opencv/data/haarcascades](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) altından indirip `--eye-cascade` ile verin) ve gözleri yalnızca her yüzün üst yarısında arar (daha az yanlış pozitif, daha hızlı); yüz başına en fazla 2 göz işaretlenir.

Değerlendirme (etiketli görüntülerde precision / recall / F1):

```bash
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --iou 0.5
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ \
    --scale-factor 1.1 --min-neighbors 6 --min-size 40 --output-json metrics.json

# Hata analizi: en çok FP + FN yapılan 5 görüntüyü listele
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --worst 5

# Hatalı görüntüleri görsel olarak kaydet (mavi=TP, kırmızı=FP, sarı=kaçırılan yüz)
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --save-errors hatalar/

# Aynı tespitleri birden çok IoU eşiğinde puanla (kutu yerleşim hassasiyeti)
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --iou-levels 0.3,0.5,0.7
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --size-bins 48,96

# Cascade güven skorlarıyla (levelWeights) precision-recall eğrisi ve AP@0.5
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --ap --min-neighbors 1 --scale-factor 1.1
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --bootstrap 1000

# Kontrast dengelemenin etkisini ölç (none / hist / clahe; JSON'da "equalize")
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --equalize clahe

# Parametre taraması: her kombinasyon için precision / recall / F1, en iyisi en üstte
python evaluate.py --annotations etiketler.json --image-dir goruntuler/ --sweep \
    --sweep-scale 1.05,1.1,1.2,1.3 --sweep-neighbors 3,4,5,6,8 --output-json sweep.json
```

### WIDER FACE ile değerlendirme

Kendi etiketlerin yoksa açık [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) doğrulama setini kullanabilirsin (görüntüler ve etiketler ayrı indirilir, repoya eklenmez):

```bash
python convert_wider.py --gt wider_face_split/wider_face_val_bbx_gt.txt --output wider_val.json --min-face 30 --limit 200
python evaluate.py --annotations wider_val.json --image-dir WIDER_val/images --min-size 30
```

`--min-face` `sqrt(w*h)` değeri verilen pikselden küçük yüzleri atar; `--min-size` ile aynı tutulursa Haar Cascade'in zaten bulamayacağı küçük yüzler recall'u haksız yere düşürmez (yine de sonuç "≥30 px yüzlerde recall" olarak raporlanmalı). WIDER'ın `invalid` işaretli yüzleri varsayılan olarak atılır (`--keep-invalid` ile tutulur); filtre sonrası hiç etiketi kalmayan görüntüler atlanır, orijinalde yüz içermeyen görüntüler `--keep-empty` ile eklenebilir.

`etiketler.json` biçimi (kutular `x, y, w, h` piksel): `[{"file": "aile.jpg", "boxes": [[34, 50, 80, 80]]}]`. Bir tespit, eşleşmemiş bir etiketle IoU ≥ eşik ise doğru sayılır. Çıktıdaki `mean_iou`, doğru eşleşmelerin ortalama IoU'sudur; recall iyi ama `mean_iou` düşükse kutular yüzü kaymış ya da gereğinden geniş çiziyordur (hiç TP yoksa `n/a` / JSON'da `null`). `ms_per_image`, yalnızca tespit çağrısının görüntü başına ortalama süresidir (okuma/çizim hariç); `--sweep` tablosunda `ms/img` sütunu olarak da görünür, böylece daha küçük `scaleFactor` ile gelen F1 artışının hız maliyeti görülebilir. `fppi` görüntü başına ortalama yanlış pozitif sayısıdır (FP / görüntü; `--sweep` tablosunda `fppi` sütunu): 0.2, her 5 görüntüde bir sahte yüz kutusu demektir ve kamerada ne kadar "hayalet yüz" görüleceğini precision'dan daha doğrudan anlatır. JSON çıktısındaki `per_image` görüntü bazlı TP/FP/FN sayılarını içerir; `--worst N` en çok hata yapılan N görüntüyü yazdırır; `--save-errors DIR` FP ya da FN içeren her görüntüyü kutuları renklendirilmiş olarak (mavi = doğru tespit, kırmızı = yanlış tespit, sarı = kaçırılan yüz) aynı dosya adıyla `DIR` klasörüne kaydeder. `--iou-levels 0.3,0.5,0.7` tespiti bir kez yapıp her eşikte precision / recall / F1 tablosu yazdırır (JSON'da `by_iou`); eşik yükseldikçe F1 sert düşüyorsa dedektör yüzü buluyor ama kutuyu kaydırıyordur. Çıktı ayrıca etiketli yüzleri boyutlarına (`sqrt(w*h)` piksel) göre gruplayıp her grupta recall yazdırır (JSON'da `recall_by_size`); sınırlar `--size-bins` ile verilir (varsayılan `48,96` → <48, 48-96, ≥96). Kaçırılan yüzler küçük grupta toplanıyorsa `--min-size` ya da `scaleFactor` ayarına bakılmalıdır. `--ap`, her kutu için cascade'in son aşama ağırlığını (`detectMultiScale3(outputRejectLevels=True)` → `levelWeights`) güven skoru olarak kullanır, tahminleri bu skora göre sıralayıp precision-recall eğrisini ve PASCAL VOC tarzı tüm noktalarda enterpolasyonlu AP'yi `--iou` eşiğinde hesaplar (JSON'da `ap`: `ap`, `precision`, `recall` listeleri). Tek eşikteki F1'den farklı olarak tüm güven eşiklerini özetler; `minNeighbors` aday kutuları elediği için eğrinin daha geniş aralığı kapsaması adına düşük `--min-neighbors` (ör. 1) ile çalıştırmak önerilir. `--bootstrap N` görüntüleri N kez yerine koyarak yeniden örnekler ve her örnekte precision / recall / F1'i toplam TP/FP/FN'den yeniden hesaplayıp %95 güven aralığını (yüzdelik yöntemi) yazdırır (JSON'da `bootstrap`); yüzler değil görüntüler örneklenir, çünkü aynı fotoğraftaki yüzler bağımsız değildir. 30 görüntülük bir sette F1 aralığı genişse iki ayar arasındaki küçük fark gürültü olabilir. `--sweep` görüntüleri bir kez okuyup tüm kombinasyonları dener (`--min-size` ve `--equalize` taramada sabit tutulur). Aynı veride hem ayar seçip hem sonuç raporlamak iyimser olur; seçilen ayarı ayrı bir test kümesinde tekrar ölçün.

Testler (kamera gerekmez):

```bash
python -m pytest -q
```

* Kamera otomatik olarak açılır
* Algılanan yüzler mavi dikdörtgen ile işaretlenir
* Çıkmak için **Q** tuşuna basın

---

## 🔍 Nasıl Çalışır?

1. Kamera `cv2.VideoCapture()` ile açılır
2. Kameradan sürekli kareler (frame) alınır
3. Görüntü gri tona dönüştürülür
4. Haar Cascade modeli ile yüzler tespit edilir
5. Tespit edilen yüzlerin etrafına dikdörtgen çizilir
6. Görüntü gerçek zamanlı olarak ekranda gösterilir

---

## 📌 Teknik Notlar

* Haar Cascade algoritması **gri görüntü** üzerinde çalışır
* `scaleFactor`, `minNeighbors` ve `minSize` (`--min-size`) parametreleri doğruluk ve performansı doğrudan etkiler
* `--scale-factor` 1.0'dan büyük, `--min-neighbors` 0 ya da pozitif tam sayı olmalıdır; geçersiz değerler (`main.py` ve `evaluate.py`'de) OpenCV çalışmadan açık bir argparse hatasıyla reddedilir (aksi halde `scaleFactor=1.0` OpenCV assertion hatasıyla çöker, negatif `minNeighbors` ise kutuları gruplamadan onlarca yanlış tespit döndürür)
* Bu yöntem, derin öğrenme tabanlı modellere göre daha basit ancak oldukça hızlıdır

---

## 🧪 Geliştirme Fikirleri

* ~~Göz tespiti~~ (`--eyes`), ~~gülümseme tespiti~~ (`--smiles`)
* Derin öğrenme (DNN / CNN) tabanlı yüz tespiti
* Yüz tanıma (Face Recognition)

---

## 📜 Lisans

Bu proje **MIT Lisansı** altında paylaşılmaktadır. Eğitim ve kişisel projelerde özgürce kullanılabilir.

---

## ✍️ Not

Bu proje, OpenCV ve bilgisayarlı görü alanına sağlam bir temel atmak amacıyla hazırlanmıştır. Kod yapısı sade tutulmuş ve öğrenmeye odaklanılmıştır.
