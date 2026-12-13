# Modül 3: Derin Öğrenme ile Nesne Tespiti ve Takibi

İTÜ Halaskar İHA takımının yazılım yol haritasındaki 3. modülün (Derin Öğrenme ile Nesne Tespiti ve Takibi) çalışmaları ve bitirme görevi.

**Bitirme görevi:** Hazır bir YOLO modelini (eğitim yapmadan) bir videoda çalıştırmak, ByteTrack ile bir nesneye sabit ID vermek ve sonuç videosunu kaydetmek.
**Geçti ölçütü:** Nesneler kutulanıyor ve bir nesne videoda aynı ID'yi koruyor.

Ben bunu biraz genişlettim: takibin üstüne bir hedef seçip ona kilitlenen küçük bir durum makinesi ekledim (TAKIP / KAYIP / ARAMA), ID'lerin ne kadar istikrarlı kaldığını ölçtüm ve aynı videoyu farklı takipçilerle karşılaştırdım.

## Bu modülde neler öğrendim

Her konuyu modelsiz, küçük bir demo betiğiyle denedim. Demolar sadece NumPy, OpenCV ve Matplotlib kullanıyor, saniyeler içinde CPU'da çalışıyor.

### 1. Nesne tespiti (`src/detection_demo.py`)
- YOLO her nesne için **kutu + sınıf + güven skoru** veriyor. 640'lık girişte 8400 aday konumda tahmin yapıyor, fazlalıkları NMS temizliyor.
- **IoU** acımasız bir ölçü: 200 piksellik bir kutu 20 piksel kayınca IoU 0.68'e düşüyor.
- **NMS eşiği** bir denge: düşük tutunca yan yana duran iki nesneden biri siliniyor, yüksek tutunca aynı nesneye iki kutu kalıyor.
- **Precision / recall / mAP:** `conf` eşiğini düşürdükçe recall artıyor, precision düşüyor. mAP50 kutunun sadece "yaklaşık doğru yerde" olmasına bakıyor; mAP50-95 düzgün oturmasını da ödüllendiriyor. Demoda kutu konum hatası 0.03'ten 0.12'ye çıkınca mAP50 neredeyse aynı kalırken (0.887 → 0.861) mAP50-95 yarıdan fazla düştü (0.735 → 0.311). İHA'da hedefin yerdeki konumunu kutu merkezinden hesaplayacağımız için bu önemli.
- Güncel Ultralytics modeli **YOLO26**. Ben `yolo26n` (en küçüğü, 2.4M parametre) kullandım, çünkü araç üzerindeki bilgisayar da küçük olacak.

### 2. Veri seti ve etiketleme (`src/dataset_demo.py`)
- YOLO etiket formatı: her görüntü için bir `.txt`, her satırda `sınıf x_merkez y_merkez genişlik yükseklik`, hepsi 0–1 arasına normalize.
- Etiket hatalarının bir kısmını otomatik denetleyici yakalıyor ama hepsini değil: 640×480 görüntüyü 640×640 sanıp normalize etmek tüm değerleri 0–1 arasında bırakıyor, sadece gözle fark ediliyor.
- **Sızıntı:** Videodan çıkan kareleri rastgele bölünce ardışık, neredeyse aynı kareler hem eğitime hem doğrulamaya düşüyor. Hiçbir şey öğrenmeyen "ezberci" bir model bile rastgele bölmede IoU 0.93 aldı, uçuş bazlı bölmede 0.10. Kural: uçuş / video / gün bazında böl.
- **Augmentation:** Renk dönüşümleri kutuyu değiştirmiyor, geometrik olanlar değiştiriyor. Yassı bir nesneyi 30° döndürünce kutu gerçek boyundan 1.5 kat büyük çıktı, yani döndürmeyi küçük açılarla kullanmak lazım. Aşağı bakan kamerada dikey çevirme mantıklı, ileri bakan kamerada değil.

### 3. Model eğitimi (`src/finetune_demo.py`)
- **Transfer learning:** Önceden eğitilmiş gövdeyi koruyup sadece kendi sınıflarıma uyarlamak, sıfırdan eğitmekten çok daha iyi. Sınıf başına 10 örnekle sıfırdan 0.56, ön eğitimli + augmentation ile 0.83 doğruluk aldım.
- Çok az veride tüm ağı eğitmek gövdeyi dondurmaktan daha kötü çıkabiliyor (aşırı öğrenme).
- **Aşırı öğrenmeyi** eğitim kaybı düşmeye devam ederken doğrulama kaybının yükselmesinden tanıyorum. `patience` ile eğitim otomatik duruyor, `best.pt` zaten en iyi epoch'u saklıyor.
- **Hata analizi:** Tek bir mAP değeri sorunun nerede olduğunu söylemiyor. Demoda genel doğruluk 0.83'tü ama "küçük ve gürültülü" örneklerde 0.57'ydi. Aynı sayıda yeni örneği rastgele değil de o zayıf koşuldan ekleyince o koşuldaki doğruluk 0.56'dan 0.66'ya çıktı.

### 4. Çoklu nesne takibi (`src/tracking_demo.py`)
- Tespit her kareye sıfırdan bakıyor; takip her nesneye kimlik verip bunu kareler boyunca koruyor.
- Döngü: Kalman ile tahmin → IoU ile eşleştir (Macar algoritması) → güncelle → yeni iz başlat / eskiyi sil.
- **ByteTrack'in fikri:** Düşük güvenli tespitleri çöpe atmamak. Kapanmaya başlayan nesnenin güveni düşüyor; ikinci bir eşleştirme turu bu tespitlerle mevcut izleri sürdürüyor (ama yeni iz başlatmıyor). Demoda küçük nesnenin takip edildiği karelerin oranı %54'ten %80'e çıktı.
- **Kamera hareketi:** Kamera bir anda kayınca bütün ID'ler yenilendi (4 yerine 13 ID). BoT-SORT'un eklediği kamera hareketi telafisi (GMC) bunu tamamen düzeltti. İHA'da kamera hiç durmadığı için bu kritik.
- **Hedefe kilitlenme:** Hedef kaybolunca "tahmini konuma en yakın kutuya atla" demek tehlikeli; demoda kilit kesişme anında yanındaki kişiye geçti ve 81 kare yanlış hedefte kaldı. Bu yüzden kayıpken sadece hedef kaybolduktan **sonra** doğan ID'leri aday sayıyorum.

## Proje yapısı

```
module_3/
├── src/
│   ├── yolo_tracking.py      # bitirme görevi: YOLO + ByteTrack + hedef kilidi
│   ├── detection_demo.py     # IoU, NMS, precision/recall/mAP
│   ├── dataset_demo.py       # etiket formatı, sızıntı, augmentation
│   ├── finetune_demo.py      # transfer learning, aşırı öğrenme, hata analizi
│   └── tracking_demo.py      # sıfırdan küçük bir ByteTrack + kilit durum makinesi
├── scripts/
│   ├── check_env.py          # PyTorch GPU'yu görüyor mu, model ne kadar hızlı
│   └── download_data.sh      # videoları indirir, sha256 ile kontrol eder
├── run.sh                    # bitirme görevini baştan sona çalıştırır, logs/ altına kaydeder
├── requirements.txt
└── outputs/                  # sonuçlar (videolar .gitignore'da, CSV ve PNG'ler repoda)
```

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt     # PyTorch birkaç GB, biraz sürüyor

python scripts/check_env.py         # GPU görünüyor mu?
bash scripts/download_data.sh       # videoları data/ altına indirir
```

`requirements.txt` içindeki `lap` paketi takipteki eşleştirme için gerekli. Ultralytics normalde onu kendisi kurmaya çalışıyor ama ben baştan sabitledim.

## Kullandığım videolar

Kendim video çekmek yerine açık lisanslı hazır videolar kullandım:

| Dosya | Kaynak | Lisans | İçerik |
|---|---|---|---|
| `data/people.mp4` | [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (`people-detection.mp4`) | CC-BY-4.0 | Odaya yukarıdan bakan kamera, insanlar tek tek ve gruplar halinde geçiyor. 768×432, 12 FPS, 50 sn |
| `data/parking.mp4` | [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (`person-bicycle-car-detection.mp4`) | CC-BY-4.0 | Otoparka yukarıdan bakış: yaya, bisikletli, araba. 768×432, 12 FPS, 54 sn |

Videolar Intel IoT DevKit'e ait, CC-BY-4.0 lisansıyla kullanıyorum.

## Nasıl yaptım

**1. Ortamı kontrol ettim**
```bash
python scripts/check_env.py
```
PyTorch'un GPU'yu gördüğünü, modelin ne kadar hızlı çalıştığını ve kurulu `bytetrack.yaml` ayarlarını yazdırıyor. ByteTrack'in varsayılan eşikleri sürümden sürüme değişmiş; internetteki örneklerde farklı sayılar var. Bu yüzden ezberlemek yerine kurulu dosyayı okudum (`ultralytics 8.4.234`: `track_high_thresh 0.25`, `track_low_thresh 0.1`, `new_track_thresh 0.25`, `track_buffer 30`, `match_thresh 0.8`).

**2. Kişi videosunda ByteTrack ile takip (bitirme görevi)**
```bash
python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people --classes 0 --lock_frame 340 --device 0
```
- `--classes 0`: sadece insanları takip et. Bunu vermeden çalıştırınca model kapı kenarındaki bir kişiyi bir süre "cat", bir sandalyeyi de "chair" olarak görüyordu.
- `--tracker bytetrack.yaml` betikte varsayılan. Ultralytics'in kendi varsayılan takipçisi artık ByteTrack değil, bu yüzden açıkça veriyorum.
- `--lock_frame 340`: 340. kareden sonra görülen en büyük kişiyi hedef yap. ID numaraları her çalıştırmada aynı çıkmayabileceği için hedefi kare numarasıyla seçiyorum. Gerçekte bunu operatör ekrana tıklayarak seçer.
- `conf` vermiyorum: takip modunda Ultralytics bunu 0.1 yapıyor ki ByteTrack'in ikinci turu düşük güvenli tespitleri görebilsin.

Her karede: YOLO → ByteTrack → hedef durum makinesi → çizim. Çıktılar:
- `outputs/people/track.mp4`: ID'ler ve hedef durumu çizilmiş video. Her ID'nin sabit bir rengi var, değişimi gözle fark edeyim diye.
- `outputs/people/tracks.csv`: her karedeki her iz (`frame, time_s, id, cls, name, conf, x1, y1, x2, y2`)
- `outputs/people/target.csv`: hedefin kare kare durumu (`frame, time_s, state, id, cx, cy, w, h, conf`). Eğitim dokümanındaki "iki ekip arasındaki arayüzü baştan sabitleyin" önerisine göre kontrol ekibine gidecek veri bu.
- `outputs/people/id_summary.csv`: her ID'nin ilk ve son karesi, kaç karede görüldüğü
- `outputs/people/control.png`: gözle kontrol için rastgele 20 kare

![Kişi videosu kontrol ızgarası](outputs/people/control.png)

**3. Aynı videoyu farklı takipçilerle denedim**
```bash
python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people_botsort --classes 0 --lock_frame 340 --tracker botsort.yaml --device 0
```

**4. Yukarıdan bakan otopark videosunu denedim**
```bash
python src/yolo_tracking.py data/parking.mp4 --out_dir outputs/parking --device 0
```
Bu video İHA'nın bakış açısına en yakın olanı, o yüzden tüm sınıflarla çalıştırdım.

Hepsini tek seferde çalıştırmak için:
```bash
./run.sh
```

## Sonuç

**Kişi videosu, ByteTrack:**
```
Kare: 596 | Toplam ID: 8 (hepsi person)
ID 7  kare 339-402 (5.3 sn) | görüldüğü kare 64/64 | coverage %100
ID 3  kare 180-250 (5.9 sn) | görüldüğü kare 69/71 | coverage %97
Olası ID değişimi: ID 8 kare 356'da bitti -> ID 11 kare 358'de aynı yerde başladı
Hedef (ID 7): TAKIP 63 kare, KAYIP 36 kare, ARAMA 157 kare, yeniden kilit 0
```
İşleme hızı (RTX 3050): _GPU'da çalıştırınca eklenecek_

- 339–402. kareler arasında üç kişi aynı anda odada ve birbirlerinin önünden geçiyorlar. Hedef olarak seçtiğim kareli gömlekli adam (ID 7) bu kalabalığın içinden geçerken **64 karenin hepsinde aynı ID'yi korudu.**
- Hedef odadan çıkınca durum makinesi 36 kare (12 FPS'te tam 3 saniye) KAYIP'ta bekledi, sonra ARAMA'ya geçti. Hedef başka birine atlamadı.

**Bitirme ölçütü karşılandı.**

**Ama bir ID değişimi de var, ve sebebi öğretici:** Betiğin "olası ID değişimi" uyarısı 356–358. karelere işaret etti. O karelere tek tek baktım:
- 350–356: Dedektör siyah elbiseli kadınla şapkalı adamı tek bir geniş kutu olarak görüyor (ID 8).
- 354: Şapkalı adam ayrı bir kutu alıyor (ID 10).
- 357: Kadın adamın arkasında kalıyor, ID 8 kayboluyor.
- 358: Kadın geri çıkıyor. Ama ID 8'in son kutusu iki kişilik geniş kutu olduğu için kadının yeni, dar kutusuyla örtüşmesi düşük kalıyor. ByteTrack eşleştiremiyor ve kadına **yeni bir ID (11)** veriyor.

Yani sorun takipçide başlamıyor, dedektörün iki kişiyi tek kutuda birleştirmesinden başlıyor.

**Takipçi karşılaştırması (aynı video, aynı model):**

| Takipçi | Toplam ID | Kadın kaç ID aldı? |
|---|---|---|
| ByteTrack | 8 | 2 (8 → 11) |
| BoT-SORT | 7 | 1 |
| Ultralytics Tracker (yeni varsayılan) | 7 | 1 |

BoT-SORT ve Ultralytics'in kendi takipçisi bu değişimi yapmadı. Ultralytics'in varsayılanı neden artık ByteTrack değil sorusunun bu videodaki cevabı bu.

**Otopark videosu (yukarıdan bakış):**
```
Toplam ID: 11 | boat 1, car 2, person 4, sports ball 1, tennis racket 3
```
Yayalar ve arabalar düzgün takip ediliyor, ama bisiklet bir "tennis racket", bir "boat", bir "sports ball" oluyor; bir araba da kısa süre "boat" olarak görünüyor. Model COCO ile eğitildi ve COCO'daki fotoğrafların çoğu yerden, yandan çekilmiş. Yukarıdan bakınca bisiklet modelin hiç görmediği bir şekle dönüşüyor. T2 ve T3'te öğrendiğim **alan farkı** tam olarak bu: İHA görüntüsünde güvenilir bir tespit için kendi verimizle fine-tuning şart.

## Buradan çıkardığım dersler

- "Aynı ID'yi korudu mu?" sorusunu sadece sayılarla değil, videodaki şüpheli anlara bakarak cevaplamak gerekiyor. Betiğin olası ID değişimi listesi bana nereye bakacağımı gösterdi.
- Takip, tespit kadar iyi. Dedektör iki kişiyi tek kutuya koyunca takipçi de karışıyor.
- Hedefe yeniden kilitlenirken temkinli olmak gerekiyor. Yanlış hedefe kilitlenmek, hedefi bir süre kaybetmekten çok daha kötü.

## Sonraki adımlar

- Modül 1'den kalan Görev 7: NVIDIA Container Toolkit ile aynı betiği Docker içinde GPU'da çalıştırmak
- Modül 4: Aynı modeli ONNX'e çevirip hızını karşılaştırmak
- İsteğe bağlı: Colab'da küçük bir veri setiyle fine-tuning denemek
