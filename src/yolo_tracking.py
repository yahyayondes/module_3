"""Modül 3 bitirme görevi: hazır YOLO + ByteTrack ile videoda takip ve hedefe kilitlenme.

Ne yapıyor, kısaca:
  Her karede YOLO nesneleri buluyor, ByteTrack bu kutulara kimlik (ID) veriyor.
  Üstüne bir hedef seçip ona "kilitleniyoruz": hedef kaybolursa önce tahminle bekliyoruz,
  uzun süre gelmezse ARAMA moduna geçiyoruz. Sonunda ID'lerin ne kadar istikrarlı kaldığını ölçüyoruz.

Çıktılar (--out_dir altında):
  track.mp4         kutular, ID'ler ve hedef durumu çizilmiş video
  tracks.csv        her karedeki her iz: frame, time_s, id, cls, name, conf, x1, y1, x2, y2
  target.csv        hedefin kare kare durumu (kontrol ekibine gidecek arayüz):
                    frame, time_s, state, id, cx, cy, w, h, conf
  id_summary.csv    her ID için: ilk/son kare, kaç karede görüldü, aradaki karelerin yüzde kaçı
  control.png       rastgele 20 karenin ızgarası (gözle kontrol için)

Kullanım:
  python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people --classes 0
  python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people --classes 0 --lock_frame 340
  python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people_botsort --classes 0 --tracker botsort.yaml
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Hedef durumlarının ekrandaki renkleri (BGR)
STATE_COLORS = {
    "BEKLE": (200, 200, 200),          # henüz hedef seçilmedi
    "TAKIP": (0, 200, 0),              # hedef bu karede görünüyor
    "KAYIP": (0, 200, 255),            # hedef yok, son hızıyla nerede olacağını tahmin ediyoruz
    "ARAMA": (0, 0, 255),              # çok uzun süredir yok, arama desenine geçme zamanı
    "YENIDEN_KILIT": (200, 0, 200),    # hedef yeni bir ID ile geri döndü, ona geçtik
}


def box_center(box):
    """xyxy kutudan merkez (cx, cy) ve boyut (w, h) çıkarır."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), np.array([x2 - x1, y2 - y1])


def id_color(track_id):
    """Her ID'ye sabit bir renk. Aynı ID her karede aynı renkte görünsün ki değişimi gözle fark edelim."""
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


class TargetLock:
    """Tek bir hedefe kilitlenmeyi yöneten küçük durum makinesi.

    TAKIP -> hedef ID bu karede var
    KAYIP -> hedef ID yok ama kısa süredir yok; son hızıyla konumunu tahmin ediyoruz
    ARAMA -> lost_to_search kareden uzun süredir yok
    YENIDEN_KILIT -> hedef kaybolduktan SONRA doğan bir ID, tahmini konumda ve benzer boydaysa ona geçiyoruz

    Neden "kaybolduktan sonra doğan" şartı var? Hedef görünürken zaten var olan bir ID, tanım gereği başka
    bir nesnedir. Kesişme anında hedefin hemen yanında duran kişiye atlamamak için bu şart şart.
    (T4 demosunda bu kural olmadan kilit 81 kare boyunca yanlış kişide kalmıştı.)
    """

    def __init__(self, target_id=None, lost_to_search=36):
        self.target = target_id
        self.lost_to_search = lost_to_search
        self.last_box = None
        self.velocity = np.zeros(2)    # piksel/kare
        self.frames_lost = 0
        self.known_ids = set()         # hedef görünürken ekranda olan ID'ler
        self.relocks = 0

    def step(self, tracks):
        """tracks: {id: (box, conf, cls)}. Dönen: (durum, kutu ya da None, conf ya da None)."""
        if self.target is None:
            return "BEKLE", None, None

        # 1) Hedef bu karede var mı?
        if self.target in tracks:
            box, conf, _ = tracks[self.target]
            if self.last_box is not None and self.frames_lost == 0:
                # hızı biraz yumuşatarak güncelliyoruz ki tek karelik titreme tahmini bozmasın
                step = box_center(box)[0] - box_center(self.last_box)[0]
                self.velocity = 0.7 * self.velocity + 0.3 * step
            self.last_box = box
            self.frames_lost = 0
            self.known_ids = set(tracks)
            return "TAKIP", box, conf

        # 2) Yok. Son hızıyla nerede olması gerektiğini tahmin edelim.
        self.frames_lost += 1
        if self.last_box is None:
            return "ARAMA", None, None
        shift = self.velocity * self.frames_lost
        predicted = self.last_box + np.r_[shift, shift]

        # 3) Kaybolduktan sonra doğmuş, tahmini konuma yakın ve benzer boyda bir ID var mı?
        p_center, p_size = box_center(predicted)
        best_id, best_dist = None, None
        for tid, (box, conf, _) in tracks.items():
            if tid in self.known_ids:
                continue  # bu ID hedef kaybolmadan önce de vardı, yani başka biri
            center, size = box_center(box)
            dist = np.linalg.norm(center - p_center)
            area_ratio = (size[0] * size[1]) / max(p_size[0] * p_size[1], 1)
            if dist < 1.5 * max(p_size) and 0.5 < area_ratio < 2.0:
                if best_dist is None or dist < best_dist:
                    best_id, best_dist = tid, dist
        if best_id is not None:
            self.target = best_id
            self.relocks += 1
            self.last_box, self.frames_lost = tracks[best_id][0], 0
            self.known_ids = set(tracks)
            return "YENIDEN_KILIT", tracks[best_id][0], tracks[best_id][1]

        state = "KAYIP" if self.frames_lost <= self.lost_to_search else "ARAMA"
        return state, predicted, None


def draw_frame(frame, tracks, names, state, target_id, target_box, idx, fps):
    out = frame.copy()
    for tid, (box, conf, cls) in tracks.items():
        x1, y1, x2, y2 = box.astype(int)
        color = id_color(tid)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{tid} {names[cls]} {conf:.2f}"
        cv2.putText(out, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Hedefi kalın çerçeveyle işaretle. KAYIP/ARAMA'daysa tahmini kutuyu kesik gibi ince çiziyoruz.
    color = STATE_COLORS[state]
    if target_box is not None:
        x1, y1, x2, y2 = np.asarray(target_box).astype(int)
        thickness = 4 if state in ("TAKIP", "YENIDEN_KILIT") else 1
        cv2.rectangle(out, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, thickness)

    banner = f"#{idx}  t={idx / fps:5.1f}s  HEDEF: {state}"
    if target_id is not None:
        banner += f"  (ID {target_id})"
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def make_contact_sheet(frames, path, cols=5):
    """Kareleri küçültüp ızgara halinde tek bir resme koyar (Modül 2'dekinin aynısı)."""
    h, w = frames[0].shape[:2]
    small = [cv2.resize(f, (w // 2, h // 2)) for f in frames]
    while len(small) % cols:
        small.append(np.zeros_like(small[0]))
    rows = [np.hstack(small[i:i + cols]) for i in range(0, len(small), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def find_possible_switches(life, first_box, last_box, names_of, fps):
    """Olası ID değişimlerini yakalamaya çalışır.

    Mantık: bir iz bittikten kısa süre sonra (1 sn içinde), aynı sınıftan yeni bir iz, eskisinin
    bittiği yerin yakınında doğuyorsa büyük ihtimalle aynı nesnedir ve takipçi ona yeni ID vermiştir.
    Bu kesin bir ölçüm değil, videoda hangi anlara bakman gerektiğini gösteren bir ipucu.
    """
    switches = []
    for old, frames_old in life.items():
        end = frames_old[-1]
        c_old, s_old = box_center(last_box[old])
        for new, frames_new in life.items():
            start = frames_new[0]
            if new == old or names_of[new] != names_of[old] or not end < start <= end + fps:
                continue
            c_new, _ = box_center(first_box[new])
            if np.linalg.norm(c_new - c_old) < 1.5 * max(s_old):
                switches.append((old, new, end, start))
    return switches


def main():
    ap = argparse.ArgumentParser(description="YOLO + ByteTrack ile takip ve hedef kilidi")
    ap.add_argument("video")
    ap.add_argument("--out_dir", default="outputs/track")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--tracker", default="bytetrack.yaml",
                    help="Ultralytics'in varsayılanı ByteTrack değil, o yüzden açıkça veriyoruz")
    ap.add_argument("--classes", type=int, nargs="*", default=None,
                    help="sadece bu sınıfları takip et (0 = person). Boş bırakırsan hepsi")
    ap.add_argument("--conf", type=float, default=None,
                    help="boş bırak: takip modunda Ultralytics 0.1 kullanıyor ki ByteTrack düşük güvenlileri görsün")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="0 = ilk GPU, cpu = işlemci. Boşsa otomatik")
    ap.add_argument("--target_id", type=int, default=None,
                    help="kilitlenecek ID (id_summary.csv'ye bakıp seçebilirsin)")
    ap.add_argument("--lock_frame", type=int, default=0,
                    help="--target_id yoksa: bu kareden itibaren ilk görülen EN BÜYÜK kutu hedef olur")
    ap.add_argument("--lost_to_search_s", type=float, default=3.0,
                    help="hedef kaç saniye görünmezse ARAMA'ya geçilsin (Modül 5'teki 3 sn kuralı)")
    ap.add_argument("--check", type=int, default=20, help="kontrol ızgarasındaki kare sayısı")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="işlerken pencerede göster (q ile çık)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_dir / "track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Çıktı videosu açılamadı: {out_dir / 'track.mp4'}")

    model = YOLO(a.model)
    names = model.names
    lock = TargetLock(a.target_id, lost_to_search=round(a.lost_to_search_s * fps))
    rng = np.random.default_rng(a.seed)
    check_idx = set(rng.choice(n_total, size=min(a.check, n_total), replace=False).tolist())

    track_rows, target_rows, check_frames = [], [], []
    life = defaultdict(list)        # id -> bu ID'nin göründüğü kareler
    first_box, last_box, cls_of = {}, {}, {}
    state_count = defaultdict(int)
    infer_ms = []

    t_start = time.perf_counter()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # persist=True: "bu kare bir öncekinin devamı, izleri unutma" demek.
            t0 = time.perf_counter()
            r = model.track(frame, persist=True, tracker=a.tracker, classes=a.classes, conf=a.conf,
                            imgsz=a.imgsz, device=a.device, verbose=False)[0]
            infer_ms.append((time.perf_counter() - t0) * 1000)

            # Bu karedeki izleri {id: (kutu, güven, sınıf)} sözlüğüne çeviriyoruz.
            # Henüz onaylanmamış kutuların ID'si olmayabilir, onları atlıyoruz.
            tracks = {}
            if r.boxes.is_track:
                for tid, box, conf, cls in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.cpu().numpy(),
                                               r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
                    tracks[tid] = (box, conf, cls)
                    life[tid].append(idx)
                    first_box.setdefault(tid, box)
                    last_box[tid] = box
                    cls_of[tid] = cls
                    track_rows.append([idx, round(idx / fps, 3), tid, cls, names[cls], round(conf, 3),
                                       *[round(float(v), 1) for v in box]])

            # Hedef seçilmediyse: --lock_frame'den sonra iz gördüğümüz ilk karede en büyük kutuyu hedef yapıyoruz.
            # (Gerçekte bunu operatör ekrana tıklayarak seçer; ID numaraları her çalıştırmada aynı
            # çıkmayabileceği için kare numarasıyla seçmek daha sağlam.)
            if lock.target is None and tracks and idx >= a.lock_frame:
                lock.target = max(tracks, key=lambda t: np.prod(box_center(tracks[t][0])[1]))
                print(f"Hedef otomatik seçildi: ID {lock.target} ({names[tracks[lock.target][2]]}), kare {idx}")

            state, t_box, t_conf = lock.step(tracks)
            state_count[state] += 1
            if t_box is not None:
                (cx, cy), (bw, bh) = box_center(t_box)
                target_rows.append([idx, round(idx / fps, 3), state, lock.target, round(cx, 1), round(cy, 1),
                                    round(bw, 1), round(bh, 1), "" if t_conf is None else round(t_conf, 3)])
            else:
                target_rows.append([idx, round(idx / fps, 3), state, lock.target, "", "", "", "", ""])

            vis = draw_frame(frame, tracks, names, state, lock.target, t_box, idx, fps)
            writer.write(vis)
            if idx in check_idx:
                check_frames.append(vis)
            if a.show:
                cv2.imshow("yolo_tracking", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            idx += 1
    finally:
        # Ne olursa olsun dosyaları düzgün kapatalım, yoksa mp4 bozuk kalabiliyor.
        cap.release()
        writer.release()
        if a.show:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start

    # --- Dosyaları yaz
    with open(out_dir / "tracks.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "id", "cls", "name", "conf", "x1", "y1", "x2", "y2"])
        wr.writerows(track_rows)
    with open(out_dir / "target.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "state", "id", "cx", "cy", "w", "h", "conf"])
        wr.writerows(target_rows)

    summary = []
    for tid, frames in sorted(life.items()):
        span = frames[-1] - frames[0] + 1
        summary.append([tid, names[cls_of[tid]], frames[0], frames[-1], len(frames), span,
                        round(len(frames) / span, 3)])
    with open(out_dir / "id_summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "name", "first", "last", "frames_seen", "span", "coverage"])
        wr.writerows(summary)
    if check_frames:
        make_contact_sheet(check_frames, out_dir / "control.png")

    # --- Ekrana özet
    names_of = {tid: names[c] for tid, c in cls_of.items()}
    print(f"\nKare: {idx} | işleme hızı: {idx / elapsed:.1f} FPS "
          f"(model+takip ortalama {np.mean(infer_ms):.1f} ms/kare, en kötü %95: {np.percentile(infer_ms, 95):.1f} ms)")
    per_class = defaultdict(int)
    for tid in life:
        per_class[names_of[tid]] += 1
    print(f"Toplam ID: {len(life)} | sınıflara göre: " + ", ".join(f"{k} {v}" for k, v in sorted(per_class.items())))

    print("\nEn uzun yaşayan 5 ID (coverage = ilk ve son görüldüğü kare arasındaki karelerin yüzde kaçında var):")
    for tid, name, first, last, seen, span, cov in sorted(summary, key=lambda r: -r[4])[:5]:
        print(f"  ID {tid:3d} {name:<10s} kare {first:4d}-{last:4d} ({span / fps:4.1f} sn) "
              f"görüldü {seen:4d} | coverage %{100 * cov:.0f}")

    switches = find_possible_switches(life, first_box, last_box, names_of, fps)
    if switches:
        print("\nOlası ID değişimleri (videoda bu anlara bak):")
        for old, new, end, start in switches:
            print(f"  ID {old} kare {end}'de bitti -> ID {new} kare {start}'de aynı yerde başladı")
    else:
        print("\nOlası ID değişimi bulunamadı.")

    print(f"\nHedef: ID {lock.target} | " + ", ".join(f"{k} {v}" for k, v in state_count.items())
          + f" | yeniden kilit: {lock.relocks}")
    print(f"Çıktılar: {out_dir}/track.mp4, tracks.csv, target.csv, id_summary.csv, control.png")


if __name__ == "__main__":
    main()
