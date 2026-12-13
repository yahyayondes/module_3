"""
Modül 3 / T4 demo: çoklu nesne takibi (tracking-by-detection) ve hedefe kilitlenme.

Model kullanmaz. "Dedektör" çıktısını (kutu + güven) sentetik üretir, üstüne sıfırdan
yazılmış küçük bir ByteTrack koyar. Sadece numpy + matplotlib.

Çalıştırma:
    python src/tracking_demo.py --out_dir outputs/t4

Karşılaştırılan takipçiler:
  1) Saf IoU     : Kalman yok, kayıp iz hemen silinir (buffer=0), sadece yüksek güvenli tespit
  2) SORT benzeri: Kalman + buffer=30, sadece yüksek güvenli tespit
  3) ByteTrack   : (2) + düşük güvenli tespitlerle ikinci eşleştirme turu
  4) ByteTrack + GMC: (3) + kamera hareketi telafisi (BoT-SORT'un eklediği fikir)

Not: Gerçek ByteTrack eşleştirmede Macar algoritmasını (optimal atama) kullanır. Burada
okunabilirlik için açgözlü (en yüksek IoU önce) eşleştirme var; bu senaryoda sonuç aynı.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W, H, N_FRAMES = 640, 480, 150


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def greedy_match(iou, min_iou):
    """En yüksek IoU'lu çiftten başlayarak eşleştir. Dönen: [(satır, sütun)], eşleşmeyen satırlar, sütunlar."""
    pairs = []
    if iou.size:
        iou = iou.copy()
        while True:
            r, c = np.unravel_index(np.argmax(iou), iou.shape)
            if iou[r, c] < min_iou:
                break
            pairs.append((r, c))
            iou[r, :] = -1
            iou[:, c] = -1
    rows = set(range(iou.shape[0])) - {p[0] for p in pairs}
    cols = set(range(iou.shape[1])) - {p[1] for p in pairs}
    return pairs, sorted(rows), sorted(cols)


def xyxy_to_cxcywh(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


def cxcywh_to_xyxy(s):
    w, h = max(s[2], 2), max(s[3], 2)
    return np.array([s[0] - w / 2, s[1] - h / 2, s[0] + w / 2, s[1] + h / 2])


# ---------------------------------------------------------------------------
# Kalman filtresi: durum = [cx, cy, w, h, vx, vy, vw, vh], sabit hız modeli
# (Modül 2'deki Kalman'ın kutu versiyonu)
# ---------------------------------------------------------------------------
class KalmanBox:
    F = np.eye(8)
    F[:4, 4:] = np.eye(4)
    Hm = np.eye(4, 8)
    Q = np.diag([1, 1, 1, 1, 0.3, 0.3, 0.05, 0.05])
    R = np.diag([4, 4, 9, 9])

    def __init__(self, box):
        self.x = np.r_[xyxy_to_cxcywh(box), np.zeros(4)]
        self.P = np.diag([10, 10, 10, 10, 100, 100, 25, 25]).astype(float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, box):
        z = xyxy_to_cxcywh(box)
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def shift(self, dx, dy):  # kamera hareketi telafisi: tahmini görüntüde kaydır
        self.x[0] += dx
        self.x[1] += dy

    def box(self):
        return cxcywh_to_xyxy(self.x[:4])


class Track:
    def __init__(self, tid, box, score, use_kalman):
        self.id = tid
        self.kf = KalmanBox(box) if use_kalman else None
        self.last = np.asarray(box, float)
        self.score = score
        self.state = "tracked"  # tracked | lost
        self.miss = 0

    def predict(self):
        if self.kf:
            self.kf.predict()

    def shift(self, dx, dy):
        if self.kf:
            self.kf.shift(dx, dy)
        else:
            self.last = self.last + [dx, dy, dx, dy]

    def box(self):
        return self.kf.box() if self.kf else self.last

    def update(self, box, score):
        if self.kf:
            self.kf.update(box)
        self.last = np.asarray(box, float)
        self.score = score
        self.state = "tracked"
        self.miss = 0


# ---------------------------------------------------------------------------
# ByteTrack (sadeleştirilmiş). Parametre adları Ultralytics'in bytetrack.yaml'ı ile aynı.
# ---------------------------------------------------------------------------
class Tracker:
    def __init__(self, use_kalman=True, two_stage=True, track_buffer=30,
                 track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.6,
                 match_thresh=0.8, gmc=False):
        self.use_kalman = use_kalman
        self.two_stage = two_stage
        self.buffer = track_buffer
        self.high = track_high_thresh
        self.low = track_low_thresh
        self.new = new_track_thresh
        self.min_iou = 1 - match_thresh  # match_thresh bir MALİYET eşiği: 1 - IoU <= 0.8 -> IoU >= 0.2
        self.gmc = gmc
        self.tracks = []
        self.next_id = 1

    def update(self, boxes, scores, cam_shift=(0.0, 0.0)):
        # 1) Tüm izleri bir kare ileri tahmin et (+ kamera hareketi telafisi)
        for t in self.tracks:
            t.predict()
            if self.gmc:
                t.shift(*cam_shift)
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float)
        hi = np.where(scores >= self.high)[0]
        lo = np.where((scores > self.low) & (scores < self.high))[0]

        # 2) Birinci tur: tüm izler (takipte + kayıp) <-> yüksek güvenli tespitler
        pool = self.tracks
        pred = np.array([t.box() for t in pool]).reshape(-1, 4)
        pairs, um_t, um_d = greedy_match(iou_matrix(pred, boxes[hi]), self.min_iou)
        for r, c in pairs:
            pool[r].update(boxes[hi[c]], scores[hi[c]])
        left_hi = [hi[c] for c in um_d]

        # 3) İkinci tur (ByteTrack'in farkı): eşleşmeyen TAKİPTEKİ izler <-> düşük güvenli tespitler
        um_tracks = [pool[r] for r in um_t]
        if self.two_stage and len(lo):
            cand = [t for t in um_tracks if t.state == "tracked"]
            pred2 = np.array([t.box() for t in cand]).reshape(-1, 4)
            pairs2, _, _ = greedy_match(iou_matrix(pred2, boxes[lo]), 0.5)
            for r, c in pairs2:
                cand[r].update(boxes[lo[c]], scores[lo[c]])
            um_tracks = [t for t in um_tracks if t.miss == 0 and t.state == "tracked" and
                         not any(t is cand[r] for r, _ in pairs2)] + \
                        [t for t in um_tracks if t.state == "lost"]

        # 4) Eşleşmeyen izler kayıp sayılır; buffer'ı aşan silinir
        for t in um_tracks:
            t.state = "lost"
            t.miss += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.buffer]

        # 5) Eşleşmeyen ve yeterince güvenli yüksek tespitlerden yeni iz başlat
        for d in left_hi:
            if scores[d] >= self.new:
                self.tracks.append(Track(self.next_id, boxes[d], scores[d], self.use_kalman))
                self.next_id += 1

        # Çıktı: sadece bu karede güncellenen izler (Ultralytics da kayıp izleri yazdırmaz)
        return {t.id: t.last.copy() for t in self.tracks if t.state == "tracked"}


# ---------------------------------------------------------------------------
# Sahne: 4 nesne. A ve B birbirinin önünden geçiyor (kapanma), C küçük, D sonradan giriyor.
# ---------------------------------------------------------------------------
def make_scene(rng, jolt=False):
    objs = {
        "A": dict(p=np.array([60.0, 200.0]), v=np.array([3.5, 0.0]), s=(44, 44), t=(0, N_FRAMES)),
        "B": dict(p=np.array([560.0, 212.0]), v=np.array([-3.5, 0.0]), s=(40, 40), t=(0, N_FRAMES)),
        "C": dict(p=np.array([80.0, 400.0]), v=np.array([2.5, -1.2]), s=(20, 20), t=(0, N_FRAMES)),
        "D": dict(p=np.array([600.0, 90.0]), v=np.array([-3.0, 0.4]), s=(36, 36), t=(30, 120)),
    }
    cam = np.zeros(2)
    frames = []
    for f in range(N_FRAMES):
        shift = np.array([30.0, 0.0]) if (jolt and 95 <= f < 98) else np.zeros(2)  # ani kamera kayması
        cam += shift
        gts, boxes, scores = {}, [], []
        for name, o in objs.items():
            if not o["t"][0] <= f < o["t"][1]:
                continue
            c = o["p"] + o["v"] * (f - o["t"][0]) + cam
            w, h = o["s"]
            box = np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
            gts[name] = box
            if name == "B" and 64 <= f <= 80:  # B, A'nın arkasında kalıyor
                if 69 <= f <= 75:
                    continue  # tamamen kapalı: hiç tespit yok
                conf = rng.uniform(0.15, 0.4)  # kısmen kapalı: düşük güven
            elif name == "C":
                if rng.random() < 0.12:
                    continue  # küçük nesne arada kaçırılıyor
                conf = rng.uniform(0.35, 0.75)
            else:
                conf = rng.uniform(0.65, 0.95)
            noise = rng.normal(0, 1.5, 4)
            boxes.append(box + noise)
            scores.append(conf)
        for _ in range(rng.poisson(0.4)):  # arka planda sahte, düşük güvenli tespit
            x, y = rng.uniform(0, W - 40), rng.uniform(0, H - 40)
            boxes.append([x, y, x + 30, y + 30])
            scores.append(rng.uniform(0.1, 0.45))
        # GMC'nin tahmini (gerçekte arka planda optik akış + RANSAC ile bulunur, Modül 2)
        est_shift = shift + rng.normal(0, 1.0, 2) if jolt else np.zeros(2)
        frames.append(dict(gt=gts, boxes=np.array(boxes).reshape(-1, 4),
                           scores=np.array(scores), cam_shift=est_shift))
    return frames


def run(tracker, frames):
    return [tracker.update(fr["boxes"], fr["scores"], fr["cam_shift"]) for fr in frames]


def evaluate(frames, outputs):
    """Her gerçek nesne için: kaç farklı ID aldı, kaç ID değişimi oldu, görünür karelerin
    yüzde kaçında doğru kutulandı. Ayrıca toplam ID sayısı."""
    stats = {}
    for name in ("A", "B", "C", "D"):
        ids, switches, covered, visible, prev = [], 0, 0, 0, None
        for fr, out in zip(frames, outputs):
            if name not in fr["gt"]:
                continue
            visible += 1
            if not out:
                continue
            tid = list(out.keys())
            iou = iou_matrix(fr["gt"][name], np.array(list(out.values())))[0]
            j = int(np.argmax(iou))
            if iou[j] >= 0.5:
                covered += 1
                if prev is not None and tid[j] != prev:
                    switches += 1
                prev = tid[j]
                if tid[j] not in ids:
                    ids.append(tid[j])
        stats[name] = dict(ids=ids, switches=switches, coverage=covered / max(visible, 1))
    all_ids = set()
    for out in outputs:
        all_ids |= set(out.keys())
    return stats, len(all_ids)


# ---------------------------------------------------------------------------
# Hedefe kilitlenme: TAKIP -> KAYIP (tahminle devam) -> ARAMA
# ---------------------------------------------------------------------------
class TargetLock:
    def __init__(self, lost_to_search=15, careful=True):
        """careful=True : kayıpken sadece hedef kaybolduktan SONRA doğan ID'ler aday olabilir
                         (zaten var olan bir ID başka bir nesnedir, ör. hemen yanından geçen A).
           careful=False: tahmini konuma yakın HERHANGİ bir ize atla (tehlikeli)."""
        self.careful = careful
        self.known_ids = set()
        self.target = None
        self.last = None
        self.vel = np.zeros(2)
        self.lost = 0
        self.lost_to_search = lost_to_search  # 30 FPS'te 15 kare = 0.5 sn (Modül 5'te 3 sn)
        self.relocks = 0

    def step(self, out):
        if self.target is None:
            return "BEKLE", None
        if self.target in out:
            box = out[self.target]
            c = xyxy_to_cxcywh(box)[:2]
            if self.last is not None and self.lost == 0:
                self.vel = 0.7 * self.vel + 0.3 * (c - xyxy_to_cxcywh(self.last)[:2])
            self.last, self.lost = box, 0
            self.known_ids = set(out.keys())  # hedef görünürken var olan ID'ler
            return "TAKIP", box
        self.lost += 1
        pred = self.last + np.r_[self.vel, self.vel] * self.lost
        if True:
            # Hedef ID kayboldu: tahmini konumun yakınında, benzer boyda bir iz var mı?
            pc = xyxy_to_cxcywh(pred)
            best, best_d = None, None
            for tid, b in out.items():
                if self.careful and tid in self.known_ids:
                    continue  # bu ID hedef kaybolmadan önce de vardı: başka bir nesne
                bc = xyxy_to_cxcywh(b)
                d = np.hypot(*(bc[:2] - pc[:2]))
                ratio = (bc[2] * bc[3]) / max(pc[2] * pc[3], 1)
                if d < 1.5 * max(pc[2], pc[3]) and 0.5 < ratio < 2.0 and (best_d is None or d < best_d):
                    best, best_d = tid, d
            if best is not None:
                self.target, self.relocks = best, self.relocks + 1
                self.last, self.lost = out[best], 0
                self.known_ids = set(out.keys())
                return "YENIDEN_KILIT", out[best]
        return ("KAYIP" if self.lost <= self.lost_to_search else "ARAMA"), pred


def run_lock(frames, outputs, target_name="B", start=10, careful=True):
    lock = TargetLock(careful=careful)
    states, correct, wrong = [], 0, 0
    for f, (fr, out) in enumerate(zip(frames, outputs)):
        if f == start and target_name in fr["gt"] and out:
            ids = list(out.keys())
            iou = iou_matrix(fr["gt"][target_name], np.array(list(out.values())))[0]
            lock.target = ids[int(np.argmax(iou))]
        state, box = lock.step(out)
        states.append(state)
        if state in ("TAKIP", "YENIDEN_KILIT") and box is not None:
            ious = {n: iou_matrix(b, box)[0, 0] for n, b in fr["gt"].items()}
            best = max(ious, key=ious.get)
            if ious[best] >= 0.3:
                if best == target_name:
                    correct += 1
                else:
                    wrong += 1
                    states[-1] = "YANLIS_HEDEF"  # kilitli ama başka bir nesnede
    return states, correct, wrong, lock.relocks


# ---------------------------------------------------------------------------
def plot_tracks(ax, frames, outputs, title):
    for name, ls in zip("ABCD", ("--", "--", ":", "-.")):
        xs = [(f, (fr["gt"][name][0] + fr["gt"][name][2]) / 2) for f, fr in enumerate(frames) if name in fr["gt"]]
        if xs:
            f, x = zip(*xs)
            ax.plot(f, x, ls, c="lightgray", lw=6, zorder=0)
            ax.text(f[0], x[0] + 8, name, color="gray")
    cmap = plt.get_cmap("tab20")
    color = lambda tid: cmap((2 * tid) % 20 + (tid // 10) % 2)  # önce koyu tonlar
    pts = {}
    for f, out in enumerate(outputs):
        for tid, b in out.items():
            pts.setdefault(tid, []).append((f, (b[0] + b[2]) / 2))
    for tid, p in pts.items():
        f, x = zip(*p)
        ax.scatter(f, x, s=6, color=color(tid))
        ax.text(f[0], x[0] - 18, str(tid), color=color(tid), fontsize=8, weight="bold")
    ax.axvspan(64, 80, color="orange", alpha=0.12)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("kare")
    ax.set_ylabel("x merkezi (px)")


def main():
    ap = argparse.ArgumentParser(description="ByteTrack ve hedef kilitleme demosu")
    ap.add_argument("--out_dir", default="outputs/t4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    configs = [
        ("Saf IoU", dict(use_kalman=False, two_stage=False, track_buffer=0)),
        ("SORT benzeri", dict(use_kalman=True, two_stage=False, track_buffer=30)),
        ("ByteTrack", dict(use_kalman=True, two_stage=True, track_buffer=30)),
    ]

    # ---- Senaryo 1: kapanma + düşük güven + küçük nesne
    frames = make_scene(np.random.default_rng(args.seed))
    print("=== Senaryo 1: A ve B kesişiyor (B kareler 64-80 arası kapalı/düşük güvenli) ===")
    print("   takipçi       | toplam ID | B'nin ID'leri | B ID değişimi | B kapsama | C'nin ID'leri | C kapsama")
    results = {}
    for name, cfg in configs:
        outs = run(Tracker(**cfg), frames)
        st, n_ids = evaluate(frames, outs)
        results[name] = outs
        print(f"   {name:<13s} |    {n_ids:3d}    | {str(st['B']['ids']):<13s} |      {st['B']['switches']:2d}       "
              f"|   {st['B']['coverage']:.0%}   | {str(st['C']['ids'])[:13]:<13s} |   {st['C']['coverage']:.0%}")

    # Hedefe kilitlenme
    print("\n  Hedef kilitleme (kare 10'da B'ye kilitlen; KAYIP 15 kareden uzun sürerse ARAMA):")
    print("   takipçi + kilit kuralı          | doğru hedefte | YANLIŞ hedefte | KAYIP | ARAMA | yeniden kilit")
    lock_states = {}
    for name, careful in [("Saf IoU", True), ("ByteTrack", True), ("ByteTrack", False)]:
        label = f"{name} + {'dikkatli' if careful else 'dikkatsiz'} kural"
        states, ok, bad, rel = run_lock(frames, results[name], careful=careful)
        lock_states[label] = states
        print(f"   {label:<31s} |     {ok:3d}       |      {bad:3d}       |  {states.count('KAYIP'):3d}  |  {states.count('ARAMA'):3d}  |     {rel}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, name in zip(axes, results):
        plot_tracks(ax, frames, results[name], f"{name}: her renk bir ID (turuncu bant: B kapalı)")
    fig.tight_layout()
    p1 = os.path.join(args.out_dir, "1_tracks.png")
    fig.savefig(p1, dpi=100)
    plt.close(fig)

    # ---- Senaryo 2: ani kamera kayması (kareler 95-97, her karede 30 px)
    frames2 = make_scene(np.random.default_rng(args.seed), jolt=True)
    print("\n=== Senaryo 2: kamera 95-97. karelerde her karede 30 px kayıyor (rüzgâr, gimbal sarsıntısı) ===")
    print("   takipçi          | toplam ID | ID değişimi (A, B, C, D)")
    res2 = {}
    for name, cfg in [("ByteTrack", dict()), ("ByteTrack + GMC", dict(gmc=True))]:
        outs = run(Tracker(**cfg), frames2)
        st, n_ids = evaluate(frames2, outs)
        res2[name] = outs
        print(f"   {name:<16s} |    {n_ids:3d}    | " + ", ".join(str(st[k]['switches']) for k in "ABCD"))

    # ---- Ayar: track_buffer çok kısa olursa
    print("\n=== track_buffer etkisi (Senaryo 1, ByteTrack) ===")
    print("   track_buffer | B ID değişimi | toplam ID")
    for buf in (2, 5, 30):
        outs = run(Tracker(track_buffer=buf), frames)
        st, n_ids = evaluate(frames, outs)
        print(f"        {buf:3d}     |      {st['B']['switches']:2d}       |    {n_ids:3d}")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw=dict(height_ratios=[1, 2]))
    state_color = {"BEKLE": "white", "TAKIP": "tab:green", "YENIDEN_KILIT": "tab:purple",
                   "KAYIP": "gold", "ARAMA": "tab:red", "YANLIS_HEDEF": "black"}
    ax = axes[0]
    for row, name in enumerate(lock_states):
        for f, s in enumerate(lock_states[name]):
            ax.barh(row, 1, left=f, color=state_color[s], edgecolor="none")
    ax.set_yticks(range(len(lock_states)))
    ax.set_yticklabels(list(lock_states))
    ax.axvspan(64, 80, color="black", alpha=0.08)
    ax.set_xlim(0, N_FRAMES)
    ax.set_title("Hedef (B) kilit durumu. yeşil=TAKIP, sarı=KAYIP (tahmin), kırmızı=ARAMA, mor=yeniden kilit, "
                 "SİYAH=yanlış hedefe kilitli")
    plot_tracks(axes[1], frames2, res2["ByteTrack"], "")
    axes[1].axvspan(95, 98, color="red", alpha=0.15)
    axes[1].set_title("Senaryo 2, GMC'siz ByteTrack: kırmızı bantta kamera kayıyor, bütün ID'ler yenileniyor")
    fig.tight_layout()
    p2 = os.path.join(args.out_dir, "2_lock_and_camera.png")
    fig.savefig(p2, dpi=100)
    plt.close(fig)
    print(f"\n  -> {p1}\n  -> {p2}")


if __name__ == "__main__":
    main()
