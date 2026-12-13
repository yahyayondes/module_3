"""
Modül 3 / T2 demo: YOLO etiket formatı, veri bölmede sızıntı, augmentation.

Model kullanmaz. Sentetik "uçuş videoları" üretir. Sadece numpy + opencv + matplotlib.

Çalıştırma:
    python src/dataset_demo.py --out_dir outputs/t2

Bölümler:
  1) YOLO .txt etiket formatı: yaz -> oku -> çiz, sık yapılan 3 hata + etiket denetleyici
  2) Sızıntı: rastgele kare bölme vs video bazlı bölme (ezberci 1-NN "model" ile)
  3) Augmentation: kutular görüntüyle birlikte nasıl dönüşür, döndürmede kutu şişmesi, mosaic
"""
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_NAMES = {0: "iha", 1: "kus"}
COLORS = {0: (0, 0, 230), 1: (0, 150, 0)}  # BGR


# ---------------------------------------------------------------------------
# Ortak: sentetik görüntü üretimi
# ---------------------------------------------------------------------------
def sky_background(rng, w=640, h=480):
    """Düşük frekanslı gürültüden gökyüzü/arazi benzeri arka plan."""
    small = rng.uniform(0, 1, (6, 8, 3))
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    base = rng.uniform(80, 200, 3)
    img = np.clip(base + (bg - 0.5) * 120 + rng.normal(0, 4, (h, w, 3)), 0, 255)
    return img.astype(np.uint8)


def draw_object(img, cls, cx, cy, size, angle=0.0):
    """cls 0 = İHA (çarpı + 4 pervane), cls 1 = kuş (yassı elips). Gerçek sıkı kutuyu döndürür."""
    mask = np.zeros(img.shape[:2], np.uint8)
    if cls == 0:
        r = size / 2
        for a in (45, 135):
            t = np.deg2rad(a + angle)
            p1 = (int(cx - r * np.cos(t)), int(cy - r * np.sin(t)))
            p2 = (int(cx + r * np.cos(t)), int(cy + r * np.sin(t)))
            cv2.line(mask, p1, p2, 255, max(2, int(size / 12)))
            for p in (p1, p2):
                cv2.circle(mask, p, max(3, int(size / 7)), 255, -1)
    else:
        cv2.ellipse(mask, (int(cx), int(cy)), (int(size / 2), int(size / 7)),
                    angle, 0, 360, 255, -1)
    img[mask > 0] = (40, 40, 40) if cls == 0 else (30, 60, 90)
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


# ---------------------------------------------------------------------------
# 1) YOLO etiket formatı
# ---------------------------------------------------------------------------
def xyxy_to_yolo(box, img_w, img_h):
    """Piksel xyxy -> normalize (xc, yc, w, h)."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h,
            (x2 - x1) / img_w, (y2 - y1) / img_h)


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    return np.array([(xc - w / 2) * img_w, (yc - h / 2) * img_h,
                     (xc + w / 2) * img_w, (yc + h / 2) * img_h])


def write_labels(path, objects, img_w, img_h):
    """objects: [(cls, xyxy), ...] -> her satır 'cls xc yc w h'."""
    with open(path, "w") as f:
        for cls, box in objects:
            xc, yc, w, h = xyxy_to_yolo(box, img_w, img_h)
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def read_labels(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                p = line.split()
                rows.append((int(p[0]), *map(float, p[1:5])))
    return rows


def check_labels(rows, n_classes, min_size=0.002):
    """Eğitimden önce mutlaka çalıştırılacak türden basit bir etiket denetleyici."""
    problems = []
    for i, (cls, xc, yc, w, h) in enumerate(rows):
        if not 0 <= cls < n_classes:
            problems.append(f"satır {i}: sınıf {cls} tanımlı değil")
        if max(xc, yc, w, h) > 1.0:
            problems.append(f"satır {i}: 1'den büyük değer, normalize edilmemiş olabilir")
        if w <= min_size or h <= min_size:
            problems.append(f"satır {i}: kutu çok küçük ya da sıfır/negatif boyutlu")
        if xc - w / 2 < -0.01 or xc + w / 2 > 1.01 or yc - h / 2 < -0.01 or yc + h / 2 > 1.01:
            problems.append(f"satır {i}: kutu görüntü dışına taşıyor")
    return problems


def draw_rows(img, rows, title_color=None):
    out = img.copy()
    h, w = img.shape[:2]
    for cls, xc, yc, bw, bh in rows:
        b = yolo_to_xyxy(xc, yc, bw, bh, w, h).astype(int)
        c = COLORS.get(cls, (255, 0, 255))
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), c, 2)
        cv2.putText(out, CLASS_NAMES.get(cls, str(cls)), (b[0], max(12, b[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out


def demo_label_format(out_dir, rng):
    print("\n=== 1) YOLO etiket formatı ===")
    W, H = 640, 480
    img = sky_background(rng, W, H)
    objects = [(0, draw_object(img, 0, 160, 140, 90)),
               (0, draw_object(img, 0, 470, 330, 50)),
               (1, draw_object(img, 1, 420, 110, 70, angle=10))]
    lbl = os.path.join(out_dir, "ornek.txt")
    write_labels(lbl, objects, W, H)
    print(f"  {lbl} içeriği:")
    with open(lbl) as f:
        for line in f:
            print("   ", line.rstrip())
    rows = read_labels(lbl)
    print(f"  Denetleyici (doğru dosya): {check_labels(rows, 2) or 'sorun yok'}")

    # Sık yapılan hatalar
    wrong_size = []  # 640x640 sanıp normalize etmek
    for cls, box in objects:
        xc, yc, w, h = xyxy_to_yolo(box, 640, 640)
        wrong_size.append((cls, xc, yc, w, h))
    xyxy_rows = [(cls, box[0] / W, box[1] / H, box[2] / W, box[3] / H) for cls, box in objects]
    pixel_rows = [(cls, *[float(v) for v in (
        (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1])])
        for cls, box in objects]
    for name, r in [("640x640 ile normalize", wrong_size), ("xyxy yazılmış", xyxy_rows),
                    ("normalize edilmemiş", pixel_rows)]:
        print(f"  Denetleyici ({name}): {check_labels(r, 2) or 'SORUN BULAMADI'}")

    panels = [("doğru: yaz -> oku -> çiz", draw_rows(img, rows)),
              ("hata: 640x640 sanılıp normalize", draw_rows(img, wrong_size)),
              ("hata: xc yc w h yerine x1 y1 x2 y2", draw_rows(img, xyxy_rows))]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    path = os.path.join(out_dir, "1_label_format.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# 2) Bölme ve sızıntı
# ---------------------------------------------------------------------------
def make_videos(rng, n_videos=12, n_frames=60, w=160, h=120):
    """Her 'uçuş' kendi arka planına sahip; bir İHA yavaşça hareket ediyor.
    Ardışık kareler neredeyse aynı: gerçek uçuş videolarında da böyle."""
    frames, boxes, vid = [], [], []
    for v in range(n_videos):
        bg = sky_background(rng, w, h)
        x, y = rng.uniform(30, w - 30), rng.uniform(30, h - 30)
        vx, vy = rng.uniform(-1.2, 1.2), rng.uniform(-1.0, 1.0)
        size = rng.uniform(18, 30)
        for _ in range(n_frames):
            img = bg.copy()
            img = np.clip(img.astype(int) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
            box = draw_object(img, 0, x, y, size)
            frames.append(img)
            boxes.append(box)
            vid.append(v)
            x, y = x + vx, y + vy
            if not 20 < x < w - 20:
                vx = -vx
            if not 20 < y < h - 20:
                vy = -vy
    return np.array(frames), np.array(boxes), np.array(vid)


def iou_1to1(a, b):
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2, y2 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a) + area(b) - inter)


def memorizer_score(feats, boxes, train_idx, val_idx):
    """Ezberci 'model': doğrulama karesine en çok benzeyen eğitim karesini bulur,
    onun kutusunu tahmin eder. Hiçbir şey öğrenmez, sadece hatırlar."""
    tr, va = feats[train_idx], feats[val_idx]
    d = (va ** 2).sum(1)[:, None] - 2 * va @ tr.T + (tr ** 2).sum(1)[None, :]
    nn = train_idx[np.argmin(d, axis=1)]
    ious = iou_1to1(boxes[nn], boxes[val_idx])
    return ious, nn


def demo_split_leakage(out_dir, rng):
    print("\n=== 2) Bölme ve sızıntı ===")
    frames, boxes, vid = make_videos(rng)
    n = len(frames)
    feats = np.array([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (40, 30)).ravel()
                      for f in frames], float) / 255.0
    print(f"  {vid.max() + 1} uçuş videosu x {n // (vid.max() + 1)} kare = {n} kare")

    # A) Rastgele kare bölme (YANLIŞ)
    perm = rng.permutation(n)
    tr_a, va_a = np.sort(perm[: int(0.8 * n)]), np.sort(perm[int(0.8 * n):])
    # B) Video (uçuş) bazlı bölme (DOĞRU)
    val_videos = rng.choice(vid.max() + 1, 3, replace=False)
    va_b = np.where(np.isin(vid, val_videos))[0]
    tr_b = np.where(~np.isin(vid, val_videos))[0]

    results = {}
    for name, tr, va in [("rastgele kare bölme", tr_a, va_a),
                         ("video bazlı bölme", tr_b, va_b)]:
        ious, nn = memorizer_score(feats, boxes, tr, va)
        same_video = np.mean(vid[nn] == vid[va])
        results[name] = (ious, nn, va)
        print(f"  {name:<20s}: ezberci modelin val ort. IoU = {ious.mean():.3f}, "
              f"IoU>=0.5 oranı = {np.mean(ious >= 0.5):.1%}, "
              f"en yakın eğitim karesi aynı videodan = {same_video:.0%}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, name in enumerate(results):
        ious, nn, va = results[name]
        k = int(np.argsort(ious)[len(ious) // 2])  # ortanca örnek
        q, m = va[k], nn[k]
        qi = frames[q].copy()
        mi = frames[m].copy()
        cv2.rectangle(qi, tuple(boxes[q][:2].astype(int)), tuple(boxes[q][2:].astype(int)), (0, 200, 0), 1)
        cv2.rectangle(qi, tuple(boxes[m][:2].astype(int)), tuple(boxes[m][2:].astype(int)), (0, 0, 255), 1)
        axes[row, 0].imshow(cv2.cvtColor(qi, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{name}\nval karesi (video {vid[q]}), yeşil=gerçek kırmızı=tahmin")
        axes[row, 1].imshow(cv2.cvtColor(mi, cv2.COLOR_BGR2RGB))
        axes[row, 1].set_title(f"en benzer eğitim karesi (video {vid[m]})")
        for a in axes[row, :2]:
            a.axis("off")
        axes[row, 2].hist(ious, bins=20, range=(0, 1), color="tab:blue" if row == 0 else "tab:red")
        axes[row, 2].set_title(f"val IoU dağılımı, ort = {ious.mean():.2f}")
        axes[row, 2].set_xlabel("IoU")
    fig.tight_layout()
    path = os.path.join(out_dir, "2_split_leakage.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# 3) Augmentation
# ---------------------------------------------------------------------------
def affine_boxes(boxes, M, w, h):
    """Kutunun 4 köşesini dönüştür, onları çevreleyen eksen hizalı kutuyu al, kırp.
    Dönen: (yeni kutular, tutulan kutuların indeksleri) -> sınıflar da aynı indekslerle seçilmeli."""
    out, kept = [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]]) @ M.T
        b = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
        b = np.clip(b, [0, 0, 0, 0], [w, h, w, h])
        if (b[2] - b[0]) > 2 and (b[3] - b[1]) > 2:  # tamamen dışarı çıkanı at
            out.append(b)
            kept.append(i)
    return np.array(out).reshape(-1, 4), np.array(kept, int)


def tight_box_from_mask(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def hsv_jitter(img, rng, h_gain=0.015, s_gain=0.7, v_gain=0.4):
    """Ultralytics'in varsayılan hsv_h/hsv_s/hsv_v kazançlarıyla aynı fikir."""
    r = rng.uniform(-1, 1, 3) * [h_gain, s_gain, v_gain] + 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
    hsv[..., 0] = (hsv[..., 0] * r[0]) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * r[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * r[2], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def make_scene(rng):
    img = sky_background(rng)
    objs = [(0, 150, 150, 90, 0), (1, 420, 120, 140, 0), (0, 500, 360, 60, 0)]
    boxes, classes = [], []
    for cls, cx, cy, s, a in objs:
        boxes.append(draw_object(img, cls, cx, cy, s, a))
        classes.append(cls)
    return img, np.array(boxes), np.array(classes)


def draw_xyxy(img, boxes, classes):
    out = img.copy()
    for b, c in zip(boxes.astype(int), classes):
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), COLORS[int(c)], 2)
    return out


def demo_augmentation(out_dir, rng):
    print("\n=== 3) Augmentation ===")
    img, boxes, classes = make_scene(rng)
    H, W = img.shape[:2]
    panels = [("orijinal", draw_xyxy(img, boxes, classes))]

    # Yatay çevirme: x -> W - x
    flip = img[:, ::-1].copy()
    fb = boxes.copy()
    fb[:, [0, 2]] = W - boxes[:, [2, 0]]
    panels.append(("fliplr: kutu da aynalanır", draw_xyxy(flip, fb, classes)))

    # Renk oynaması: kutu değişmez
    panels.append(("HSV oynaması: kutu aynı kalır", draw_xyxy(hsv_jitter(img, rng), boxes, classes)))

    # Ölçek + kaydırma
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.4)
    M[:, 2] += [-60, 30]
    st = cv2.warpAffine(img, M, (W, H), borderValue=(114, 114, 114))
    sb, kept = affine_boxes(boxes, M, W, H)
    panels.append((f"scale 1.4 + translate: {len(boxes)} kutudan {len(sb)} kaldı",
                   draw_xyxy(st, sb, classes[kept])))

    # Döndürme ve kutu şişmesi (kuş: yassı nesne)
    angle = 30
    bird_img = sky_background(rng)
    bird_mask = np.zeros((H, W), np.uint8)
    true_box = draw_object(bird_img, 1, 320, 240, 220, 0)
    cv2.ellipse(bird_mask, (320, 240), (110, 31), 0, 0, 360, 255, -1)
    R = cv2.getRotationMatrix2D((320, 240), angle, 1.0)
    rot = cv2.warpAffine(bird_img, R, (W, H), borderValue=(114, 114, 114))
    rot_mask = cv2.warpAffine(bird_mask, R, (W, H))
    naive = affine_boxes(true_box[None], R, W, H)[0][0]
    tight = tight_box_from_mask(rot_mask)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    inter = (min(naive[2], tight[2]) - max(naive[0], tight[0])) * \
            (min(naive[3], tight[3]) - max(naive[1], tight[1]))
    iou = inter / (area(naive) + area(tight) - inter)
    print(f"  {angle}° döndürme: köşelerden hesaplanan kutu, gerçek sıkı kutudan "
          f"{area(naive) / area(tight):.2f} kat büyük (IoU = {iou:.2f})")
    ri = rot.copy()
    cv2.rectangle(ri, tuple(naive[:2].astype(int)), tuple(naive[2:].astype(int)), (0, 0, 255), 2)
    cv2.rectangle(ri, tuple(tight[:2].astype(int)), tuple(tight[2:].astype(int)), (0, 200, 0), 2)
    panels.append((f"degrees={angle}: kırmızı=hesaplanan, yeşil=gerçek", ri))

    # Mosaic: 4 görüntü tek karede, her biri yarı boyutta
    mosaic = np.full((H, W, 3), 114, np.uint8)
    mboxes, mcls = [], []
    for k in range(4):
        im, bx, cl = make_scene(rng)
        small = cv2.resize(im, (W // 2, H // 2))
        ox, oy = (k % 2) * W // 2, (k // 2) * H // 2
        mosaic[oy:oy + H // 2, ox:ox + W // 2] = small
        mboxes.append(bx / 2 + [ox, oy, ox, oy])
        mcls.append(cl)
    mboxes, mcls = np.vstack(mboxes), np.concatenate(mcls)
    panels.append((f"mosaic: 4 görüntü, {len(mboxes)} kutu, nesneler yarı boyda",
                   draw_xyxy(mosaic, mboxes, mcls)))
    print(f"  mosaic: tek karede {len(mboxes)} kutu; nesne boyları yarıya indi "
          f"(küçük nesne pratiği)")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (t, im) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t)
        ax.axis("off")
    fig.suptitle("Augmentation: geometrik dönüşüm kutuyu da değiştirir, renk dönüşümü değiştirmez")
    fig.tight_layout()
    path = os.path.join(out_dir, "3_augmentation.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  -> {path}")


def main():
    ap = argparse.ArgumentParser(description="Etiket formatı, sızıntı ve augmentation demosu")
    ap.add_argument("--out_dir", default="outputs/t2")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    demo_label_format(args.out_dir, rng)
    demo_split_leakage(args.out_dir, rng)
    demo_augmentation(args.out_dir, rng)


if __name__ == "__main__":
    main()
