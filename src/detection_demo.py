"""
Modül 3 / T1 demo: IoU, NMS ve precision / recall / mAP.

Model kullanmaz. Sentetik kutularla YOLO'nun çıktısının nasıl temizlendiğini (NMS)
ve nasıl puanlandığını (mAP) adım adım gösterir. Sadece numpy + opencv + matplotlib.

Çalıştırma:
    python src/detection_demo.py --out_dir outputs/t1

Kutu formatı her yerde xyxy: [x1, y1, x2, y2] (sol üst, sağ alt köşe, piksel).
"""
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # ekran olmadan PNG kaydet
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1) IoU (Intersection over Union)
# ---------------------------------------------------------------------------
def iou_matrix(a, b):
    """a: (N,4), b: (M,4) xyxy kutular -> (N,M) IoU matrisi."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    # kesişim dikdörtgeninin köşeleri (yayınlama / broadcasting ile tüm çiftler)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def demo_iou(out_dir):
    gt = [200, 150, 400, 350]  # 200x200 gerçek kutu
    cases = [
        ("aynı kutu", [200, 150, 400, 350]),
        ("20 px kaymış", [220, 170, 420, 370]),
        ("50 px kaymış", [250, 200, 450, 400]),
        ("yarım boy, içinde", [250, 200, 350, 300]),
        ("2 kat büyük", [150, 100, 450, 400]),
        ("hiç değmiyor", [450, 150, 600, 300]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    print("\n=== 1) IoU ===")
    for ax, (name, pred) in zip(axes.ravel(), cases):
        v = iou_matrix(gt, pred)[0, 0]
        print(f"  {name:<20s} IoU = {v:.3f}")
        img = np.full((480, 640, 3), 255, np.uint8)
        cv2.rectangle(img, gt[:2], gt[2:], (0, 160, 0), 3)      # yeşil: gerçek (GT)
        cv2.rectangle(img, pred[:2], pred[2:], (220, 0, 0), 2)  # kırmızı: tahmin
        ax.imshow(img)
        ax.set_title(f"{name}\nIoU = {v:.2f}")
        ax.axis("off")
    fig.suptitle("IoU: yeşil = gerçek kutu, kırmızı = tahmin", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "1_iou.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# 2) NMS (Non-Maximum Suppression)
# ---------------------------------------------------------------------------
def nms(boxes, scores, iou_thr):
    """Klasik açgözlü NMS. Tutulan kutuların indekslerini döner (skora göre sıralı)."""
    order = np.argsort(scores)[::-1]  # en yüksek skor başta
    keep = []
    while order.size > 0:
        best = order[0]
        keep.append(best)
        rest = order[1:]
        ious = iou_matrix(boxes[best], boxes[rest])[0]
        order = rest[ious <= iou_thr]  # en iyiyle fazla örtüşenleri sil
    return keep


def make_nms_scene(rng):
    """3 gerçek nesne: A ve B birbirine yakın (IoU ~0.35), C küçük ve uzakta.
    Her nesne için ağın ürettiği gibi birbirine yakın birkaç aday kutu + birkaç sahte kutu."""
    gts = np.array([[150, 100, 300, 400],   # A (ör. kişi)
                    [220, 110, 370, 410],   # B (A'nın hemen yanındaki kişi)
                    [470, 250, 560, 330]],  # C (küçük nesne)
                   dtype=float)
    boxes, scores, owner = [], [], []
    for k, g in enumerate(gts):
        w, h = g[2] - g[0], g[3] - g[1]
        n = 7
        for j in range(n):
            jitter = rng.normal(0, 0.07, 4) * np.array([w, h, w, h])
            boxes.append(g + jitter)
            # ilk aday en iyisi, diğerleri daha düşük skorlu komşu tahminler
            scores.append(0.92 - 0.06 * k if j == 0 else rng.uniform(0.35, 0.85))
            owner.append(k)
    for _ in range(3):  # arka planda sahte, düşük skorlu kutular
        x, y = rng.uniform(0, 540), rng.uniform(0, 380)
        boxes.append([x, y, x + rng.uniform(40, 100), y + rng.uniform(40, 100)])
        scores.append(rng.uniform(0.05, 0.2))
        owner.append(-1)
    return gts, np.array(boxes), np.array(scores), np.array(owner)


def draw_boxes(boxes, scores, gts):
    img = np.full((480, 640, 3), 255, np.uint8)
    for g in gts.astype(int):
        cv2.rectangle(img, g[:2], g[2:], (0, 160, 0), 3)
    for b, s in zip(boxes.astype(int), scores):
        cv2.rectangle(img, b[:2], b[2:], (220, 0, 0), 1)
        cv2.putText(img, f"{s:.2f}", (b[0] + 2, b[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 0, 0), 1)
    return img


def demo_nms(out_dir, rng):
    gts, boxes, scores, owner = make_nms_scene(rng)
    conf = 0.25
    m = scores >= conf  # önce güven eşiği
    b, s, o = boxes[m], scores[m], owner[m]
    print("\n=== 2) NMS ===")
    print(f"  Ham aday: {len(boxes)}  |  conf >= {conf} sonrası: {len(b)}")
    print(f"  Gerçek nesneler arası IoU: A-B = {iou_matrix(gts[0], gts[1])[0, 0]:.3f}")
    panels = [("ham adaylar (conf>=0.25)", b, s)]
    for thr in (0.7, 0.5, 0.2):
        keep = nms(b, s, thr)
        kept_owner = o[keep]
        found = sorted(set(kept_owner[kept_owner >= 0].tolist()))
        dup = len(keep) - len(found)
        names = ",".join("ABC"[i] for i in found)
        print(f"  NMS iou={thr}: {len(keep)} kutu kaldı | bulunan nesneler: {names or '-'}"
              f" | fazla (çift) kutu: {dup}")
        panels.append((f"NMS iou={thr}: {len(keep)} kutu", b[keep], s[keep]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, bb, ss) in zip(axes.ravel(), panels):
        ax.imshow(draw_boxes(bb, ss, gts))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("NMS: yeşil = gerçek (A, B, C), kırmızı = tahmin + skor", fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "2_nms.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# 3) Precision / Recall / AP / mAP
# ---------------------------------------------------------------------------
def simulate_dataset(rng, n_images=300, loc_noise=0.06):
    """Her görüntüde 1-4 gerçek kutu. 'Model' çoğunu bulur (gürültülü kutu, yüksek skor),
    bazılarını kaçırır, arada sahte kutular üretir. loc_noise: kutu konum hatası (boyuta oranla)."""
    gts, preds = [], []
    for _ in range(n_images):
        g_list, p_list = [], []
        for _ in range(rng.integers(1, 5)):
            w, h = rng.uniform(30, 200), rng.uniform(30, 200)
            x, y = rng.uniform(0, 640 - w), rng.uniform(0, 480 - h)
            g = np.array([x, y, x + w, y + h])
            g_list.append(g)
            if rng.random() < 0.88:  # bulundu
                p = g + rng.normal(0, loc_noise, 4) * np.array([w, h, w, h])
                p_list.append((p, float(np.clip(rng.beta(5, 1.6), 0, 1))))
            elif rng.random() < 0.5:  # zayıf, düşük skorlu tahmin
                p = g + rng.normal(0, 0.25, 4) * np.array([w, h, w, h])
                p_list.append((p, float(rng.uniform(0.05, 0.4))))
        for _ in range(rng.poisson(0.8)):  # sahte pozitif
            w, h = rng.uniform(30, 150), rng.uniform(30, 150)
            x, y = rng.uniform(0, 640 - w), rng.uniform(0, 480 - h)
            p_list.append((np.array([x, y, x + w, y + h]), float(rng.beta(1.5, 4))))
        gts.append(np.array(g_list))
        preds.append(p_list)
    return gts, preds


def match(gts, preds, iou_thr):
    """Her tahmini TP ya da FP olarak işaretle. Her gerçek kutu en fazla bir kez eşleşir.
    Dönen: skorlar, tp (0/1) dizisi ve toplam gerçek kutu sayısı."""
    all_scores, all_tp = [], []
    n_gt = sum(len(g) for g in gts)
    for g, plist in zip(gts, preds):
        if not plist:
            continue
        plist = sorted(plist, key=lambda t: -t[1])  # yüksek skor önce eşleşir
        pb = np.array([p for p, _ in plist])
        ious = iou_matrix(pb, g) if len(g) else np.zeros((len(pb), 0))
        used = np.zeros(len(g), bool)
        for i, (_, s) in enumerate(plist):
            tp = 0
            if len(g):
                cand = np.where(~used)[0]
                if cand.size:
                    j = cand[np.argmax(ious[i, cand])]
                    if ious[i, j] >= iou_thr:
                        used[j] = True
                        tp = 1
            all_scores.append(s)
            all_tp.append(tp)
    return np.array(all_scores), np.array(all_tp), n_gt


def pr_curve(scores, tp, n_gt):
    order = np.argsort(-scores)
    tp_c = np.cumsum(tp[order])
    fp_c = np.cumsum(1 - tp[order])
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    return recall, precision, scores[order]


def average_precision(recall, precision):
    """COCO tarzı 101 noktalı AP: precision zarfının (sağdan maksimum) altındaki alan."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.flip(np.maximum.accumulate(np.flip(p)))  # zarf: precision sağa doğru artmasın
    xs = np.linspace(0, 1, 101)
    idx = np.searchsorted(r, xs, side="left")
    return float(np.mean(p[np.clip(idx, 0, len(p) - 1)]))


def ap_at(gts, preds, thr):
    s, tp, n = match(gts, preds, thr)
    r, p, _ = pr_curve(s, tp, n)
    return average_precision(r, p), r, p


def demo_metrics(out_dir, rng):
    gts, preds = simulate_dataset(rng)
    print("\n=== 3) Precision / Recall / AP ===")
    s, tp, n_gt = match(gts, preds, 0.5)
    print(f"  Gerçek kutu: {n_gt}  |  toplam tahmin: {len(s)}  (IoU eşiği 0.5)")
    print("   conf |   TP |   FP |   FN | Precision | Recall |  F1")
    rows = []
    for c in np.round(np.arange(0.05, 1.0, 0.05), 2):
        m = s >= c
        TP, FP = int(tp[m].sum()), int((1 - tp[m]).sum())
        FN = n_gt - TP
        P = TP / max(TP + FP, 1)
        R = TP / n_gt
        F1 = 2 * P * R / max(P + R, 1e-9)
        rows.append((c, P, R, F1))
        if c in (0.1, 0.25, 0.5, 0.75, 0.9):
            print(f"   {c:.2f} | {TP:4d} | {FP:4d} | {FN:4d} |   {P:.3f}   | {R:.3f}  | {F1:.3f}")
    rows = np.array(rows)
    best = rows[np.argmax(rows[:, 3])]
    print(f"  En iyi F1 = {best[3]:.3f}, conf = {best[0]:.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for thr in (0.5, 0.75, 0.9):
        ap, r, p = ap_at(gts, preds, thr)
        ax1.plot(r, p, label=f"IoU {thr}: AP = {ap:.3f}")
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("PR eğrisi (eşik düştükçe sağa gidilir)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(rows[:, 0], rows[:, 1], label="Precision")
    ax2.plot(rows[:, 0], rows[:, 2], label="Recall")
    ax2.plot(rows[:, 0], rows[:, 3], label="F1", lw=2)
    ax2.axvline(best[0], ls="--", c="gray")
    ax2.set_xlabel("conf eşiği")
    ax2.set_title("Eşik seçimi: P ile R arasında denge")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "3_pr_curve.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  -> {path}")

    # mAP50 ve mAP50-95: kutu ne kadar düzgün oturuyor?
    print("\n  Kutu konum hatasının etkisi (aynı tespit/kaçırma oranı, farklı kutu kalitesi):")
    print("   konum hatası | AP@0.5 | AP@0.75 | AP@0.5:0.95")
    for noise in (0.03, 0.06, 0.12):
        g2, p2 = simulate_dataset(np.random.default_rng(7), loc_noise=noise)
        aps = [ap_at(g2, p2, t)[0] for t in np.arange(0.5, 0.96, 0.05)]
        print(f"      {noise:.2f}      | {aps[0]:.3f}  |  {aps[5]:.3f}  |   {np.mean(aps):.3f}")


def main():
    ap = argparse.ArgumentParser(description="IoU, NMS ve mAP demosu")
    ap.add_argument("--out_dir", default="outputs/t1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    demo_iou(args.out_dir)
    demo_nms(args.out_dir, rng)
    demo_metrics(args.out_dir, rng)


if __name__ == "__main__":
    main()
