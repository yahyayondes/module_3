"""
Modül 3 / T3 demo: transfer learning, eğitim eğrileri / aşırı öğrenme, hata analizi.

YOLO yerine küçük bir numpy sinir ağı (256 -> 64 -> sınıf) kullanır, böylece her şey
saniyeler içinde CPU'da çalışır ve içini görebilirsin. Fikirler YOLO eğitiminin aynısı.

Çalıştırma:
    python src/finetune_demo.py --out_dir outputs/t3

Senaryo:
  Kaynak görev (COCO'nun yerine): 6 şekil (çizgiler, halka, kare), bol veri
  Hedef görev (senin İHA veri setinin yerine): 3 YENİ şekil (artı, çarpı, üçgen), az veri.
  Yeni şekiller, kaynakta öğrenilen parçalardan (yatay/dikey/çapraz çizgi) oluşuyor:
  COCO'da öğrenilen kenar/doku/parça özelliklerinin İHA görüntüsüne taşınması gibi.
  Hedef eğitim seti "kolay koşullara kaymış": örneklerin çoğu büyük ve temiz.
"""
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S = 20  # görüntü 20x20


# ---------------------------------------------------------------------------
# Sentetik veri: küçük gri şekiller + koşul bilgisi (boy, gürültü)
# ---------------------------------------------------------------------------
def draw_shape(kind, rng, small=None, noisy=None, p_small=0.5, p_noisy=0.5):
    if small is None:
        small = rng.random() < p_small
    if noisy is None:
        noisy = rng.random() < p_noisy
    k = 3  # 3 kat büyük çiz, sonra küçült (yumuşak kenar)
    img = np.zeros((S * k, S * k), np.uint8)
    r = rng.uniform(8, 11) if small else rng.uniform(15, 22)
    cx = S * k / 2 + rng.uniform(-8, 8)
    cy = S * k / 2 + rng.uniform(-8, 8)
    t = 5
    c = (int(cx), int(cy))
    ri = int(r)
    d = int(r * 0.75)
    if kind in ("yatay", "arti"):
        cv2.line(img, (c[0] - ri, c[1]), (c[0] + ri, c[1]), 255, t)
    if kind in ("dikey", "arti"):
        cv2.line(img, (c[0], c[1] - ri), (c[0], c[1] + ri), 255, t)
    if kind in ("capraz1", "carpi"):
        cv2.line(img, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), 255, t)
    if kind in ("capraz2", "carpi"):
        cv2.line(img, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), 255, t)
    if kind == "halka":
        cv2.circle(img, c, ri, 255, t)
    if kind == "kare":
        cv2.rectangle(img, (c[0] - ri, c[1] - ri), (c[0] + ri, c[1] + ri), 255, -1)
    if kind == "ucgen":
        pts = np.array([[c[0], c[1] - ri], [c[0] - ri, c[1] + ri], [c[0] + ri, c[1] + ri]], np.int32)
        cv2.polylines(img, [pts], True, 255, t)
    x = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA).astype(float) / 255.0
    x = x * rng.uniform(0.6, 1.0)  # kontrast
    x += rng.normal(0, 0.45 if noisy else 0.08, x.shape)
    return x.ravel(), small, noisy


def make_set(classes, n_per_class, rng, small=None, noisy=None, p_small=0.5, p_noisy=0.5):
    """p_small / p_noisy: küçük / gürültülü örnek olasılığı (koşul dağılımı)."""
    X, y, meta = [], [], []
    for k, name in enumerate(classes):
        for _ in range(n_per_class):
            x, sm, nz = draw_shape(name, rng, small, noisy, p_small, p_noisy)
            X.append(x)
            y.append(k)
            meta.append((sm, nz))
    return np.array(X), np.array(y), np.array(meta, bool)


def shift_aug(X, rng, max_shift=2):
    """Augmentation: görüntüyü rastgele birkaç piksel kaydır (kutu yok, sadece sınıf)."""
    out = np.empty_like(X)
    for i, x in enumerate(X):
        dx, dy = rng.integers(-max_shift, max_shift + 1, 2)
        out[i] = np.roll(np.roll(x.reshape(S, S), dy, 0), dx, 1).ravel()
    return out


# ---------------------------------------------------------------------------
# Küçük sinir ağı (numpy): x -> ReLU(x W1 + b1) -> W2 + b2 -> softmax
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, n_in, n_hidden, n_out, rng):
        self.p = {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
                  "b1": np.zeros(n_hidden),
                  "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
                  "b2": np.zeros(n_out)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def new_head(self, n_out, rng):
        """Transfer learning: gövdeyi (W1) koru, sınıflandırma kafasını yeni sınıf sayısıyla baştan kur."""
        n_hidden = self.p["W1"].shape[1]
        self.p["W2"] = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out))
        self.p["b2"] = np.zeros(n_out)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        h = np.maximum(0, X @ self.p["W1"] + self.p["b1"])
        z = h @ self.p["W2"] + self.p["b2"]
        z -= z.max(1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(1, keepdims=True)
        return h, prob

    def loss(self, X, y):
        _, prob = self.forward(X)
        return float(-np.mean(np.log(prob[np.arange(len(y)), y] + 1e-12)))

    def acc(self, X, y):
        return float(np.mean(self.forward(X)[1].argmax(1) == y))

    def step(self, X, y, lr, lr_body=None, wd=1e-4):
        """Bir Adam adımı. lr_body=0 -> gövde donuk (freeze); küçük lr_body -> ince ayar."""
        lr_body = lr if lr_body is None else lr_body
        h, prob = self.forward(X)
        n = len(y)
        dz = prob.copy()
        dz[np.arange(n), y] -= 1
        dz /= n
        g = {"W2": h.T @ dz + wd * self.p["W2"], "b2": dz.sum(0)}
        dh = dz @ self.p["W2"].T * (h > 0)
        g["W1"] = X.T @ dh + wd * self.p["W1"]
        g["b1"] = dh.sum(0)
        self.t += 1
        for k in g:
            rate = lr_body if k in ("W1", "b1") else lr
            if rate == 0:
                continue
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= rate * mh / (np.sqrt(vh) + 1e-8)


def train(model, Xtr, ytr, Xva, yva, rng, epochs, lr=3e-3, lr_body=None, aug=False, bs=16):
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = (-1, None, 0)  # (acc, parametreler, epoch)
    for ep in range(epochs):
        order = rng.permutation(len(ytr))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb = shift_aug(Xtr[idx], rng) if aug else Xtr[idx]
            model.step(xb, ytr[idx], lr, lr_body)
        hist["train_loss"].append(model.loss(Xtr, ytr))
        hist["val_loss"].append(model.loss(Xva, yva))
        hist["val_acc"].append(model.acc(Xva, yva))
        if hist["val_acc"][-1] > best[0]:  # best.pt mantığı
            best = (hist["val_acc"][-1], {k: v.copy() for k, v in model.p.items()}, ep)
    return hist, best


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Transfer learning / aşırı öğrenme / hata analizi demosu")
    ap.add_argument("--out_dir", default="outputs/t3")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    src_classes = ["yatay", "dikey", "capraz1", "capraz2", "halka", "kare"]
    tgt_classes = ["arti", "carpi", "ucgen"]
    H = 128

    # ---- 0) Kaynak görevde "ön eğitim" (COCO'da eğitilmiş yolo26n.pt'nin karşılığı)
    print("=== 0) Ön eğitim (kaynak görev: 6 şekil, 6000 örnek) ===")
    Xs, ys, _ = make_set(src_classes, 1000, rng)
    Xsv, ysv, _ = make_set(src_classes, 200, rng)
    base = MLP(S * S, H, len(src_classes), np.random.default_rng(1))
    train(base, Xs, ys, Xsv, ysv, rng, epochs=30, aug=True, bs=64)
    print(f"  Kaynak görev doğrulama doğruluğu: {base.acc(Xsv, ysv):.3f}")
    pretrained = {k: v.copy() for k, v in base.p.items()}

    def fresh(pre):
        m = MLP(S * S, H, len(src_classes), np.random.default_rng(2))
        if pre:
            m.p = {k: v.copy() for k, v in pretrained.items()}
        m.new_head(len(tgt_classes), np.random.default_rng(3))
        return m

    # Hedef görev: dengeli ve büyük doğrulama seti (sahada her koşul var),
    # az ve kolay koşullara kaymış eğitim seti (çoğu büyük + temiz)
    Xva, yva, mva = make_set(tgt_classes, 300, rng)
    Xtr, ytr, mtr = make_set(tgt_classes, 10, rng, p_small=0.2, p_noisy=0.2)
    print(f"  Hedef eğitim seti: {len(ytr)} örnek, küçük oranı {mtr[:, 0].mean():.0%}, "
          f"gürültülü oranı {mtr[:, 1].mean():.0%}")

    # ---- 1) Transfer learning
    print("\n=== 1) Hedef görev: 3 yeni şekil, sınıf başına 10 eğitim örneği ===")
    print("   yöntem                          | en iyi val doğr. | o epoch | son epoch val doğr.")
    runs = {}
    settings = [
        ("sıfırdan", False, dict(lr_body=None)),
        ("sıfırdan + augmentation", False, dict(lr_body=None, aug=True)),
        ("ön eğitimli, gövde donuk", True, dict(lr_body=0.0)),
        ("ön eğitimli, ince ayar", True, dict(lr_body=3e-4)),
        ("ön eğitimli, ince ayar + aug", True, dict(lr_body=3e-4, aug=True)),
    ]
    for name, pre, kw in settings:
        m = fresh(pre)
        hist, best = train(m, Xtr, ytr, Xva, yva, np.random.default_rng(5), epochs=150, **kw)
        runs[name] = (hist, best, m)
        print(f"   {name:<31s} |      {best[0]:.3f}       |  {best[2] + 1:4d}   |   {hist['val_acc'][-1]:.3f}")

    # ---- 2) Eğitim eğrileri ve aşırı öğrenme
    h = runs["sıfırdan"][0]
    vl = np.array(h["val_loss"])
    best_ep = int(np.argmin(vl))
    patience = 20
    stop_ep = next((e for e in range(len(vl)) if e - int(np.argmin(vl[:e + 1])) >= patience), len(vl) - 1)
    print(f"\n=== 2) Aşırı öğrenme (sıfırdan model) ===")
    print(f"  train loss: {h['train_loss'][0]:.3f} -> {h['train_loss'][-1]:.4f}")
    print(f"  val loss en düşük epoch {best_ep + 1}'de ({vl[best_ep]:.3f}), "
          f"son epoch'ta {vl[-1]:.3f}")
    print(f"  patience={patience} ile erken durdurma epoch {stop_ep + 1}'de devreye girerdi")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    ax.plot(h["train_loss"], label="train loss")
    ax.plot(h["val_loss"], label="val loss")
    ax.axvline(best_ep, ls="--", c="gray", label=f"en iyi val (epoch {best_ep + 1})")
    ax.axvline(stop_ep, ls=":", c="red", label=f"patience={patience} durdururdu")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Sıfırdan, 30 örnek: aşırı öğrenme")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    for name, (hh, _, _) in runs.items():
        ax.plot(hh["val_acc"], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val doğruluk")
    ax.set_title("Doğrulama doğruluğu")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- 3) Veri miktarı: transfer en çok az veride işe yarar
    print("\n=== 3) Veri miktarı etkisi (en iyi val doğruluğu) ===")
    print("   sınıf başına örnek | sıfırdan | ön eğitimli ince ayar")
    sizes = [5, 10, 30, 100]
    curve = []
    for n in sizes:
        Xn, yn, _ = make_set(tgt_classes, n, np.random.default_rng(100 + n), p_small=0.2, p_noisy=0.2)
        a = train(fresh(False), Xn, yn, Xva, yva, np.random.default_rng(6), epochs=100)[1][0]
        b = train(fresh(True), Xn, yn, Xva, yva, np.random.default_rng(6), epochs=100, lr_body=3e-4)[1][0]
        curve.append((a, b))
        print(f"          {n:4d}        |  {a:.3f}   |   {b:.3f}")
    curve = np.array(curve)
    ax = axes[2]
    ax.plot(sizes, curve[:, 0], "o-", label="sıfırdan")
    ax.plot(sizes, curve[:, 1], "o-", label="ön eğitimli ince ayar")
    ax.set_xscale("log")
    ax.set_xlabel("sınıf başına eğitim örneği")
    ax.set_ylabel("en iyi val doğruluk")
    ax.set_title("Transfer en çok az veride kazandırır")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(args.out_dir, "1_curves.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  -> {path}")

    # ---- 4) Hata analizi: metriği koşullara göre kır
    print("\n=== 4) Hata analizi (en iyi model: ön eğitimli + ince ayar + aug, koşullara göre) ===")
    best_name = "ön eğitimli, ince ayar + aug"
    m = runs[best_name][2]
    m.p = runs[best_name][1][1]
    pred = m.forward(Xva)[1].argmax(1)
    ok = pred == yva

    def bucket_table(model_ok):
        rows = []
        for sm in (False, True):
            for nz in (False, True):
                sel = (mva[:, 0] == sm) & (mva[:, 1] == nz)
                rows.append((("küçük" if sm else "büyük") + ", " + ("gürültülü" if nz else "temiz"),
                             sel.sum(), model_ok[sel].mean()))
        return rows

    rows = bucket_table(ok)
    for name, n, a in rows:
        print(f"   {name:<20s} n={n:4d}  doğruluk={a:.3f}")
    worst = min(rows, key=lambda r: r[2])
    print(f"  En zayıf koşul: {worst[0]}")

    # Karışıklık matrisi
    cm = np.zeros((3, 3), int)
    for t, p in zip(yva, pred):
        cm[t, p] += 1
    print("  Karışıklık matrisi (satır=gerçek, sütun=tahmin):", tgt_classes)
    for k, r in enumerate(cm):
        print(f"   {tgt_classes[k]:<6s} {r}")

    # ---- 5) Hedefli veri toplama vs rastgele veri toplama
    # Tek bir koşu şansa bağlı olabilir: 4 farklı eğitim seti ile tekrarla, ortalamaya bak.
    print("\n=== 5) +30 örnek ekle: rastgele mi, zayıf koşuldan mı? (4 tekrarın ortalaması) ===")
    w_small = worst[0].startswith("küçük")
    w_noisy = worst[0].endswith("gürültülü")
    sel = (mva[:, 0] == w_small) & (mva[:, 1] == w_noisy)
    res = {"rastgele +30": [], "hedefli +30": []}
    for rep in range(4):
        Xb, yb, _ = make_set(tgt_classes, 10, np.random.default_rng(200 + rep), p_small=0.2, p_noisy=0.2)
        Xr, yr, _ = make_set(tgt_classes, 10, np.random.default_rng(300 + rep), p_small=0.2, p_noisy=0.2)
        Xt, yt, _ = make_set(tgt_classes, 10, np.random.default_rng(300 + rep),
                             small=w_small, noisy=w_noisy)
        for name, Xa, ya in [("rastgele +30", Xr, yr), ("hedefli +30", Xt, yt)]:
            mm = fresh(True)
            _, best = train(mm, np.vstack([Xb, Xa]), np.concatenate([yb, ya]), Xva, yva,
                            np.random.default_rng(8), epochs=120, lr_body=3e-4, aug=True)
            mm.p = best[1]
            okk = mm.forward(Xva)[1].argmax(1) == yva
            res[name].append((okk.mean(), okk[sel].mean()))
    print(f"   eklenen veri         | genel val doğr. | '{worst[0]}' koşulunda doğr.")
    for name, vals in res.items():
        a = np.mean(vals, axis=0)
        print(f"   {name:<20s} |      {a[0]:.3f}      |       {a[1]:.3f}")

    # Örnek hatalar
    wrong = np.sort(np.random.default_rng(0).choice(np.where(~ok)[0], 12, replace=False))
    fig, axes = plt.subplots(2, 6, figsize=(12, 5.6))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(Xva[i].reshape(S, S), cmap="gray")
        ax.set_title(f"gerçek {tgt_classes[yva[i]]}\ntahmin {tgt_classes[pred[i]]}\n"
                     f"{'küçük' if mva[i, 0] else 'büyük'}, {'gürültülü' if mva[i, 1] else 'temiz'}",
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("Hata analizi: yanlış tahmin edilen doğrulama örnekleri")
    fig.tight_layout()
    path = os.path.join(args.out_dir, "2_errors.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  -> {path}")


if __name__ == "__main__":
    main()
