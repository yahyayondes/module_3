"""Ortam kontrolü (H0): PyTorch GPU'yu görüyor mu, YOLO çalışıyor mu, ne kadar hızlı?

Modül 3'e başlamadan önce bunu bir kez çalıştırıyorum. Bir şey eksikse burada ortaya çıksın,
bitirme betiğinin ortasında değil.

Kullanım:
  python scripts/check_env.py
  python scripts/check_env.py --device cpu
"""
import argparse
import platform
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ROOT


def main():
    ap = argparse.ArgumentParser(description="Ortam ve GPU kontrolü")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--device", default=None, help="boşsa GPU varsa GPU, yoksa CPU")
    ap.add_argument("--runs", type=int, default=30, help="hız ölçümünde kaç kez çalıştırılsın")
    a = ap.parse_args()

    print(f"Python      : {platform.python_version()}  ({platform.system()} {platform.release()})")
    print(f"PyTorch     : {torch.__version__}  (CUDA derlemesi: {torch.version.cuda})")
    print(f"Ultralytics : {ultralytics.__version__}")
    print(f"OpenCV      : {cv2.__version__}")
    print(f"NumPy       : {np.__version__}")

    gpu = torch.cuda.is_available()
    print(f"\nGPU görünüyor mu? {gpu}")
    if gpu:
        p = torch.cuda.get_device_properties(0)
        print(f"  {p.name}, {p.total_memory / 1024**3:.1f} GB bellek")
    else:
        # En sık sebep: Windows'taki NVIDIA sürücüsü, kurulan PyTorch'un CUDA sürümünden eski.
        print("  GPU görünmüyor. Önce 'nvidia-smi' çalıştır ve sağ üstteki 'CUDA Version' değerine bak.")
        print("  O değer yukarıdaki 'CUDA derlemesi'nden küçükse ya Windows'ta NVIDIA sürücüsünü güncelle")
        print("  ya da pytorch.org'daki kurulum sayfasından kendi CUDA sürümüne uygun komutu kullan.")

    device = a.device if a.device is not None else (0 if gpu else "cpu")

    # Küçük bir hız testi: sahte bir 640x480 kare üzerinde modeli birkaç kez çalıştırıyoruz.
    # İlk birkaç çalıştırma "ısınma" (GPU belleği ayrılıyor vs.), onları ölçmüyoruz.
    model = YOLO(a.model)
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(frame, device=device, verbose=False)
    times = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        model.predict(frame, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    print(f"\n{a.model} hız testi ({device}): ortalama {times.mean():.1f} ms "
          f"(~{1000 / times.mean():.0f} FPS), en kötü %95: {np.percentile(times, 95):.1f} ms")

    # Takipçi ayarlarının varsayılanları sürümden sürüme değişiyor; ezberlemek yerine kurulu dosyayı okuyoruz.
    print("\nKurulu bytetrack.yaml:")
    for line in (ROOT / "cfg/trackers/bytetrack.yaml").read_text().splitlines():
        if line and not line.startswith("#"):
            print("  " + line.split("#")[0].rstrip())

    try:
        import lap  # noqa: F401  (takipte eşleştirme için gerekli)
        print("\nlap kurulu, takip çalışabilir.")
    except ImportError:
        print("\nUYARI: lap kurulu değil. 'pip install -r requirements.txt' ile kur.")


if __name__ == "__main__":
    main()
