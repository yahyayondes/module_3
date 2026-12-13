#!/usr/bin/env bash
# Bitirme görevini baştan sona çalıştırır ve ekrana yazılan her şeyi logs/ altına da kaydeder.
#
# Kullanım (venv açıkken, repo kök klasöründen):
#   ./run.sh              # GPU ile (device 0)
#   DEVICE=cpu ./run.sh   # GPU yoksa
set -euo pipefail

cd "$(dirname "$0")"
DEVICE="${DEVICE:-0}"

# Ön kontroller: yanlış ortamda ya da veri yokken uzun uzun çalışıp sonra patlamasın
if ! python -c "import ultralytics" 2>/dev/null; then
    echo "ultralytics bulunamadı. Önce 'source .venv/bin/activate' yap." >&2
    exit 1
fi
for video in data/people.mp4 data/parking.mp4; do
    if [[ ! -f "$video" ]]; then
        echo "$video yok. Önce 'bash scripts/download_data.sh' çalıştır." >&2
        exit 1
    fi
done

mkdir -p logs
LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"

{
    echo "=== Ortam kontrolü"
    python scripts/check_env.py --device "$DEVICE"

    echo
    echo "=== 1) Kişi videosu, ByteTrack (bitirme görevi)"
    python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people \
        --classes 0 --lock_frame 340 --device "$DEVICE"

    echo
    echo "=== 2) Aynı video, BoT-SORT (karşılaştırma)"
    python src/yolo_tracking.py data/people.mp4 --out_dir outputs/people_botsort \
        --classes 0 --lock_frame 340 --tracker botsort.yaml --device "$DEVICE"

    echo
    echo "=== 3) Parking lot videosu, yukarıdan bakış, tüm sınıflar"
    python src/yolo_tracking.py data/parking.mp4 --out_dir outputs/parking --device "$DEVICE"
} 2>&1 | tee "$LOG"

echo
echo "Kayıt: $LOG"
