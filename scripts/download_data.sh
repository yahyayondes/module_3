#!/usr/bin/env bash
# Bitirme görevinde kullandığım iki hazır videoyu data/ altına indirir.
# Kaynak: Intel IoT DevKit sample-videos (CC-BY-4.0), https://github.com/intel-iot-devkit/sample-videos
#
# Kullanım (repo kök klasöründen):
#   bash scripts/download_data.sh
set -euo pipefail

cd "$(dirname "$0")/.."
BASE="https://github.com/intel-iot-devkit/sample-videos/raw/master"
mkdir -p data

download() {
    local remote_name="$1" local_name="$2" expected_sha="$3"
    local path="data/${local_name}"
    if [[ -f "$path" ]]; then
        echo "Zaten var, atlıyorum: $path"
    else
        echo "İndiriliyor: $remote_name -> $path"
        # Önce .part dosyasına indiriyoruz; yarıda kesilirse yarım dosya "zaten var" sanılmasın
        curl -fL --retry 3 -o "$path.part" "$BASE/$remote_name"
        mv "$path.part" "$path"
        # Ham veriyi yanlışlıkla ezmeyelim (Modül 1'deki gibi)
        chmod a-w "$path"
    fi
    # Dosyanın bozuk ya da farklı inmediğinden emin olmak için parmak izini kontrol ediyoruz
    local actual_sha
    actual_sha="$(sha256sum "$path" | cut -d' ' -f1)"
    if [[ "$actual_sha" == "$expected_sha" ]]; then
        echo "  sha256 tamam"
    else
        echo "  UYARI: sha256 beklenenden farklı ($actual_sha)" >&2
    fi
}

download people-detection.mp4            people.mp4  18ffe8672d741e3e29c9d891d22c59d453720b086c25b35c88b393d55f92f693
download person-bicycle-car-detection.mp4 parking.mp4 452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef
