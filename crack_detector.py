"""
Crack Detector - Deteksi Retak pada Jalan dan Tembok
=====================================================
Fungsi Project:
  Menganalisis gambar jalan/tembok untuk mendeteksi retakan secara otomatis.
  Program ini membantu inspeksi visual dengan:
    1. Menemukan area retak di gambar
    2. Menganalisis pola retak (arah, panjang, lebar, jenis)
    3. Menilai tingkat keparahan kerusakan
    4. Menyimpan laporan hasil analisis ke file JSON

Keterbatasan:
  - Ini pendekatan klasik (tanpa AI/ML), rentan terhadap bayangan & noise
  - Akurasi bergantung pada kualitas foto dan pencahayaan
  - Cocok untuk demo/belajar, bukan produksi industri
"""

import cv2
import numpy as np
import json
import math
import os
from datetime import datetime


# ─────────────────────────────────────────────
# KONFIGURASI PARAMETER DETEKSI
# ─────────────────────────────────────────────
CONFIG = {
    "blur_kernel": 5,          # Ukuran kernel blur (harus angka ganjil)
    "canny_low": 30,           # Batas bawah deteksi tepi
    "canny_high": 100,         # Batas atas deteksi tepi
    "min_crack_area": 50,      # Area minimum (piksel) agar dianggap retak, bukan noise
    "morph_kernel": 3,         # Kernel morfologi untuk memperjelas retak
}

# Batas tingkat keparahan berdasarkan persentase area retak
SEVERITY_THRESHOLD = {
    "ringan":  (0,    1.0),    # 0% - 1%
    "sedang":  (1.0,  3.0),    # 1% - 3%
    "parah":   (3.0,  float('inf')),  # > 3%
}


# ─────────────────────────────────────────────
# FUNGSI PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_image(image_bgr):
    """
    Siapkan gambar sebelum deteksi retak.
    Langkah: grayscale → blur → CLAHE (perkuat kontras lokal) → Canny edge
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Gaussian blur untuk kurangi noise kecil
    blurred = cv2.GaussianBlur(gray, (CONFIG["blur_kernel"], CONFIG["blur_kernel"]), 0)

    # CLAHE: perkuat kontras di area gelap/terang secara lokal
    # Ini membantu retak yang kontrasnya rendah tetap terdeteksi
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    # Deteksi tepi dengan Canny
    edges = cv2.Canny(enhanced, CONFIG["canny_low"], CONFIG["canny_high"])

    # Morfologi: tutup celah kecil di garis retak agar tersambung
    kernel = np.ones((CONFIG["morph_kernel"], CONFIG["morph_kernel"]), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return closed, gray


# ─────────────────────────────────────────────
# FUNGSI ANALISIS POLA RETAK
# ─────────────────────────────────────────────
def classify_crack_direction(angle_deg):
    """
    Klasifikasi arah retak berdasarkan sudut dominan.
    Sudut: 0°/180° = horizontal, 90° = vertikal, lainnya = diagonal
    """
    a = abs(angle_deg) % 180
    if a < 30 or a > 150:
        return "horizontal"
    elif 60 < a < 120:
        return "vertikal"
    else:
        return "diagonal"


def classify_crack_type(area, perimeter, aspect_ratio, branch_count):
    """
    Tebak jenis retak dari bentuk geometrinya.
    Ini perkiraan kasar — jangan dijadikan acuan teknik sipil.
    """
    # Rasio perimeter terhadap area: retak tipis panjang = linear
    compactness = (perimeter ** 2) / (area + 1)

    if branch_count >= 3:
        return "alligator"        # Retak bercabang banyak seperti kulit buaya
    elif compactness > 200 and aspect_ratio > 4:
        return "linear"           # Retak memanjang lurus/tidak bercabang
    elif aspect_ratio <= 2:
        return "area"             # Retak melebar, bentuk agak bulat
    else:
        return "hairline"         # Retak rambut: tipis, halus


def estimate_branch_count(contour_mask):
    """
    Perkiraan jumlah cabang retak dengan skeleton analysis sederhana.
    Deteksi titik percabangan pada garis yang sudah ditipiska (skeletonized).
    """
    # Thinning: perkecil garis jadi 1 piksel tebal
    skeleton = cv2.ximgproc.thinning(contour_mask) if hasattr(cv2, 'ximgproc') else contour_mask

    # Hitung tetangga setiap piksel putih — titik cabang punya 3+ tetangga
    kernel = np.ones((3, 3), np.uint8)
    neighbor_count = cv2.filter2D((skeleton > 0).astype(np.uint8), -1, kernel)
    branch_points = np.sum((skeleton > 0) & (neighbor_count >= 4))
    return int(branch_points)


def analyze_crack(contour, image_shape):
    """
    Analisis satu kontur retak dan kembalikan semua metrik.
    """
    h_img, w_img = image_shape[:2]
    total_pixels = h_img * w_img

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=False)

    # Bounding box dan aspect ratio
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = max(w, h) / (min(w, h) + 1)

    # Panjang perkiraan dalam piksel (gunakan panjang busur kontur)
    length_px = perimeter

    # Lebar perkiraan: area / panjang
    width_px = (area / (length_px + 1)) * 2

    # Arah dominan menggunakan PCA (Principal Component Analysis)
    # Ubah kontur jadi array titik 2D
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) >= 5:
        mean, eigenvectors, _ = cv2.PCACompute2(pts, mean=None)
        angle_rad = math.atan2(eigenvectors[0, 1], eigenvectors[0, 0])
        angle_deg = math.degrees(angle_rad)
    else:
        angle_deg = 0.0

    direction = classify_crack_direction(angle_deg)

    # Persentase area retak terhadap total gambar
    area_pct = (area / total_pixels) * 100

    # Buat mask kontur untuk estimasi cabang
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=2)
    branches = estimate_branch_count(mask)

    crack_type = classify_crack_type(area, perimeter, aspect_ratio, branches)

    return {
        "bounding_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        "area_px": round(float(area), 2),
        "area_persen": round(area_pct, 4),
        "panjang_px": round(float(length_px), 2),
        "lebar_estimasi_px": round(float(width_px), 2),
        "sudut_derajat": round(float(angle_deg), 2),
        "arah": direction,
        "jenis_retak": crack_type,
        "jumlah_cabang": branches,
        "aspect_ratio": round(float(aspect_ratio), 2),
    }


# ─────────────────────────────────────────────
# FUNGSI PENILAIAN KEPARAHAN
# ─────────────────────────────────────────────
def assess_severity(total_crack_area_pct, crack_count):
    """
    Nilai keparahan keseluruhan berdasarkan total area retak.
    """
    for level, (low, high) in SEVERITY_THRESHOLD.items():
        if low <= total_crack_area_pct < high:
            severity = level
            break
    else:
        severity = "parah"

    rekomendasi = {
        "ringan": "Pemantauan rutin. Pertimbangkan perawatan preventif dalam 6-12 bulan.",
        "sedang": "Perlu perbaikan segera. Lakukan pengisian retak (crack sealing) dalam 1-3 bulan.",
        "parah":  "SEGERA tangani. Retak ekstensif menunjukkan kerusakan struktural. Konsultasi insinyur sipil.",
    }

    return {
        "tingkat": severity,
        "rekomendasi": rekomendasi[severity],
        "jumlah_retakan": crack_count,
        "total_area_retak_persen": round(total_crack_area_pct, 4),
    }


# ─────────────────────────────────────────────
# FUNGSI VISUALISASI
# ─────────────────────────────────────────────
def draw_results(image_bgr, cracks_data, severity):
    """
    Gambar hasil deteksi di atas gambar asli.
    Warna: hijau = ringan, kuning = sedang, merah = parah
    """
    COLOR_MAP = {
        "ringan": (0, 200, 0),
        "sedang": (0, 165, 255),
        "parah":  (0, 0, 220),
    }
    color = COLOR_MAP.get(severity["tingkat"], (255, 255, 0))
    result = image_bgr.copy()

    for crack in cracks_data:
        bb = crack["bounding_box"]
        x, y, w, h = bb["x"], bb["y"], bb["w"], bb["h"]

        # Kotak pembatas
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

        # Label: jenis + arah
        label = f"{crack['jenis_retak']} | {crack['arah']}"
        cv2.putText(result, label, (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Panel info di pojok kiri bawah
    h_img, w_img = result.shape[:2]
    overlay = result.copy()
    cv2.rectangle(overlay, (0, h_img - 70), (320, h_img), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, result, 0.4, 0, result)

    info_lines = [
        f"Retakan: {severity['jumlah_retakan']}  |  Area: {severity['total_area_retak_persen']:.3f}%",
        f"Keparahan: {severity['tingkat'].upper()}",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(result, line, (8, h_img - 45 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return result


# ─────────────────────────────────────────────
# FUNGSI UTAMA
# ─────────────────────────────────────────────
def detect_cracks(image_path, output_dir="output"):
    """
    Pipeline utama: load → preprocess → deteksi → analisis → simpan
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load gambar
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    print(f"[INFO] Gambar dimuat: {image_path}  ({image.shape[1]}x{image.shape[0]} px)")

    # 2. Preprocessing
    edge_mask, gray = preprocess_image(image)
    print(f"[INFO] Preprocessing selesai (Canny + CLAHE)")

    # 3. Temukan kontur (outline retak)
    contours, _ = cv2.findContours(edge_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4. Filter kontur yang terlalu kecil (noise)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= CONFIG["min_crack_area"]]
    print(f"[INFO] Kontur ditemukan: {len(contours)}  →  valid (≥{CONFIG['min_crack_area']}px²): {len(valid_contours)}")

    # 5. Analisis setiap retak
    cracks_result = []
    for i, contour in enumerate(valid_contours):
        crack_info = analyze_crack(contour, image.shape)
        crack_info["id"] = i + 1
        cracks_result.append(crack_info)
        print(f"  Retak #{i+1}: {crack_info['jenis_retak']:10s} | {crack_info['arah']:10s} "
              f"| panjang={crack_info['panjang_px']:.0f}px | area={crack_info['area_persen']:.3f}%")

    # 6. Penilaian keparahan keseluruhan
    total_area_pct = sum(c["area_persen"] for c in cracks_result)
    severity = assess_severity(total_area_pct, len(cracks_result))

    print(f"\n[HASIL] Keparahan: {severity['tingkat'].upper()}")
    print(f"[HASIL] {severity['rekomendasi']}")

    # 7. Simpan hasil visual
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    result_img = draw_results(image, cracks_result, severity)
    output_img_path = os.path.join(output_dir, f"{base_name}_result.jpg")
    cv2.imwrite(output_img_path, result_img)

    # Simpan juga edge mask untuk debug
    debug_path = os.path.join(output_dir, f"{base_name}_edges.jpg")
    cv2.imwrite(debug_path, edge_mask)

    # 8. Susun data laporan
    report = {
        "metadata": {
            "file_input": image_path,
            "file_output": output_img_path,
            "waktu_analisis": datetime.now().isoformat(),
            "ukuran_gambar": {
                "lebar_px": image.shape[1],
                "tinggi_px": image.shape[0],
            },
            "konfigurasi_detektor": CONFIG,
        },
        "penilaian_keparahan": severity,
        "daftar_retakan": cracks_result,
        "ringkasan": {
            "total_retakan": len(cracks_result),
            "retak_terpanjang_px": max((c["panjang_px"] for c in cracks_result), default=0),
            "retak_terlebar_px": max((c["lebar_estimasi_px"] for c in cracks_result), default=0),
            "jenis_dominan": (
                max(set(c["jenis_retak"] for c in cracks_result),
                    key=lambda t: sum(1 for c in cracks_result if c["jenis_retak"] == t))
                if cracks_result else "tidak ada"
            ),
            "arah_dominan": (
                max(set(c["arah"] for c in cracks_result),
                    key=lambda d: sum(1 for c in cracks_result if c["arah"] == d))
                if cracks_result else "tidak ada"
            ),
        }
    }

    # 9. Simpan ke JSON
    json_path = os.path.join(output_dir, f"{base_name}_laporan.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[SIMPAN] Gambar hasil  → {output_img_path}")
    print(f"[SIMPAN] Edge mask     → {debug_path}")
    print(f"[SIMPAN] Laporan JSON  → {json_path}")

    return report


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Ambil path gambar dari argumen, atau pakai default
    image_path = sys.argv[1] if len(sys.argv) > 1 else "sample_crack.jpg"

    report = detect_cracks(image_path, output_dir="output")

    print("\n" + "="*50)
    print("RINGKASAN AKHIR")
    print("="*50)
    r = report["ringkasan"]
    s = report["penilaian_keparahan"]
    print(f"  Total retakan   : {r['total_retakan']}")
    print(f"  Jenis dominan   : {r['jenis_dominan']}")
    print(f"  Arah dominan    : {r['arah_dominan']}")
    print(f"  Retak terpanjang: {r['retak_terpanjang_px']:.0f} px")
    print(f"  Total area retak: {s['total_area_retak_persen']:.4f}%")
    print(f"  Keparahan       : {s['tingkat'].upper()}")
    print(f"  Rekomendasi     : {s['rekomendasi']}")
