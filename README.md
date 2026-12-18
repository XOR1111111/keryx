# Keryx

<p align="center">
  <img src="assets/favicon.png" width="110" alt="Keryx logo" />
</p>

<p align="center">
  <strong>Keryx</strong> — Penerjemah Manga berbasis AI dengan antarmuka desktop Gruvbox.
</p>

---

**Keryx** adalah aplikasi penerjemah manga otomatis. Aplikasi mendeteksi balon percakapan dan teks, menerjemahkan lewat API LLM vision, membersihkan teks asli dengan AI Inpaint, lalu memaskan tipografi terjemahan ke dalam panel komik.

> Nama paket internal dan perintah terminal tetap `cypy` agar kompatibel dengan pengaturan, cache, dan instalasi yang sudah ada.

## Fitur

### Deteksi & pembersihan
- **Detektor balon default RTDetrV2** — mendeteksi balon, teks di dalam balon, teks di luar balon (`text_free`), dan teks pada kotak narasi gelap. Model dilepas dari VRAM sebelum LaMa berjalan supaya hemat memori GPU.
- **Pilihan detektor:** `RTDetrV2 (default)`, `MangaLens` (segmentasi kontur balon YOLO11n-seg PyTorch), dan `eyecyre (fallback)` yang selalu tersedia offline. Kitsumed sudah dihapus dan tidak lagi didukung.
- **Mask balon tiga mode** (Pengaturan Lanjutan → `MASK BALON`):
  - **Hybrid (MangaLens)** — unit dari RTDetrV2, kontur balon dari MangaLens; hanya huruf yang dihapus, garis balon tetap utuh.
  - **Flood lokal** — kontur balon dari flood kertas lokal + GrabCut, ringan tanpa model segmen.
  - **Tanpa mask** — kotak inset biasa; paling cepat tetapi artwork di sekitar teks bisa ikut terhapus.
- **AI Inpaint LaMa** — default Big-LaMa SafeTensors (PyTorch CUDA, fallback CPU), fallback otomatis ke LaMa ONNX. Tersedia juga opsi model ringan MI-GAN/AOT-GAN 512.
- **Mode pembersihan** — `AI Inpaint` atau `Mati` (teks asli dibiarkan, hanya ditimpa terjemahan).
- **Webtoon split** — strip vertikal yang sangat tinggi dipecah otomatis di celah panel, diterjemahkan per segmen, lalu digabung kembali.
- **Debug Filter Panel** — mematik SFX/onomatope berdasarkan mode `ringan`/`sedang`/`berat`, dengan crop debug yang selalu tersedia untuk inspeksi.

### Terjemahan
- **Beberapa provider LLM vision:** Google Gemini, OpenAI, Zen (opencode.ai), OpenCode Go, AMD Token Lab, OpenRouter, dan endpoint Custom OpenAI-compatible.
- **Gaya prompt:** `Adult (18+)` dan `Romance`.
- **Bahasa target:** English, Indonesian, Japanese, Mandarin, Spanish, Portuguese, Javanese, Korean, Russian, Thai.
- **Mosaic batching & parallel workers** — beberapa permintaan diterjemahkan bersamaan (default 4 worker), dengan pembagian halaman otomatis untuk batch besar.
- **Retry pintar** — mengulang balon yang terlewat atau dijawab `SKIP`, dengan batas percobaan yang bisa diatur.
- **Penempatan teks adaptif** — teks mengikuti ukuran balon, pelebaran otomatis untuk kotak sempit/tinggi, pencegahan pemotongan kata menjadi kolom satu huruf, ukuran font minimum, dan warna teks bebas otomatis/manual.

### Cache & Render Ulang
- **Translation cache** — hasil terjemahan per halaman disimpan; render ulang (ganti font, mask, format ekspor, atau buka ulang aplikasi) **0 panggilan API**.
- **Detection cache** — hasil deteksi halaman yang sama dipakai ulang.
- **Inpaint cache** — halaman yang sudah dibersihkan tidak di-inpaint ulang.
- **Render Ulang** — tombol khusus untuk merender ulang hasil yang sudah ada tanpa memanggil API.

### Format & alur kerja
- **Input:** gambar PNG/JPG/JPEG/WEBP, PDF, arsip ZIP/CBZ/RAR/CBR, dan folder (batch), dengan urutan halaman yang terjaga.
- **Drag & Drop** file, folder, atau arsip langsung ke jendela GUI awal.
- **GUI desktop** (CustomTkinter, tema Gruvbox):
  - Panel pengaturan sumber, provider/API pool, bahasa, gaya prompt, dan mode SFX.
  - **Activity Feed** dengan filter `Semua | Penting | Error`, ringkasan status/cache/API/durasi, serta auto-scroll yang bisa dijeda.
  - Dialog **Pengaturan Lanjutan** untuk font manga, format output, detektor & mask, model inpaint, cache, dan parameter render.
- **Mode CLI interaktif** untuk menerjemahkan lewat terminal.
- **Ekspor fleksibel:** PDF, CBZ, mengikuti format input (`auto`), atau simpan gambar PNG saja; format gambar per halaman `auto`/`png`/`webp` dengan kualitas WebP yang bisa diatur.

## Kebutuhan Sistem

- **Python 3.8+**
- Dependensi utama terpasang lewat `pip install -e .` (CustomTkinter, OpenCV, Pillow, PyMuPDF, NumPy, onnxruntime, ultralytics, dan lainnya).
- **GPU/CUDA opsional** tetapi disarankan untuk RTDetrV2 dan LaMa PyTorch.
- Untuk backend PyTorch LaMa: `pip install -e ".[torch-inpaint]"`.
- Model detektor/segmentasi/inpaint dapat diunduh lewat tombol yang tersedia di **Pengaturan Lanjutan**.

## Instalasi

```bash
# dari folder proyek Keryx
python -m venv venv
source venv/bin/activate          # Linux / macOS

pip install -e .

# opsional: backend PyTorch untuk LaMa
pip install -e ".[torch-inpaint]"
```

Jika belum ada `.env`, buat manual atau salin dari `.env.example`, lalu isi API key provider yang dipakai. Pengaturan lain tersimpan di `settings.json` dan bisa diubah lewat GUI.

## Penggunaan

```bash
# Mode GUI (default)
cypy

# Mode CLI interaktif
cypy --cli
```

Di GUI:
1. Pilih file/folder/arsip sumber atau tarik ke jendela.
2. Pilih provider, model, bahasa target, dan gaya prompt.
3. Klik **Terjemahkan**.
4. Setelah selesai, ubah font/mask/format bila perlu lalu klik **Render Ulang** (tanpa API).
5. Buka **Pengaturan Lanjutan** untuk model detektor, mask balon, model inpaint, cache, dan opsi render lainnya.

## Perintah CLI

Saat berada di mode `--cli`, ketik perintah berikut di prompt:

| Perintah | Deskripsi |
| :--- | :--- |
| Tarik file/folder/PDF/arsip | Terjemahkan file atau folder |
| `lang` / `switch` / `change` | Ganti bahasa target |
| `genre` / `prompt` / `style` | Ganti gaya prompt (`Adult (18+)` / `Romance`) |
| `provider` / `api` | Ganti provider LLM |
| `model` | Ganti nama model aktif |
| `status` | Tampilkan konfigurasi saat ini |
| `test` / `test-api` / `api-test` | Uji koneksi API provider |
| `tweak` | Atur parameter layout dan filter |
| `help` | Tampilkan daftar perintah |
| `stop` / `exit` / `quit` | Keluar dari CLI |

## Struktur Proyek

```text
cypy/
├── app.py                  # Entry point GUI/CLI
├── core/                   # Deteksi, terjemahan, inpaint, cache, provider
├── gui/                    # Antarmuka CustomTkinter (tema Gruvbox)
├── cli/                    # Mode terminal interaktif
├── assets/                 # Logo, ikon, font
├── models/                 # Model lokal yang tersedia
└── scripts/setup.sh        # Skrip bantuan setup
```

## Catatan Keamanan & Data

- API key dan `settings.json` bersifat pribadi — jangan dibagikan atau di-commit.
- Cache, model unduhan, dan data aplikasi disimpan di folder data lokal, bukan di dalam paket aplikasi.
- `Render Ulang` tidak memanggil API; hanya memakai cache terjemahan yang sudah ada.

## Lisensi

MIT
