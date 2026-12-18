# Keryx

<p align="center">
  <img src="assets/favicon.png" width="110" alt="Keryx logo" />
</p>

<p align="center">
  <strong>Keryx</strong> — Penerjemah Manga berbasis AI dengan antarmuka desktop Gruvbox.
</p>

---

**Keryx** adalah aplikasi penerjemah manga otomatis. Aplikasi mendeteksi balon percakapan dan teks, menerjemahkan lewat API LLM vision, membersihkan teks asli dengan AI Inpaint, lalu memasang tipografi terjemahan ke dalam panel komik.

> Nama paket dan perintah terminal sekarang `keryx`.

## Fitur

### Deteksi & pembersihan
- **Detektor balon default RTDetrV2** — mendeteksi balon, teks di dalam balon, dan teks di luar balon (`text_free`), termasuk teks pada kotak narasi gelap. Model dilepas dari VRAM sebelum LaMa berjalan supaya hemat memori GPU.
- **Pilihan detektor** (`Pengaturan Lanjutan → DETEKTOR BALON`):
  - `RTDetrV2 (default)` — comic text & bubble detector berbasis HuggingFace Transformers.
  - `MangaLens` — segmentasi kontur balon YOLO11n-seg (PyTorch/Ultralytics).
  - `eyecyre (fallback)` — model YOLOv8 bawaan yang selalu tersedia offline (hanya kotak, tanpa mask).
  - Kitsumed sudah dihapus dan tidak lagi didukung.
- **Sumber mask balon tiga mode** (`Pengaturan Lanjutan → MASK BALON`):
  - **Hybrid (MangaLens)** — unit dari detektor + kontur balon dari MangaLens; hanya huruf yang dihapus, garis balon tetap utuh.
  - **Flood lokal** — kontur balon dari flood kertas lokal + GrabCut, ringan tanpa model segmen.
  - **Tanpa mask** — kotak inset biasa; paling cepat tetapi artwork di sekitar teks bisa ikut terhapus.
- **AI Inpaint** (`Pengaturan Lanjutan → PEMBERSIHAN TEKS`):
  - `LaMa Manga Torch SafeTensors (CUDA)` — default, big-LaMa manga fine-tune di PyTorch, fallback otomatis ke CPU.
  - `LaMa FP16 ONNX (CPU)` — fallback ONNX saat torch/safetensors atau model PyTorch tidak tersedia.
  - `LaMa FP32 ONNX` — model lokal eksperimental.
  - `MI-GAN 512 ONNX` dan `AOT-GAN 512 ONNX` — pilihan ringan eksperimental.
  - Metode pembersihan: `AI Inpaint` atau `Mati` (teks asli dibiarkan, hanya ditimpa terjemahan).
- **Webtoon split** — strip vertikal yang sangat tinggi dipecah otomatis di celah panel, diterjemahkan per segmen, lalu digabung kembali.
- **Panel Filter & Debug Filter** — filter SFX/onomatope dengan mode `mati` / `ringan` / `sedang` / `berat`, crop yang dibuang disimpan sebagai galeri untuk inspeksi, dipulihkan, atau dihapus. Sumber JP/CN melewati filter SFX otomatis. Tombol **Scan** menjalankan deteksi saja tanpa memanggil API lalu membuka Panel Filter untuk memilah kandidat sebelum terjemahan.

### Terjemahan
- **Tujuh provider LLM vision:** Google Gemini, OpenAI, Zen (opencode.ai), OpenCode Go, AMD Token Lab, OpenRouter, dan endpoint Custom OpenAI-compatible (dengan base URL sendiri).
- **Pool API key** — beberapa API key per provider dengan status limit dan pemulihan otomatis (`pool 1`, `pool 2`, …).
- **Gaya prompt:** `Adult (18+)` dan `Romance`.
- **Bahasa sumber:** English, Japanese, Chinese.
- **Bahasa target:** English, Indonesian, Japanese, Mandarin, Spanish, Portuguese, Javanese, Korean, Russian, Thai (plus input bahasa kustom di CLI).
- **Mosaic batching & parallel workers** — beberapa permintaan diterjemahkan bersamaan (default 4 worker), dengan pembagian halaman otomatis untuk batch besar.
- **Retry pintar** — mengulang balon yang terlewat, dijawab `SKIP`, atau masih berupa teks Inggris yang belum diterjemahkan, dengan batas percobaan yang bisa diatur.
- **Penempatan teks adaptif** — teks mengikuti ukuran balon, pelebaran otomatis untuk kotak sempit/tinggi, pencegahan pemotongan kata menjadi kolom satu huruf, ukuran font minimum, hyphenation, serta warna teks bebas otomatis/manual.

### Cache & Render Ulang
- **Translation cache** — hasil terjemahan per halaman disimpan di `cache/translate/`; render ulang (ganti font, mask, format ekspor, atau buka ulang aplikasi) memakai cache tanpa panggilan API.
- **Detection cache** — hasil deteksi halaman yang sama dipakai ulang (`cache/detect/`).
- **Inpaint cache** — halaman yang sudah dibersihkan tidak di-inpaint ulang (`cache/inpaint/`).
- **Render Ulang** — tombol khusus untuk merender ulang hasil yang sudah ada tanpa memanggil API.
- **Bersihkan cache** (`Pengaturan Lanjutan → CACHE`) — menghapus cache deteksi, terjemahan, inpaint, dan gambar debug tanpa menyentuh halaman sumber atau hasil terjemahan. Galeri Panel Filter punya tombol terpisah untuk menghapus crop debug.
- **Format cache:**
  - `cache/translate/<signature>-<bahasa>.json`
  - `cache/detect/detect.sqlite3` (SQLite: 1 halaman = 1 baris + mask BLOB terkompresi)
  - `cache/inpaint/<hash>.webp`
  - `keryx_cache/debug_filter_sfx/` dan `keryx_cache/sfx_exclude/` untuk Panel Filter

### Format & alur kerja
- **Input:** gambar PNG/JPG/JPEG/WEBP, PDF, arsip ZIP/CBZ/RAR/CBR, dan folder (batch), dengan urutan halaman yang terjaga. Pemilih file GUI membuka satu input per waktu; folder dipilih sebagai batch.
- **Drag & Drop** file, folder, atau arsip langsung ke jendela GUI awal.
- **GUI desktop** (CustomTkinter, tema Gruvbox):
  - Panel **SUMBER** dan **PENGATURAN** (bahasa sumber, provider, API key + pool, model, mode SFX, base URL custom, gaya prompt).
  - Tombol **Terjemahkan**, **Scan** (deteksi tanpa API untuk Panel Filter), **Render Ulang**, serta dialog pengaturan lanjutan.
  - **Activity Feed** (`AKTIVITAS`) dengan filter `Semua | Penting | Error`, ringkasan status/cache/API/durasi, serta auto-scroll yang bisa dijeda.
  - Dialog **Pengaturan Lanjutan** untuk font manga, format output, detektor & mask balon, cache, request API, crop mozaik, rendering, penempatan & warna teks, serta pembersihan teks.
  - **Simpan sebagai Default** dan **Reset ke Default** berdasarkan snapshot `settings.baseline.json`.
- **Mode CLI interaktif** untuk menerjemahkan lewat terminal.
- **Ekspor fleksibel:** PDF, CBZ, mengikuti format input (`auto`), atau hanya simpan gambar halaman; format gambar per halaman `auto`/`png`/`webp` dengan kualitas WebP 50–100 (default 90).
- **Data & ekspor:** pengaturan, API key, dan pool disimpan di `settings.json`; baseline reset di `settings.baseline.json`; status limit key di `api_pool_state.json`.
- **Shortcut desktop Windows otomatis** saat pertama kali dijalankan dari build frozen.

## Kebutuhan Sistem

- **Python 3.8+**
- Dependensi utama terpasang lewat `pip install -e .` (CustomTkinter, OpenCV, Pillow, PyMuPDF, NumPy, python-dotenv, requests, rarfile, google-genai, tkinterdnd2, onnxruntime, ultralytics, dan lainnya).
- **GPU/CUDA opsional** tetapi disarankan untuk RTDetrV2 dan LaMa PyTorch.
- Untuk backend PyTorch LaMa: `pip install -e ".[torch-inpaint]"`.
- Transformers + torch dibutuhkan untuk detektor RTDetrV2 (diunduh/dimuat saat model dipakai).
- CATATAN: Kalau `rarfile` dipakai untuk RAR, pastikan `unrar` tersedia di sistem.
- Model detektor/segmentasi/inpaint dapat diunduh lewat tombol yang tersedia di **Pengaturan Lanjutan**, atau lewat CLI.

## Instalasi

```bash
# dari folder proyek Keryx
python -m venv venv
source venv/bin/activate          # Linux / macOS

pip install -e .

# opsional: backend PyTorch untuk LaMa
pip install -e ".[torch-inpaint]"
```

Atau jalankan skrip bantuan:

```bash
bash scripts/setup.sh
```

Jika belum ada `.env`, buat manual atau salin dari `.env.example`, lalu isi API key provider yang dipakai. Pengaturan lain tersimpan di `settings.json` dan bisa diubah lewat GUI.

## Penggunaan

```bash
# Mode GUI (default)
keryx

# Mode CLI interaktif
keryx --cli
```

Di GUI:
1. Pilih file/folder/arsip sumber atau tarik ke jendela.
2. Pilih bahasa sumber, provider, model, bahasa target, dan gaya prompt.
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
| `tweak` | Atur parameter layout dan filter (`set <param> <nilai>`) |
| `help` | Tampilkan daftar perintah |
| `stop` / `exit` / `quit` | Keluar dari CLI |

### Manajer model via modul

```bash
# lihat status dan unduh model detektor
python -m keryx.core.detector_models --list
python -m keryx.core.detector_models --download rtdetr_v2 mangalens

# lihat status dan unduh model inpaint
python -m keryx.core.inpaint_models --list
python -m keryx.core.inpaint_models --download lama_manga
```

## Struktur Proyek

```text
keryx/
├── pyproject.toml              # Metadata paket, dependensi, script `keryx`
├── README.md
├── assets/                     # Logo, ikon, font manga
├── models/                     # Model lokal detektor & inpaint
├── venv/                       # Virtual environment lokal (tidak di-commit)
├── settings.json               # Pengaturan & API key pengguna (tidak di-commit)
├── settings.baseline.json      # Snapshot default untuk Reset (tidak di-commit)
├── scripts/
│   └── setup.sh                # Skrip bantuan setup
└── keryx/
    ├── app.py                  # Entry point GUI/CLI
    ├── core/
    │   ├── config.py           # AppConfig, ConfigManager, provider & parameter
    │   ├── detector_models.py  # Registry + downloader detektor
    │   ├── detectors.py        # Wrapper RTDetrV2, MangaLens, eyecyre
    │   ├── inpaint_models.py   # Registry + downloader model inpaint
    │   ├── translator.py       # Pipeline terjemahan, webtoon, arsip, PDF
    │   ├── providers/          # Gemini, OpenAI, Zen, OpenCode Go, Tokenlab,
    │   │                       # OpenRouter, Custom
    │   └── services/           # cache, inpaint, image/render, sfx_exclude,
    │                           # rate limiter, API pool, font, usage, dll.
    ├── gui/
    │   ├── window.py           # Jendela utama & Activity Feed
    │   ├── advanced_settings.py
    │   ├── debug_filter.py     # Galeri Panel Filter
    │   ├── dialogs.py, widgets.py, theme.py
    ├── cli/
    │   ├── controller.py       # Loop & perintah CLI interaktif
    │   └── ui.py               # Tampilan terminal
    └── ...
```

## Catatan Keamanan & Data

- API key dan `settings.json` bersifat pribadi — jangan dibagikan atau di-commit.
- Cache, model unduhan, dan data aplikasi disimpan di folder data lokal, yaitu `data_dir` milik aplikasi (pada checkout ini: folder root proyek; di build Windows: `$LOCALAPPDATA/keryx`).
- `Render Ulang` tidak memanggil API; hanya memakai cache terjemahan yang sudah ada.
- `Bersihkan cache` tidak menghapus halaman sumber maupun hasil terjemahan.

## Lisensi

MIT
