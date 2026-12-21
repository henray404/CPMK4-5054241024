# TM-15: Inpainting Klasik vs Deep Learning vs Patch-Based

Tugas CPMK 4 Visi Komputer. Mochammad Henry Alifian, NRP 5054241024.

## Penugasan NRP

Tiga digit terakhir NRP: D3 = 0, D2 = 2, D1 = 4.

| Digit | Aturan | Hasil |
|---|---|---|
| D1 = 4 | genap | Track I: Inpainting. Baseline Telea (`cv2.INPAINT_TELEA`) dan LaMa pretrained |
| D2 = 2 | 2 mod 3 = 2 | Metode ketiga: inpainting patch-based buatan sendiri (pencarian patch SSD, isi dari tepi ke dalam) |
| D3 = 0 | 0 mod 3 = 0 | Mask persegi dengan rasio luas 10%, 25%, dan 40% |

## Cara menjalankan

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_weights.py      # bobot Big-LaMa (206 MB) ke weights/
python run_all.py               # semua tabel dan gambar dari data/raw/
```

Angka di `results/` berasal dari laptop dengan RTX 5050 Laptop GPU 8 GB (WSL Ubuntu, torch 2.9.1+cu128). Tanpa GPU, `run_all.py` tetap jalan di CPU.

Demo dengan citra dan mask baru:

```bash
python inpaint.py --image citra.jpg --mask mask.png                 # ketiga metode
python inpaint.py --image citra.jpg --mask mask.png --method patch --patch 13
python inpaint.py --image citra.jpg --mask mask.png --method telea --radius 9
python inpaint.py --image citra.jpg --rect 0.25 --gt citra.jpg      # mask persegi + metrik
```

Mask berupa citra biner dengan putih sebagai area hilang. Hasil masuk ke `out/`.

| Parameter | Default | Pengaruh |
|---|---|---|
| `--radius` | 3 | Radius tetangga Telea. Makin besar, isian makin halus dan blur |
| `--patch` | 9 | Sisi patch metode patch-based. Makin besar, struktur makin utuh, detail makin kasar, dan proses makin cepat |
| `--search` | 64 | Radius awal pencarian patch. Diperbesar otomatis bila tidak ada sumber utuh. 0 = seluruh citra |
| `--max-side` | 512 | Sisi terpanjang saat diproses. 0 = resolusi asli (patch-based jadi sangat lambat) |

## Metode

1. **Telea (2004).** Fast marching dari tepi mask ke dalam. Tiap piksel diisi dengan rata-rata berbobot tetangga yang sudah diketahui. Cepat, tetapi blur pada area besar.
2. **LaMa (Suvorov dkk., 2022).** Generator dengan Fast Fourier Convolution sehingga receptive field-nya global sejak layer awal. Dilatih dengan mask besar dan loss perseptual berbasis segmentasi (high receptive field perceptual loss) plus adversarial. Bobot Big-LaMa dipakai apa adanya tanpa fine-tune.
3. **Patch-SSD (buatan sendiri, `inpaint.py:patch_inpaint`).** Tiap iterasi memilih titik di tepi area hilang yang patch-nya paling banyak berisi piksel diketahui. Patch sumber dicari dengan SSD terkecil, dihitung hanya pada piksel yang sudah diketahui. Piksel sumber lalu disalin ke bagian yang hilang. Patch sumber hanya diambil dari area yang utuh sejak awal.

Semua hasil dikompositkan: piksel di luar mask = citra masukan. Isi asli di bawah mask dihapus sebelum diberikan ke metode.

## Protokol evaluasi

- Citra diproses di sisi terpanjang 512 px. LaMa dilatih di crop 256 px tetapi tetap stabil di resolusi lebih tinggi, dan Patch-SSD tetap beberapa detik per citra.
- Mask persegi dengan rasio sisi sama dengan citra. Pusatnya per foto ada di `data/scenes.csv`.
- Acuan = foto asli sebelum dimask.
- PSNR dan SSIM dihitung di wilayah mask (rata-rata peta SSIM di piksel mask) dan di seluruh citra.
- LPIPS (AlexNet) dihitung pada kotak pembatas mask dan di seluruh citra.
- Waktu proses per citra diukur tanpa waktu memuat model. Perangkat dicatat di `results/ringkasan.md`.
- Seed 0 untuk urutan acak survei.

## Data

`data/raw/` berisi 11 pasang foto iPhone 15 (HEIC, EXIF utuh), dipotret 15 Desember 2026 di Departemen Teknik Informatika ITS.
`NN_scene.heic` adalah foto yang dipakai, `NN_frame.heic` adalah frame pendamping di lokasi yang sama dengan kertas NRP dan tanggal.

| ID | Isi | Kondisi sulit |
|---|---|---|
| 01 | stopkontak di meja berserat kayu | tekstur |
| 02 | tanda jalur evakuasi di batas panel kayu dan biru | struktur |
| 03 | boneka berbulu di meja lab | tekstur |
| 04 | jeruji hitam di atas pot tanaman | struktur, area besar memotong jeruji |
| 05 | piala Juara 1 di depan tanaman dan kusen kaca | tekstur |
| 06 | plakat di meja dan kursi berlubang | tekstur |
| 07 | tanda EXIT di bawah teralis | struktur |
| 08 | APAR dan poster di dinding biru | struktur |
| 09 | kotak P3K di dinding | struktur |
| 10 | stiker peringatan di dinding kayu | tekstur |
| 11 | access point dan kabel di dinding | struktur |

`data/ext/` berisi citra eksternal (`ext_`, dari `skimage.data`) yang hanya dipakai untuk menguji kode.

**Izin foto.** Tidak ada orang yang dapat dikenali di foto yang dipakai. Satu foto berisi poster dengan wajah orang dikeluarkan dari dataset.

**Lokasi.** EXIF berisi koordinat GPS kampus ITS dan sengaja tidak dihapus sesuai ketentuan EXIF utuh.

## Survei subyektif

`run_all.py` membuat `survey/NN.png` (masukan, tiga hasil dengan urutan acak berlabel Gambar A/B/C, acuan, dan zoom) dan `survey/kunci.csv`. Panel disebar lewat Google Form. Jawaban dari 5 responden atau lebih dicatat di `survey/suara.csv`:

```
id,responden,huruf
01,R1,B
```

Sel survei di `eksperimen.ipynb` (atau `run_all.py`) menghitung suara per metode ke `results/survei.csv`. Hasil: 8 responden, 88 suara, LaMa 68, Patch-SSD 15, Telea 5. Nama responden diganti R1–R8, dan satu respons dengan nama tidak wajar dibuang.

## Isi repo

| File | Fungsi |
|---|---|
| `inpaint.py` | Tiga metode dan CLI demo |
| `metrics.py` | PSNR, SSIM, LPIPS (mask dan seluruh citra) |
| `run_all.py` | Reproduksi semua tabel dan gambar |
| `download_weights.py` | Unduh bobot Big-LaMa |
| `eda.ipynb`, `eda/` | EDA data pribadi: EXIF, frame NRP, pencahayaan, tekstur/struktur, isi di bawah mask |
| `eksperimen.ipynb` | Analisis hasil: tabel, grid, ablation, hipotesis vs hasil, 3 kasus gagal, survei |
| `demo.ipynb` | Live demo: citra dan mask baru, sapuan parameter |
| `fig/gagal/` | Gambar dan zoom tiga kasus gagal |
| `HIPOTESIS.md`, `LOGBOOK.md`, `AI_DECLARATION.md` | Bukti proses |
