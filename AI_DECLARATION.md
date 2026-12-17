# Deklarasi Penggunaan AI

| Kolom | Isi |
|---|---|
| Alat | Claude lewat Claude Code (Anthropic) |
| Tujuan | Mencari tahu dan menjelaskan cara kerja Telea, LaMa, dan Patch-SSD, membuat EDA serta menjelaskan karakteristik data, serta membuat program inferensi dan skrip bantu |
| Prompt utama | "tolong kamu cari tau terkait ketiga model Telea LaMa Patch-SSD lalu kamu jelaskan ke saya sampai faham. lalu aku mau kamu buatin EDA terkait data yang sudah saya ambil kemudian tolong jelaskan lagi kira kira ciri ciri data ku itu kek gimana" |
| Bagian dari AI | `eda.ipynb`, program inferensi (`inpaint.py`, `demo.ipynb`), `metrics.py`, `run_all.py`, dan `download_weights.py` |
| Yang saya ubah | Pengambilan data foto, penyusunan `README.md`, `HIPOTESIS.md`, dan `LOGBOOK.md`, seluruh analisis hasil (H1–H5), serta interpretasi kasus gagal dikerjakan sendiri; AI hanya digunakan untuk menjelaskan model/ciri data dan membantu pembuatan kode |

## Contoh saran AI yang salah atau kurang tepat

1. **Kebocoran isi asli di bawah mask.** Versi awal `run()` di `inpaint.py` memberikan citra utuh ke metode. Isi asli di bawah mask masih ada, jadi LaMa berpotensi melihat ground truth.
   - Cara mendeteksi: memeriksa cara LaMa menerima masukan (citra dan mask terpisah).
   - Perbaikan: piksel di bawah mask dinolkan sebelum diberikan ke metode mana pun (`inpaint.py`, fungsi `run`).
2. **Patch-SSD terlalu lambat.** Versi awal mencari patch di seluruh citra, ±50 detik per citra.
   - Cara mendeteksi: `cProfile` menunjukkan `cv2.matchTemplate` dipanggil 4225 kali, ±5 ms per panggilan.
   - Perbaikan: jendela pencarian lokal radius 64 yang digandakan bila belum ada patch sumber utuh.
