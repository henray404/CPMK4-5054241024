# Logbook

| Tanggal | Yang dicoba | Hasil singkat | Keputusan berikutnya |
|---|---|---|---|
| 2026-12-15 | Hitung penugasan NRP 5054241024 | D1=4 Track I, D2=2 patch-based sendiri, D3=0 mask persegi 10/25/40% | Siapkan data dan kode |
| 2026-12-15 | Potret 12 pasang foto + frame NRP di Teknik Informatika ITS (iPhone 15, HEIC) | Kiriman pertama lewat WhatsApp kehilangan EXIF, jadi file asli diambil ulang dari HP. EXIF utuh | Foto poster dengan wajah orang dibuang, sisa 11 pasang |
| 2026-12-15 | Implementasi Telea, LaMa, dan patch-SSD, diuji hanya di citra `ext_` | Patch-SSD awalnya ±50 s per citra 512 px dengan mask 40%. Profiling menunjukkan `matchTemplate` di seluruh citra jadi bottleneck | Jendela pencarian radius 64 yang digandakan bila kosong, sekarang ±12 s |
| 2026-12-15 | Uji `run_all.py` end-to-end di 2 citra `ext_` | Grid, ablation, survei, dan ringkasan terbentuk | Tulis dan commit HIPOTESIS.md sebelum menjalankan di data/raw/ |
| 2026-12-15 | EDA data pribadi (`eda.ipynb`) | 11 pasang lengkap, selisih foto-frame maks 10 s dan 9.6 m. Entropi foto tekstur 4.05 vs struktur 3.16. Mask 40% paling banyak memotong garis di foto 07, 05, 04 | Pakai temuan ini untuk mempertajam HIPOTESIS.md |
| 2026-12-16 | Jalankan di PC lab | `dnp` dan `dnp2` tidak terjangkau, baik dari WiFi ITS maupun VPN. Traceroute putus setelah 10.0.1.90 | Pindah ke laptop ROG (RTX 5050, WSL) lewat Tailscale |
| 2026-12-16 | Uji `run_all.py` di ROG dengan citra `ext_` | Jalan di GPU. Waktu LaMa di citra pertama tiap ukuran melonjak (1,8–2,4 s vs 0,1–0,3 s) karena profiling TorchScript dan setelan kernel CUDA | Tambah 2× warmup per ukuran citra sebelum waktu diukur |
| 2026-12-16 | Eksperimen penuh `run_all.py` di ROG pada 11 foto, setelah HIPOTESIS.md di-commit | LPIPS mask LaMa 0.38–0.45, Patch-SSD 0.55–0.59, Telea 0.70–0.71. Ukuran patch 5–17 hampir tidak mengubah kualitas, waktu turun 6.6 s ke 0.8 s | Bandingkan dengan hipotesis, pilih kasus gagal |
| 2026-12-21 | Pilih 3 kasus gagal dari LPIPS terburuk, cek visual grid, buat zoom di `fig/gagal/` | Telea 04 40% blur dan color bleeding; Patch-SSD 08 10% patch berulang; LaMa 11 40% access point hilang karena tak bisa ditebak dari konteks | Tulis analisis kasus gagal, lanjut survei |
| 2026-12-22 | Rekap survei Google Form dari tampilan respons per orang | 9 respons, 1 dibuang karena nama tidak wajar. 8 responden, 88 suara: LaMa 68, Patch-SSD 15, Telea 5. Patch-SSD hanya menang di foto 03, foto 02 seri LaMa-Telea | H5 terbukti, perbarui analisis dan slide 10 |
| 2026-12-22 | Analisis lanjutan H1, H3, H4 dari keluaran yang ada | Telea tidak jenuh (isian satu warna 0.87–0.90), selisih LPIPS seluruh citra membesar. Tepi di mask memperbesar keunggulan Patch-SSD (ρ = −0.38). Ukuran patch terbaik berbeda per foto | Koreksi analisis hipotesis dan slide 10 |
