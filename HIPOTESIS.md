# Hipotesis

Ditulis 2026-12-15, sebelum eksperimen pada data pribadi.

1. **LaMa unggul di LPIPS wilayah mask pada ketiga rasio, dan selisihnya membesar seiring luas mask.** Fast Fourier Convolution memberi receptive field global, jadi LaMa bisa melanjutkan pola dari seluruh citra. Telea hanya merambat dari tepi, jadi area 40% menjadi blur.
2. **Di PSNR wilayah mask, Telea mendekati atau melampaui patch-SSD.** PSNR menghukum galat kuadrat, sehingga hasil rata-rata yang blur dinilai lebih baik daripada patch tajam yang salah tempat.
3. **Patch-SSD mengalahkan Telea secara perseptual di foto bertekstur (01, 03, 05, 06, 10), tetapi gagal di foto struktur (04, 07).** Patch menyalin tekstur asli. Tanpa term struktur seperti pada Criminisi, garis jeruji dan teralis akan terputus atau muncul ghosting.
4. **Ablation: patch lebih besar memperbaiki LPIPS sampai ukuran sekitar 13 px, lalu memburuk.** Patch kecil kehilangan konteks struktur, sedangkan patch besar sulit menemukan sumber yang cocok. Waktu turun kira-kira sebanding 1/p², karena tiap iterasi mengisi lebih banyak piksel.
5. **Responden paling banyak memilih LaMa** sebagai hasil paling realistis, terutama pada mask 25%.
