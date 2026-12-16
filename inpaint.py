"""Tiga metode inpainting + CLI untuk demo.

Konvensi: citra RGB uint8 (H, W, 3); mask uint8 (H, W), 255 = area hilang.

Contoh demo:
    python inpaint.py --image foto.jpg --mask mask.png
    python inpaint.py --image foto.jpg --mask mask.png --method patch --patch 13
    python inpaint.py --image foto.jpg --rect 0.25 --gt foto.jpg   # mask persegi + metrik
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 512  # sisi terpanjang saat diproses: LaMa (dilatih di crop 256 px) tetap stabil, Patch-SSD tetap beberapa detik


# ---------------------------------------------------------------- I/O

def load_image(path, max_side=MAX_SIDE):
    """Baca JPG/PNG/HEIC, putar sesuai EXIF, kecilkan ke max_side (kelipatan 8)."""
    path = Path(path)
    if path.suffix.lower() in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side:
        s = max_side / max(im.size)
        w, h = (round(im.width * s / 8) * 8, round(im.height * s / 8) * 8)
        im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im)


def load_mask(path, shape):
    """Baca mask, samakan ukuran dengan citra, jadikan biner 0/255."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        if im.has_transparency_data:  # cv2 mengabaikan alpha; bagian transparan dianggap bukan mask
            m = np.minimum(m, np.asarray(im.convert("RGBA").getchannel("A")))
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    m = np.where(m > 127, 255, 0).astype(np.uint8)
    if not m.any() or m.all():
        raise ValueError(f"{path}: mask kosong atau menutup seluruh citra (putih = area hilang)")
    return m


def rect_mask(shape, ratio, cx=0.5, cy=0.5):
    """Mask persegi panjang seluas `ratio` x luas citra, rasio sisi sama dengan citra.

    (cx, cy) = pusat relatif; persegi digeser agar tetap di dalam citra.
    """
    h, w = shape[:2]
    mh, mw = round(h * np.sqrt(ratio)), round(w * np.sqrt(ratio))
    y0 = int(np.clip(round(cy * h - mh / 2), 0, h - mh))
    x0 = int(np.clip(round(cx * w - mw / 2), 0, w - mw))
    m = np.zeros((h, w), np.uint8)
    m[y0:y0 + mh, x0:x0 + mw] = 255
    return m


def save(path, rgb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- metode 1 & 2: klasik OpenCV

def telea(img, mask, radius=3):
    """Fast marching (Telea 2004): isi piksel dari tepi ke dalam, rata-rata berbobot tetangga."""
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)


# ---------------------------------------------------------------- metode 2: LaMa (deep learning)

_LAMA = {}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def lama(img, mask):
    """Big-LaMa: generator dengan Fast Fourier Convolution (receptive field global)."""
    import torch
    if "model" not in _LAMA:
        from download_weights import main as download
        _LAMA["model"] = torch.jit.load(str(download()), map_location=_device()).eval()
    model, dev = _LAMA["model"], _device()
    h, w = mask.shape
    ph, pw = (-h) % 8, (-w) % 8  # LaMa butuh sisi kelipatan 8
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    m = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
    x = torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255).to(dev)
    m = torch.from_numpy((m > 0).astype(np.float32))[None, None].to(dev)
    with torch.inference_mode():
        y = model(x, m)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(y[:h, :w] * 255 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- metode 3: patch-based buatan sendiri

def patch_inpaint(img, mask, patch=9, search=64):
    """Inpainting patch-based: cari patch sumber dengan SSD, isi dari tepi ke dalam.

    patch  : sisi patch (ganjil). Besar = struktur lebih utuh tapi detail kasar.
    search : radius awal jendela pencarian di sekitar target (None = seluruh citra).
             Sumber dekat biasanya lebih mirip dan pencarian jauh lebih cepat.

    Tiap iterasi:
      1. front = piksel hilang yang bertetangga dengan piksel diketahui.
      2. Pilih titik front dengan piksel diketahui terbanyak di patch-nya
         (paling yakin dulu, sehingga pengisian bergerak dari tepi ke dalam).
      3. Cari patch sumber yang seluruhnya diketahui dengan SSD terkecil,
         dihitung hanya pada piksel target yang sudah diketahui.
      4. Salin piksel sumber ke bagian target yang masih hilang.
    """
    if patch % 2 == 0 or patch < 3:
        raise ValueError("patch harus ganjil dan >= 3")
    r = patch // 2
    # padding: tepi citra dianggap tidak diketahui, jadi tidak pernah jadi sumber
    out = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REFLECT).astype(np.float32)
    hole = cv2.copyMakeBorder((mask > 0).astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    known = cv2.copyMakeBorder((mask == 0).astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((patch, patch), np.uint8)
    # pusat sumber sah: seluruh patch-nya diketahui sejak awal (tidak pernah dari hasil isian)
    src_ok = cv2.erode(known, kernel, borderValue=0).astype(bool)
    if not src_ok.any():
        raise ValueError("tidak ada patch sumber utuh; perkecil patch atau mask")
    H, W = hole.shape
    # kerja hanya di kotak pembatas mask (+ margin) supaya tiap iterasi murah
    hy, hx = np.nonzero(hole)
    by0, by1 = max(0, hy.min() - r - 1), min(H, hy.max() + r + 2)
    bx0, bx1 = max(0, hx.min() - r - 1), min(W, hx.max() + r + 2)

    while hole[by0:by1, bx0:bx1].any():
        kb = known[by0:by1, bx0:bx1]
        front = hole[by0:by1, bx0:bx1] & cv2.dilate(kb, np.ones((3, 3), np.uint8))
        conf = cv2.boxFilter(kb.astype(np.float32), -1, (patch, patch), normalize=False)
        ys, xs = np.nonzero(front)
        k = np.argmax(conf[ys, xs])
        y, x = by0 + ys[k], bx0 + xs[k]

        T = out[y - r:y + r + 1, x - r:x + r + 1]
        M = known[y - r:y + r + 1, x - r:x + r + 1]

        # jendela pencarian; jika belum ada sumber utuh di dalamnya, radius digandakan
        s = search or max(H, W)
        while True:
            y0, y1 = max(0, y - s - r), min(H, y + s + r + 1)
            x0, x1 = max(0, x - s - r), min(W, x + s + r + 1)
            ok = src_ok[y0 + r:y1 - r, x0 + r:x1 - r]
            if ok.any() or s >= max(H, W):
                break
            s *= 2

        # SSD bermask: sum(M * (T - S)^2) untuk semua posisi S di jendela
        ssd = cv2.matchTemplate(out[y0:y1, x0:x1], T, cv2.TM_SQDIFF,
                                mask=np.repeat(M[..., None], 3, 2).astype(np.float32))
        ssd[~ok] = np.inf
        iy, ix = np.unravel_index(np.argmin(ssd), ssd.shape)
        sy, sx = y0 + r + iy, x0 + r + ix

        fill = ~M.astype(bool)
        T[fill] = out[sy - r:sy + r + 1, sx - r:sx + r + 1][fill]
        known[y - r:y + r + 1, x - r:x + r + 1] = 1
        hole[y - r:y + r + 1, x - r:x + r + 1] = 0

    return np.clip(out[r:-r, r:-r] + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- satu pintu

METHODS = ("telea", "lama", "patch")


def run(method, img, mask, radius=3, patch=9, search=64):
    """Jalankan metode, kembalikan (hasil komposit, detik).

    Hasil dikompositkan: piksel di luar mask = citra masukan, supaya semua metode
    dinilai hanya dari isian di dalam mask.
    """
    m = (mask > 0)[..., None]
    img = np.where(m, 0, img).astype(np.uint8)  # hapus isi asli di mask agar tidak bocor ke metode
    if method == "lama" and img.shape not in _LAMA.setdefault("warm", set()):
        for _ in range(2):  # warmup per ukuran: muat model, profiling TorchScript (2 panggilan), setel kernel CUDA
            lama(img, mask)
        _LAMA["warm"].add(img.shape)
    t = time.perf_counter()
    if method == "telea":
        y = telea(img, mask, radius)
    elif method == "lama":
        y = lama(img, mask)
    elif method == "patch":
        y = patch_inpaint(img, mask, patch, search)
    else:
        raise ValueError(f"metode tidak dikenal: {method}")
    dt = time.perf_counter() - t
    return np.where(m, y, img), dt


def device_name():
    import platform
    import torch
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU {platform.processor() or platform.machine()}"


def main():
    ap = argparse.ArgumentParser(description="Inpainting: Telea vs LaMa vs patch-based SSD")
    ap.add_argument("--image", required=True, help="citra masukan (jpg/png/heic)")
    ap.add_argument("--mask", help="mask biner, putih = area hilang")
    ap.add_argument("--rect", type=float, help="buat mask persegi dengan rasio luas ini, mis. 0.25")
    ap.add_argument("--method", default="all", choices=("all",) + METHODS)
    ap.add_argument("--radius", type=int, default=3, help="radius Telea")
    ap.add_argument("--patch", type=int, default=9, help="ukuran patch metode patch-based")
    ap.add_argument("--search", type=int, default=64, help="radius awal pencarian patch, 0 = seluruh citra")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE, help="0 = resolusi asli")
    ap.add_argument("--gt", help="citra acuan utuh; jika ada, hitung metrik")
    ap.add_argument("--out", default="out", help="folder keluaran")
    a = ap.parse_args()

    img = load_image(a.image, a.max_side)
    if a.mask:
        mask = load_mask(a.mask, img.shape)
    elif a.rect:
        mask = rect_mask(img.shape, a.rect)
    else:
        ap.error("butuh --mask atau --rect")
    gt = load_image(a.gt, a.max_side) if a.gt else None
    masked = np.where((mask > 0)[..., None], 255, img).astype(np.uint8)

    out = Path(a.out)
    stem = Path(a.image).stem
    save(out / f"{stem}_masukan.png", masked)
    cv2.imwrite(str(out / f"{stem}_mask.png"), mask)
    print(f"citra {img.shape[1]}x{img.shape[0]}, mask {100 * (mask > 0).mean():.1f}%, perangkat {device_name()}")

    for meth in METHODS if a.method == "all" else (a.method,):
        y, dt = run(meth, img, mask, a.radius, a.patch, a.search or None)
        save(out / f"{stem}_{meth}.png", y)
        line = f"{meth:6s} {dt:7.2f} s"
        if gt is not None:
            from metrics import evaluate
            s = evaluate(gt, y, mask)
            line += "  " + "  ".join(f"{k}={v:.4f}" for k, v in s.items())
        print(line)
    print(f"hasil di {out}/")


if __name__ == "__main__":
    main()
