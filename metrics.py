"""PSNR, SSIM, LPIPS di wilayah mask dan seluruh citra. Acuan = foto asli sebelum dimask."""
import numpy as np
from skimage.metrics import structural_similarity

_LPIPS = {}


def _lpips(a, b):
    """LPIPS (AlexNet), masukan RGB uint8. Makin kecil makin mirip secara persepsi."""
    import lpips
    import torch
    if "net" not in _LPIPS:
        _LPIPS["net"] = lpips.LPIPS(net="alex", verbose=False).eval()
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.inference_mode():
        return float(_LPIPS["net"](t(a), t(b)))


def psnr(gt, out, sel=None):
    d = gt.astype(np.float64) - out.astype(np.float64)
    mse = np.mean(d[sel] ** 2) if sel is not None else np.mean(d ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def mask_box(mask, min_side=64):
    """Kotak pembatas mask, diperlebar minimal min_side px agar AlexNet LPIPS punya konteks."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if y1 - y0 < min_side:
        c = (y0 + y1) // 2
        y0, y1 = max(0, c - min_side // 2), min(h, c + min_side // 2)
    if x1 - x0 < min_side:
        c = (x0 + x1) // 2
        x0, x1 = max(0, c - min_side // 2), min(w, c + min_side // 2)
    return y0, y1, x0, x1


def evaluate(gt, out, mask):
    sel = mask > 0
    ssim_full, ssim_map = structural_similarity(gt, out, channel_axis=2, data_range=255, full=True)
    y0, y1, x0, x1 = mask_box(sel)
    return {
        "psnr_mask": psnr(gt, out, sel),
        "psnr_full": psnr(gt, out),
        "ssim_mask": float(ssim_map[sel].mean()),
        "ssim_full": float(ssim_full),
        "lpips_mask": _lpips(gt[y0:y1, x0:x1], out[y0:y1, x0:x1]),
        "lpips_full": _lpips(gt, out),
    }


if __name__ == "__main__":
    # cek cepat: citra identik -> psnr inf, ssim 1, lpips 0
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    m = np.zeros((96, 128), np.uint8)
    m[30:60, 40:90] = 255
    s = evaluate(g, g.copy(), m)
    assert s["psnr_mask"] == float("inf") and abs(s["ssim_mask"] - 1) < 1e-6 and s["lpips_full"] < 1e-6, s
    noisy = np.clip(g.astype(int) + 10 * (m[..., None] > 0), 0, 255).astype(np.uint8)
    s = evaluate(g, noisy, m)
    assert s["psnr_full"] > s["psnr_mask"], s  # galat hanya di mask -> psnr seluruh citra lebih tinggi
    print("metrics ok", {k: round(v, 3) for k, v in s.items()})
