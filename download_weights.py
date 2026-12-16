"""Unduh bobot Big-LaMa (TorchScript) ke weights/big-lama.pt.

Bobot asli: Suvorov dkk., "Resolution-robust Large Mask Inpainting with Fourier
Convolutions" (WACV 2022). File TorchScript dari rilis simple-lama-inpainting.
"""
import urllib.request
from pathlib import Path

URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
SIZE = 205803670
DEST = Path(__file__).parent / "weights" / "big-lama.pt"


def main():
    if DEST.exists() and DEST.stat().st_size == SIZE:
        return DEST
    DEST.parent.mkdir(exist_ok=True)
    tmp = DEST.with_suffix(".part")
    print(f"unduh {URL}")
    urllib.request.urlretrieve(URL, tmp)
    if tmp.stat().st_size != SIZE:
        raise RuntimeError(f"ukuran file {tmp.stat().st_size} != {SIZE}, unduhan rusak")
    tmp.rename(DEST)
    print(f"selesai: {DEST}")
    return DEST


if __name__ == "__main__":
    main()
