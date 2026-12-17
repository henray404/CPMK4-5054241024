"""Reproduksi semua tabel dan gambar dari data/raw/.

    python run_all.py                 # semua langkah
    python run_all.py --skip-ablation # tanpa ablation (lebih cepat)

Keluaran:
    results/metrik.csv      metrik per foto x rasio mask x metode
    results/ringkasan.csv   rata-rata per metode x rasio mask (+ ringkasan.md)
    results/ablation.csv    patch-based dengan ukuran patch 5/7/9/13/17 (mask 25%)
    results/survei.csv      rekap suara responden (jika survey/suara.csv ada)
    fig/kolase.png          10+ foto dan frame NRP
    fig/grid/*.png          masukan | Telea | LaMa | patch | acuan, + zoom
    fig/metrik_vs_rasio.png grafik metrik terhadap rasio mask
    fig/gagal/*.png         tiga kasus gagal + zoom dan peta galat
    fig/ablation.png        grafik ablation
    eda/*.png               gambar EDA dari eda.ipynb (hanya dengan --data dan --out bawaan)
    survey/*.png, kunci.csv panel survei dengan urutan acak
"""
import argparse
import csv
import json
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inpaint import METHODS, device_name, load_image, rect_mask, run, save  # noqa: E402
from metrics import evaluate, mask_box  # noqa: E402

SEED = 0
RATIOS = (0.10, 0.25, 0.40)
PATCH_SIZES = (5, 7, 9, 13, 17)
METRIC_KEYS = ("psnr_mask", "psnr_full", "ssim_mask", "ssim_full", "lpips_mask", "lpips_full")
FAIL_CASES = (("04", 0.40, "telea"), ("08", 0.10, "patch"), ("11", 0.40, "lama"))  # dipilih dari LPIPS terburuk
LABEL = {"telea": "Telea", "lama": "LaMa", "patch": "Patch-SSD"}


def find(raw, sid, kind):
    hits = sorted(raw.glob(f"{sid}_{kind}.*"))
    if not hits:
        raise FileNotFoundError(f"{raw}/{sid}_{kind}.*")
    return hits[0]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def masked_view(img, mask):
    return np.where((mask > 0)[..., None], 255, img).astype(np.uint8)


def grid(path, title, panels, mask):
    """Baris atas: citra penuh. Baris bawah: zoom ke batas mask."""
    y0, y1, x0, x1 = mask_box(mask > 0)
    h, w = mask.shape
    my, mx = (y1 - y0) // 4, (x1 - x0) // 4
    y0, y1, x0, x1 = max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)
    fig, ax = plt.subplots(2, len(panels), figsize=(3 * len(panels), 6.5))
    for j, (name, im) in enumerate(panels):
        ax[0, j].imshow(im)
        ax[0, j].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1))
        ax[1, j].imshow(im[y0:y1, x0:x1])
        ax[0, j].set_title(name)
        for a in ax[:, j]:
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def collage(raw, scenes, path):
    thumbs = []
    for s in scenes:
        pair = [cv2.resize(load_image(find(raw, s["id"], k), 0), (180, 320)) for k in ("scene", "frame")]
        thumbs.append(np.hstack(pair))
    cols = 4
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    save(path, np.vstack(rows))


def ratio_plot(path, rows):
    """Rata-rata dan simpangan baku tiap metrik terhadap rasio mask."""
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    for a, (k, t) in zip(ax, [("psnr_mask", "PSNR mask (dB) ↑"), ("ssim_mask", "SSIM mask ↑"),
                              ("lpips_mask", "LPIPS mask ↓"), ("detik", "waktu (s, log) ↓")]):
        for m, g in df.groupby("metode"):
            s = g.groupby("rasio")[k]
            a.errorbar(s.mean().index * 100, s.mean(), yerr=s.std(), marker="o", capsize=3, label=LABEL[m])
        a.set_title(t)
        a.set_xlabel("rasio mask (%)")
        a.set_xticks([int(r * 100) for r in RATIOS])
        a.grid(alpha=0.3)
    ax[3].set_yscale("log")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fail_case(path, title, name, gt, y, mask):
    """Hasil penuh, zoom hasil, zoom acuan, dan peta galat di kotak mask."""
    y0, y1, x0, x1 = mask_box(mask > 0)
    err = np.abs(gt.astype(int) - y.astype(int)).mean(2)
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.5))
    for a, (im, t) in zip(ax, [(y, f"{name} (penuh)"), (y[y0:y1, x0:x1], "zoom hasil"),
                               (gt[y0:y1, x0:x1], "zoom acuan"), (err[y0:y1, x0:x1], "|galat| rata-rata kanal")]):
        a.imshow(im, cmap="inferno" if im.ndim == 2 else None)
        a.set_title(t)
        a.axis("off")
    ax[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow"))
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_notebook(path):
    """Jalankan semua sel kode notebook tanpa Jupyter."""
    ns = {}
    for c in json.loads(Path(path).read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code":
            exec("".join(c["source"]), ns)
    plt.close("all")


def summarize(rows, keys, group):
    out = []
    for g in sorted({tuple(r[k] for k in group) for r in rows}):
        sel = [r for r in rows if tuple(r[k] for k in group) == g]
        d = dict(zip(group, g))
        d["n"] = len(sel)
        for k in keys:
            v = np.array([float(r[k]) for r in sel])
            d[k] = round(float(v.mean()), 4)
            d[k + "_std"] = round(float(v.std()), 4)
        out.append(d)
    return out


def to_markdown(rows, keys):
    head = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
    return head + "".join("| " + " | ".join(str(r[k]) for k in keys) + " |\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder berisi raw/ dan scenes.csv")
    ap.add_argument("--out", default=".", help="root keluaran (results/, fig/, survey/)")
    ap.add_argument("--skip-ablation", action="store_true")
    a = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    import torch
    torch.manual_seed(SEED)

    data, root = Path(a.data), Path(a.out)
    raw = data / "raw"
    res, fig, outs = root / "results", root / "fig", root / "results" / "outputs"
    scenes = list(csv.DictReader(open(data / "scenes.csv")))
    dev = device_name()
    print(f"{len(scenes)} foto, perangkat: {dev}")

    collage(raw, scenes, fig / "kolase.png")

    # ---- eksperimen utama: 3 metode x 3 rasio mask persegi
    rows = []
    for s in scenes:
        img = load_image(find(raw, s["id"], "scene"))
        save(outs / f"{s['id']}_acuan.png", img)
        for ratio in RATIOS:
            mask = rect_mask(img.shape, ratio, float(s["cx"]), float(s["cy"]))
            tag = f"{s['id']}_{int(ratio * 100)}"
            cv2.imwrite(str(outs / f"{tag}_mask.png"), mask)
            panels = [("Masukan", masked_view(img, mask))]
            for m in METHODS:
                y, dt = run(m, img, mask)
                save(outs / f"{tag}_{m}.png", y)
                met = evaluate(img, y, mask)
                rows.append({"id": s["id"], "kondisi": s["kondisi"], "rasio": ratio, "metode": m,
                             **{k: round(v, 4) for k, v in met.items()}, "detik": round(dt, 3),
                             "perangkat": dev})
                panels.append((LABEL[m], y))
                if (s["id"], ratio, m) in FAIL_CASES:
                    fail_case(fig / "gagal" / f"{tag}_{m}.png",
                              f"kasus gagal: foto {s['id']}, mask {int(ratio * 100)}%, {LABEL[m]}", LABEL[m], img, y, mask)
                print(f"{tag} {m:5s} psnr_mask={met['psnr_mask']:.2f} lpips_mask={met['lpips_mask']:.3f} {dt:.2f}s")
            panels.append(("Acuan", img))
            grid(fig / "grid" / f"{tag}.png", f"{s['id']} {s['deskripsi']} (mask {int(ratio * 100)}%)", panels, mask)

    write_csv(res / "metrik.csv", rows)
    ratio_plot(fig / "metrik_vs_rasio.png", rows)
    summ = summarize(rows, METRIC_KEYS + ("detik",), ("metode", "rasio"))
    write_csv(res / "ringkasan.csv", summ)
    write_csv(res / "ringkasan_kondisi.csv", summarize(rows, METRIC_KEYS, ("metode", "kondisi")))
    (res / "ringkasan.md").write_text(
        f"Perangkat: {dev}\n\n" + to_markdown(summ, ["metode", "rasio", "n"] + list(METRIC_KEYS) + ["detik"]))
    print(to_markdown(summ, ["metode", "rasio", "psnr_mask", "ssim_mask", "lpips_mask", "detik"]))

    # ---- survei subyektif: urutan metode diacak per foto (seed tetap)
    survey = root / "survey"
    key = []
    for s in scenes:
        order = random.sample(METHODS, len(METHODS))
        tag = f"{s['id']}_25"
        rgb = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        img, mask = rgb(outs / f"{s['id']}_acuan.png"), cv2.imread(str(outs / f"{tag}_mask.png"), cv2.IMREAD_GRAYSCALE)
        panels = ([("Masukan", masked_view(img, mask))]
                  + [(f"Gambar {'ABC'[j]}", rgb(outs / f"{tag}_{m}.png")) for j, m in enumerate(order)]
                  + [("Acuan", img)])
        grid(survey / f"{s['id']}.png", f"ID {tag}: pilih hasil yang paling realistis", panels, mask)
        key += [{"id": s["id"], "huruf": "ABC"[j], "metode": m} for j, m in enumerate(order)]
    write_csv(survey / "kunci.csv", key)
    votes_path = survey / "suara.csv"  # kolom: id,responden,huruf (diisi manual)
    if votes_path.exists():
        lut = {(k["id"], k["huruf"]): k["metode"] for k in key}
        votes = list(csv.DictReader(open(votes_path)))
        tally = {m: 0 for m in METHODS}
        for v in votes:
            tally[lut[(v["id"].zfill(2), v["huruf"].strip().upper())]] += 1
        n_resp = len({v["responden"] for v in votes})
        write_csv(res / "survei.csv", [{"metode": m, "suara": c, "responden": n_resp} for m, c in tally.items()])
        print(f"survei: {tally} dari {n_resp} responden")

    # ---- ablation: ukuran patch pada metode patch-based (mask 25%)
    if not a.skip_ablation:
        abl = []
        for s in scenes:
            img = load_image(find(raw, s["id"], "scene"))
            mask = rect_mask(img.shape, 0.25, float(s["cx"]), float(s["cy"]))
            for p in PATCH_SIZES:
                y, dt = run("patch", img, mask, patch=p)
                save(outs / f"{s['id']}_25_patch{p}.png", y)
                met = evaluate(img, y, mask)
                abl.append({"id": s["id"], "patch": p, **{k: round(v, 4) for k, v in met.items()},
                            "detik": round(dt, 3)})
                print(f"ablation {s['id']} patch={p} psnr_mask={met['psnr_mask']:.2f} {dt:.1f}s")
        write_csv(res / "ablation.csv", abl)
        summ_a = summarize(abl, ("psnr_mask", "ssim_mask", "lpips_mask", "detik"), ("patch",))
        write_csv(res / "ablation_ringkasan.csv", summ_a)
        fig_, ax = plt.subplots(1, 4, figsize=(16, 3.6))
        for j, (k, name) in enumerate([("psnr_mask", "PSNR mask (dB) ↑"), ("ssim_mask", "SSIM mask ↑"),
                                       ("lpips_mask", "LPIPS mask ↓"), ("detik", "Waktu (s) ↓")]):
            x = [r["patch"] for r in summ_a]
            ax[j].errorbar(x, [r[k] for r in summ_a], yerr=[r[k + "_std"] for r in summ_a], marker="o", capsize=3)
            ax[j].set_xticks(x)
            ax[j].set_xlabel("ukuran patch (px)")
            ax[j].set_title(name)
            ax[j].grid(alpha=0.3)
        fig_.suptitle(f"Ablation ukuran patch, mask persegi 25%, n={len(scenes)} foto")
        fig_.tight_layout()
        fig_.savefig(fig / "ablation.png", dpi=120)
        plt.close(fig_)

    # ---- gambar EDA; notebook memakai path tetap data/raw dan eda/
    if data == Path("data") and root == Path("."):
        run_notebook("eda.ipynb")

    print("selesai")


if __name__ == "__main__":
    main()
