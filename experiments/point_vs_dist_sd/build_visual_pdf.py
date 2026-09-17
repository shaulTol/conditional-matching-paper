"""build_visual_pdf.py — visual report over both scenarios.

Pages per scenario: (1) setup provenance, (2) one page per arm showing the final
scribble and what it generates next to the target, (3) the quantitative summary.

Usage: python build_visual_pdf.py --scenarios M2F B --out figures/visual_report.pdf
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.dirname(os.path.abspath(__file__))

ARM_ORDER = ["mmd_witness50", "point_witness50", "point_n1_nobacksel",
             "pgd_eps32", "pgd_eps64", "pgd_eps128",
             "pgd_eps32_witness50", "pgd_eps64_witness50", "pgd_eps128_witness50"]
NICE = {"mmd_witness50": "arm 3 — MMD + witness",
        "point_witness50": "arm 2 — point + witness",
        "point_n1_nobacksel": "arm 2b — point, n_cond=1 (no backsel)",
        "pgd_eps32": "arm 1 — PGD eps 32", "pgd_eps64": "arm 1 — PGD eps 64",
        "pgd_eps128": "arm 1 — PGD eps 128",
        "pgd_eps32_witness50": "arm 1 — PGD eps 32", "pgd_eps64_witness50": "arm 1 — PGD eps 64",
        "pgd_eps128_witness50": "arm 1 — PGD eps 128"}


def load_runs(root, scen):
    base = os.path.join(root, "runs", scen)
    out = {}
    if not os.path.isdir(base):
        return out
    for d in sorted(os.listdir(base)):
        f = os.path.join(base, d, "metrics.json")
        if os.path.exists(f):
            try:
                out[d] = (json.load(open(f)), os.path.join(base, d))
            except Exception as e:
                print(f"  skip {d}: {e}")
    return out


def npy(run_dir, name, take=None):
    """mmap-backed load; `take` copies only the first N rows into RAM.
    The full arrays (100x512x512x3 per run) OOM a login node if read eagerly."""
    p = os.path.join(run_dir, "npy", name + ".npy")
    if not os.path.exists(p):
        return None
    a = np.load(p, mmap_mode="r")
    if take is not None:
        a = np.asarray(a[:take])
    return a


def grid(ax, imgs, n, title, cmap=None):
    """Tile up to n images into one axis."""
    if imgs is None or len(imgs) == 0:
        ax.text(.5, .5, "n/a", ha="center", va="center"); ax.axis("off"); ax.set_title(title, fontsize=8)
        return
    k = min(n, len(imgs))
    cols = int(np.ceil(np.sqrt(k))); rows = int(np.ceil(k / cols))
    h, w = imgs[0].shape[:2]
    canvas = np.ones((rows * h, cols * w, 3), dtype=np.uint8) * 255
    for i in range(k):
        r, c = divmod(i, cols)
        canvas[r*h:(r+1)*h, c*w:(c+1)*w] = imgs[i]
    ax.imshow(canvas); ax.axis("off"); ax.set_title(title, fontsize=8)


def page_setup(pdf, root, scen):
    cdir = os.path.join(root, "cache", scen)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    fig.suptitle(f"Scenario {scen} — setup provenance "
                 f"(what the arms START from vs what they are AIMED at)", fontsize=12)
    import PIL.Image as Image
    def show(ax, fname, title):
        p = os.path.join(cdir, fname)
        if os.path.exists(p):
            ax.imshow(np.array(Image.open(p).convert("RGB")))
            ax.set_title(title, fontsize=9)
        else:
            ax.text(.5, .5, f"{fname}\nmissing", ha="center", va="center", fontsize=8)
            ax.set_title(title, fontsize=9)
        ax.axis("off")
    show(axes[0], "x0.png", "x0 — the arms' STARTING scribble")
    show(axes[1], "y_f.png", "y_f — the target portrait")
    show(axes[2], "x_f.png", "x_f — solution scribble (M2F only)")
    # a few target images
    any_run = None
    for d, (_, rd) in load_runs(root, scen).items():
        t = npy(rd, "targets_cond", take=9)
        if t is not None:
            any_run = t; break
    grid(axes[3], any_run, 9, "target set G (first 9)")
    meta_p = os.path.join(cdir, "setup_meta.json")
    if os.path.exists(meta_p):
        m = json.load(open(meta_p))
        fig.text(.5, .02, json.dumps(m), ha="center", fontsize=7, family="monospace")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_arm(pdf, scen, name, m, rd, ref_mmd, floor):
    fig = plt.figure(figsize=(14, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1])
    mmd = m.get("final_mlgd_f_mmd"); reg = m.get("final_regular_mmd")
    d = m.get("mmd_delta")
    verdict = "BETTER than unguided" if (d or 0) > 0 else "WORSE than unguided"
    fig.suptitle(f"Scenario {scen} — {NICE.get(name, name)}   |   MMD {mmd:.4f} vs unguided "
                 f"{reg:.4f}  (Δ {d:+.4f}, {verdict})", fontsize=12)

    sc_g = npy(rd, "final_scribble_mlgd_f", take=1); sc_u = npy(rd, "final_scribble_regular", take=1)
    ax = fig.add_subplot(gs[0, 0]); grid(ax, sc_u, 1, "unguided final scribble")
    ax = fig.add_subplot(gs[0, 1]); grid(ax, sc_g, 1, "GUIDED final scribble")
    if sc_g is not None and sc_u is not None:
        diff = np.abs(sc_g[0].astype(float) - sc_u[0].astype(float)).mean(-1)
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(diff, cmap="magma"); ax.axis("off")
        ax.set_title(f"|guided − unguided|  (mean {diff.mean():.2f})", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=.046)
    ax = fig.add_subplot(gs[0, 3]); grid(ax, npy(rd, "targets_cond", take=9), 9, "target set G")

    ax = fig.add_subplot(gs[1, 0:2]); grid(ax, npy(rd, "photos_regular", take=16), 16,
                                           "UNGUIDED generations (16)")
    ax = fig.add_subplot(gs[1, 2:4]); grid(ax, npy(rd, "photos_mlgd_f", take=16), 16,
                                           "GUIDED generations (16)")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_summary(pdf, scen, runs, floor):
    names = [n for n in ARM_ORDER if n in runs] + [n for n in runs if n not in ARM_ORDER]
    if not names:
        return
    mmds = [runs[n][0].get("final_mlgd_f_mmd") for n in names]
    refs = [runs[n][0].get("final_regular_mmd") for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    y = np.arange(len(names))
    axes[0].barh(y, mmds, color=["#2b6cb0" if "mmd" in n else "#dd6b20" if "point" in n
                                 else "#718096" for n in names])
    for i, (v, r) in enumerate(zip(mmds, refs)):
        axes[0].plot([r], [i], "k|", markersize=18)
    axes[0].set_yticks(y); axes[0].set_yticklabels([NICE.get(n, n) for n in names], fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlabel("final MMD to target (lower = better)")
    axes[0].set_title(f"Scenario {scen}: bars = arm, ticks = its unguided reference", fontsize=10)
    if floor is not None:
        axes[0].axvline(floor, color="green", ls="--", lw=1.5)
        axes[0].text(floor, -.6, f" oracle floor L(x_f)={floor:.3f}", color="green", fontsize=8)

    # PC1 of the eval embeddings, per arm, against the target
    tgt = None
    for n in names:
        p = os.path.join(runs[n][1], "target_clip_embeddings.pt")
        if os.path.exists(p):
            import torch
            obj = torch.load(p, map_location="cpu")
            if isinstance(obj, dict):
                for k in ("all_clip_embeddings", "embeddings", "target_clip_embeddings"):
                    if k in obj:
                        obj = obj[k]; break
                else:
                    obj = next(v for v in obj.values() if hasattr(v, "numpy"))
            tgt = obj.numpy() if hasattr(obj, "numpy") else np.asarray(obj)
            break
    if tgt is not None:
        mu = tgt.mean(0, keepdims=True)
        U, S, Vt = np.linalg.svd(tgt - mu, full_matrices=False)
        pc1 = Vt[0]
        axes[1].hist((tgt - mu) @ pc1, bins=30, alpha=.45, label="target G", color="green", density=True)
        for n in names[:3]:
            e = npy(runs[n][1], "eval_clip_mlgd_f", take=2000)
            if e is not None:
                axes[1].hist((e - mu) @ pc1, bins=40, histtype="step", lw=1.6,
                             label=NICE.get(n, n), density=True)
        axes[1].set_xlabel("CLIP PC1 (fitted on the target set)")
        axes[1].set_title("Where each arm's samples land on the target's main axis", fontsize=10)
        axes[1].legend(fontsize=7)
    fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=EXP)
    ap.add_argument("--scenarios", nargs="+", default=["M2F", "B"])
    ap.add_argument("--out", default=os.path.join(EXP, "figures", "visual_report.pdf"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with PdfPages(a.out) as pdf:
        for scen in a.scenarios:
            runs = load_runs(a.root, scen)
            print(f"{scen}: {len(runs)} runs -> {sorted(runs)}")
            if not runs:
                continue
            floor = None
            op = os.path.join(a.root, "cache", scen, "oracle.pt")
            if os.path.exists(op):
                import torch
                floor = float(torch.load(op, map_location="cpu")["L_xf"])
            page_setup(pdf, a.root, scen)
            page_summary(pdf, scen, runs, floor)
            for n in ARM_ORDER:
                if n in runs:
                    page_arm(pdf, scen, n, runs[n][0], runs[n][1],
                             runs[n][0].get("final_regular_mmd"), floor)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
