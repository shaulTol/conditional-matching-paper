"""build_summary_pdf.py — the 4-page summary of Scenarios M2F and B.

Only the arms at the corrected backbone (Ori's gender config) appear here;
superseded B runs live in visual_report.pdf.
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import PIL.Image as Image

EXP = os.path.dirname(os.path.abspath(__file__))
KEEP = {"M2F": [("mmd_witness50", "arm 3 — MMD + witness"),
                ("point_witness50", "arm 2 — point + witness"),
                ("point_n1_nobacksel", "arm 2b — point, n_cond=1"),
                ("pgd_eps32", "arm 1 — PGD ε=32"),
                ("pgd_eps64", "arm 1 — PGD ε=64"),
                ("pgd_eps128", "arm 1 — PGD ε=128")],
        "B":   [("mmd_witness50", "arm 3 — MMD + witness"),
                ("point_witness50", "arm 2 — point + witness"),
                ("point_n1_nobacksel", "arm 2b — point, n_cond=1"),
                ("pgd_eps32_witness50", "arm 1 — PGD ε=32"),
                ("pgd_eps64_witness50", "arm 1 — PGD ε=64"),
                ("pgd_eps128_witness50", "arm 1 — PGD ε=128")]}
TITLE = {"M2F": "Scenario M2F — male scribble → reachable female target",
         "B":   "Scenario B — male scribble → balanced 50/50 target"}


def load(scen, d):
    f = os.path.join(EXP, "runs", scen, d, "metrics.json")
    return json.load(open(f)) if os.path.exists(f) else None


def npy(scen, d, name, take=None):
    p = os.path.join(EXP, "runs", scen, d, "npy", name + ".npy")
    if not os.path.exists(p):
        return None
    a = np.load(p, mmap_mode="r")
    return np.asarray(a[:take]) if take else a


def imgs_of(scen, d, name, take=16):
    """Images come as npy (MLGD arms) or a directory / single PNG (PGD arm)."""
    a = npy(scen, d, name, take=take)
    if a is not None:
        return a
    rd = os.path.join(EXP, "runs", scen, d)
    sub = os.path.join(rd, name)
    if os.path.isdir(sub):
        fs = sorted(f for f in os.listdir(sub) if f.lower().endswith((".png", ".jpg")))[:take]
        if fs:
            return np.stack([np.array(Image.open(os.path.join(sub, f)).convert("RGB")) for f in fs])
    one = os.path.join(rd, name + ".png")
    if os.path.exists(one):
        return np.array(Image.open(one).convert("RGB"))[None]
    return None


def target_imgs(scen, d, k=9):
    """Target images are stored per GROUP: targets_cond (M2F) or
    targets_man/targets_woman (B). Sample evenly across whatever groups exist."""
    gp = os.path.join(EXP, "cache", scen, "target_groups.json")
    names = []
    if os.path.exists(gp):
        names = [g[0].lower() for g in json.load(open(gp))]
    if not names:
        names = ["cond"]
    per = max(1, k // len(names))
    out = []
    for n in names:
        a = imgs_of(scen, d, "targets_" + n, take=per)
        if a is not None:
            out.append(np.asarray(a))
    return np.concatenate(out, 0) if out else None


def tile(ax, imgs, k, title):
    if imgs is None or len(imgs) == 0:
        ax.text(.5, .5, "n/a", ha="center"); ax.axis("off"); ax.set_title(title, fontsize=8); return
    k = min(k, len(imgs)); cols = int(np.ceil(np.sqrt(k))); rows = int(np.ceil(k/cols))
    h, w = imgs[0].shape[:2]
    c = np.ones((rows*h, cols*w, 3), np.uint8)*255
    for i in range(k):
        r, cc = divmod(i, cols); c[r*h:(r+1)*h, cc*w:(cc+1)*w] = imgs[i]
    ax.imshow(c); ax.axis("off"); ax.set_title(title, fontsize=8)


def floor_of(scen):
    p = os.path.join(EXP, "cache", scen, "oracle.pt")
    if not os.path.exists(p):
        return None
    import torch; return float(torch.load(p, map_location="cpu")["L_xf"])


def page_headline(pdf):
    fig = plt.figure(figsize=(13.5, 7.6))
    fig.suptitle("Point vs distributional targets under a diffusion prior — summary",
                 fontsize=15, y=.97)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=.35, wspace=.22)
    for j, scen in enumerate(["M2F", "B"]):
        ax = fig.add_subplot(gs[0, j])
        names, vals, refs = [], [], []
        for d, lab in KEEP[scen]:
            m = load(scen, d)
            if m:
                names.append(lab); vals.append(m["final_mlgd_f_mmd"]); refs.append(m["final_regular_mmd"])
        y = np.arange(len(names))
        cols = ["#2b6cb0" if "MMD" in n else "#dd6b20" if "point" in n else "#718096" for n in names]
        ax.barh(y, vals, color=cols)
        for i, r in enumerate(refs):
            ax.plot([r], [i], "k|", ms=16)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.5); ax.invert_yaxis()
        ax.set_xlabel("final MMD to target (lower = better)", fontsize=8)
        ax.set_title(TITLE[scen] + "\nbars = arm, | = its unguided reference", fontsize=9)
        fl = floor_of(scen)
        if fl:
            ax.axvline(fl, color="green", ls="--", lw=1.4)
            ax.text(fl, len(names)-.2, f" oracle floor {fl:.3f}", color="green", fontsize=7.5)
    txt = []
    for scen in ["M2F", "B"]:
        mm, pp = load(scen, "mmd_witness50"), load(scen, "point_witness50")
        n1 = load(scen, "point_n1_nobacksel")
        if mm and pp:
            txt.append(f"{scen}:  MMD {mm['final_mlgd_f_mmd']:.4f}   point {pp['final_mlgd_f_mmd']:.4f}   "
                       f"gap {abs(mm['final_mlgd_f_mmd']-pp['final_mlgd_f_mmd']):.4f}   "
                       f"| unguided {mm['final_regular_mmd']:.4f}"
                       + (f"   | n_cond=1 {n1['final_mlgd_f_mmd']:.4f}" if n1 else ""))
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    ax.text(.5, .95, "\n".join(txt), ha="center", va="top", family="monospace", fontsize=9.5)
    ax.text(.5, .52, "Findings\n"
            "1. Guidance works: with 100 conditional samples both losses beat the unguided baseline\n"
            "   (M2F +0.23, B +0.07) and visibly turn a male scribble into one that generates women.\n"
            "2. Point and MMD are TIED in both scenarios (gap 0.006 / 0.002) — the pre-registered\n"
            "   advantage of the distributional target did not appear, including on M2F where the\n"
            "   target is reachable by construction, so B's confound cannot explain it away.\n"
            "3. What matters is the SAMPLE BATCH, not the loss: at n_cond=1 neither objective does\n"
            "   anything (M2F -0.052, B -0.006).\n"
            "4. The diffusion prior does matter: PGD helps only at the smallest eps and degrades\n"
            "   monotonically as the eps-ball grows.\n\n"
            "Caveat: n_cond=1 varies batch size AND back-selection together, so finding 3 is not a\n"
            "clean isolation of the batch. B's target is additionally near-unreachable (its PC1\n"
            "spread comes from two generating prompts, while guidance/eval use one neutral prompt).",
            ha="center", va="top", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_visual(pdf, scen):
    """Row 1: setup. Row 2: generations per arm. Row 3: the final scribble each
    arm optimised x into. All four arms, PGD at its best eps (32)."""
    arms = [KEEP[scen][0], KEEP[scen][1], KEEP[scen][2], KEEP[scen][3]]
    n = len(arms)
    fig = plt.figure(figsize=(16.5, 10.6))
    fig.suptitle(TITLE[scen] + " — what the arms actually produce", fontsize=13)
    gs = fig.add_gridspec(3, n, hspace=.18, wspace=.06, height_ratios=[1, 1, .72])
    cdir = os.path.join(EXP, "cache", scen)

    ax = fig.add_subplot(gs[0, 0])
    p = os.path.join(cdir, "x0.png")
    if os.path.exists(p):
        ax.imshow(np.array(Image.open(p).convert("RGB")))
    ax.axis("off"); ax.set_title("x0 — starting scribble (male)", fontsize=8)

    gp = os.path.join(cdir, "target_groups.json")
    ng = len(json.load(open(gp))) if os.path.exists(gp) else 1
    ax = fig.add_subplot(gs[0, 1])
    tile(ax, target_imgs(scen, arms[0][0], 9), 9,
         f"target set G ({ng} group{'s' if ng > 1 else ''})")

    ax = fig.add_subplot(gs[0, 2])
    tile(ax, imgs_of(scen, arms[0][0], "photos_regular", 16), 16, "UNGUIDED generations")

    ax = fig.add_subplot(gs[0, 3]); ax.axis("off")
    fl = floor_of(scen)
    ax.text(.02, .95, "arms below, left to right:\n"
            "  arm 3  MMD + witness\n  arm 2  point + witness\n"
            "  arm 2b point, n_cond=1\n  arm 1  PGD (eps 32, its best)\n\n"
            + (f"oracle floor L(x_f) = {fl:.3f}\n" if fl else "")
            + "row 2 = 16 generations\nrow 3 = the optimised scribble",
            va="top", fontsize=8, family="monospace")

    for i, (d, lab) in enumerate(arms):
        m = load(scen, d)
        ax = fig.add_subplot(gs[1, i])
        tile(ax, imgs_of(scen, d, "photos_mlgd_f", 16), 16,
             f"{lab}\nMMD {m['final_mlgd_f_mmd']:.4f}" if m else lab)

    for i, (d, lab) in enumerate(arms):
        ax = fig.add_subplot(gs[2, i])
        sc = imgs_of(scen, d, "final_scribble_mlgd_f", take=1)
        su = imgs_of(scen, d, "final_scribble_regular", take=1)
        if sc is None:
            ax.text(.5, .5, "no scribble saved", ha="center", va="center", fontsize=7)
            ax.axis("off"); ax.set_title(f"final scribble — {lab}", fontsize=8); continue
        if su is not None:
            dif = np.abs(np.asarray(sc[0], float) - np.asarray(su[0], float)).mean()
            t = f"final scribble — {lab}\n(mean |Δ| vs unguided = {dif:.2f}/255)"
        else:
            t = f"final scribble — {lab}"
        tile(ax, sc, 1, t)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_pc1(pdf):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    for ax, scen in zip(axes, ["M2F", "B"]):
        p = os.path.join(EXP, "cache", scen, "targets_clip.pt")
        if not os.path.exists(p):
            ax.axis("off"); continue
        import torch
        tgt = torch.load(p, map_location="cpu")["all_clip_embeddings"].numpy()
        mu = tgt.mean(0, keepdims=True)
        pc1 = np.linalg.svd(tgt-mu, full_matrices=False)[2][0]
        ax.hist((tgt-mu) @ pc1, bins=25, alpha=.4, color="green", density=True, label="target G")
        for d, lab in KEEP[scen][:3]:
            e = npy(scen, d, "eval_clip_mlgd_f")
            if e is not None:
                ax.hist((np.asarray(e)-mu) @ pc1, bins=40, histtype="step", lw=1.6,
                        density=True, label=lab)
        e = npy(scen, KEEP[scen][0][0], "eval_clip_regular")
        if e is not None:
            ax.hist((np.asarray(e)-mu) @ pc1, bins=40, histtype="step", lw=1.4, ls=":",
                    color="black", density=True, label="unguided")
        ax.set_title(TITLE[scen], fontsize=9); ax.set_xlabel("CLIP PC1 (fitted on target)", fontsize=8)
        ax.legend(fontsize=6.5)
    fig.suptitle("Where each arm's 2000 eval samples land on the target's main axis", fontsize=12)
    fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    out = os.path.join(EXP, "figures", "summary_report.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with PdfPages(out) as pdf:
        page_headline(pdf)
        page_visual(pdf, "M2F")
        page_visual(pdf, "B")
        page_pc1(pdf)
    print("wrote", out)
