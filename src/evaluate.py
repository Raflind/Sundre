import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def compute_metrics(orig, recon):
    orig_f = orig.astype(np.float64)
    recon_f = recon.astype(np.float64)
    abs_diff = np.abs(orig_f - recon_f)

    exact_match = np.array_equal(orig, recon)
    mse = float(np.mean(abs_diff ** 2))
    max_diff = float(abs_diff.max())
    pct_differing = float(np.mean(np.any(orig != recon, axis=-1))) * 100
    psnr = float("inf") if mse == 0 else peak_signal_noise_ratio(orig, recon, data_range=255)
    ssim = structural_similarity(orig, recon, channel_axis=2, data_range=255)

    per_channel_mse = {
        name: float(np.mean((orig_f[:, :, i] - recon_f[:, :, i]) ** 2))
        for i, name in enumerate(("R", "G", "B"))
    }

    return {
        "exact_match": exact_match, "mse": mse, "psnr": psnr, "ssim": ssim,
        "max_diff": max_diff, "pct_differing": pct_differing,
        "per_channel_mse": per_channel_mse, "abs_diff": abs_diff,
    }


def build_report(original_path, reconstructed_path, output_path, diff_amplify=20):
    orig = load_rgb(original_path)
    recon = load_rgb(reconstructed_path)

    if orig.shape != recon.shape:
        raise ValueError(f"Shape mismatch: original {orig.shape} vs reconstructed {recon.shape}")

    m = compute_metrics(orig, recon)
    diff_vis = np.clip(m["abs_diff"].max(axis=-1) * diff_amplify, 0, 255)

    fig = plt.figure(figsize=(15, 9))
    gs = GridSpec(2, 3, height_ratios=[1.1, 1], hspace=0.35, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(orig)
    ax1.set_title("Original", fontsize=12, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(recon)
    ax2.set_title("Reconstructed", fontsize=12, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    im = ax3.imshow(diff_vis, cmap="inferno", vmin=0, vmax=255)
    ax3.set_title(f"Abs Diff (x{diff_amplify} amplified)", fontsize=12, fontweight="bold")
    ax3.axis("off")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Error magnitude", fontsize=9)

    ax4 = fig.add_subplot(gs[1, 0])
    channels = list(m["per_channel_mse"].keys())
    values = list(m["per_channel_mse"].values())
    colors = ["#e74c3c", "#2ecc71", "#3498db"]
    bars = ax4.bar(channels, values, color=colors)
    ax4.set_title("Per-Channel MSE", fontsize=12, fontweight="bold")
    ax4.set_ylabel("MSE")
    max_val = max(values) if max(values) > 0 else 1
    ax4.set_ylim(0, max_val * 1.3)
    for bar, v in zip(bars, values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_val * 0.03,
                  f"{v:.3f}", ha="center", fontsize=9)

    ax5 = fig.add_subplot(gs[1, 1])
    for i, (name, color) in enumerate(zip(("R", "G", "B"), colors)):
        ax5.hist(orig[:, :, i].ravel(), bins=64, range=(0, 255), histtype="step",
                  color=color, linewidth=1.8, label=f"{name} (orig)")
        ax5.hist(recon[:, :, i].ravel(), bins=64, range=(0, 255), histtype="step",
                  color=color, linewidth=1.0, linestyle="--", label=f"{name} (recon)")
    ax5.set_title("Pixel Intensity Histograms", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Intensity")
    ax5.set_ylabel("Count")
    ax5.legend(fontsize=7, ncol=2)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    status_color = "#2ecc71" if m["exact_match"] else "#e74c3c"
    psnr_str = "inf" if m["psnr"] == float("inf") else f"{m['psnr']:.2f} dB"

    lines = [
        ("Exact match", str(m["exact_match"])),
        ("MSE", f"{m['mse']:.6f}"),
        ("PSNR", psnr_str),
        ("SSIM", f"{m['ssim']:.6f}"),
        ("Max pixel diff", f"{m['max_diff']:.0f} / 255"),
        ("% pixels differing", f"{m['pct_differing']:.4f}%"),
    ]
    y = 0.75
    for label, val in lines:
        ax6.text(0.05, y, label + ":", transform=ax6.transAxes, fontsize=10, fontweight="bold")
        ax6.text(0.95, y, val, transform=ax6.transAxes, fontsize=10, ha="right")
        y -= 0.13
    ax6.set_title("Metrics Summary", fontsize=12, fontweight="bold")

    fig.suptitle("Reconstruction Accuracy Report", fontsize=15, fontweight="bold", y=0.99)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path, m

def main():
    parser = argparse.ArgumentParser(description="Generate a visual accuracy report")
    parser.add_argument("original")
    parser.add_argument("reconstructed")
    parser.add_argument("-o", "--output", default="accuracy_report.png")
    parser.add_argument("--diff-amplify", type=float, default=20,
                        help="Multiplier for the diff heatmap visibility (default 20)")
    args = parser.parse_args()

    out_path, m = build_report(args.original, args.reconstructed, args.output, args.diff_amplify)
    print(f"Report saved to: {out_path}")
    print(f"Exact match: {m['exact_match']}  |  MSE: {m['mse']:.6f}  |  SSIM: {m['ssim']:.6f}")

if __name__ == "__main__":
    main()