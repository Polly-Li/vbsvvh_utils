
import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

from utils.common_utils import create_folder
from configs.paths import output_dir, setup_ewkpath

setup_ewkpath()

import ewkplt.config.plotting_config as plotting_config  # type: ignore
from ewkplt.plotter_utils.histo_reader.sample_info import ProcessMap  # type: ignore


# -----------------------------------------------------------------------------
# Color maps
# -----------------------------------------------------------------------------
proc_map = ProcessMap.from_csv(plotting_config.PROC_MAP_CSV)
clr_map = proc_map.background_colors
sig_clr = plotting_config.SIG_COLOR
data_clr = plotting_config.DATA_COLOR


# use if vbs_vvh is not available
# clr_map = {
#     'EWK': "#ff8800",
#     'Other': "#ffee00",
#     'QCD': "#a3d42f",
#     'ST': "#00dbbd",
#     'WJets': "#5476a8",
#     'ZJets': "#8C00FF",
#     'ttbar': "#ff82ff",
#     'ttx': "#00db6e",
# }
# sig_clr = "red"
# data_clr = "blue"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def load_json(file_name):
    with open(file_name) as f:
        return json.load(f)


def compute_stack_totals(bkgs, regions):
    """
    Compute total stacked background yield per region.
    Returns array of totals.
    """
    totals = []
    for r in regions:
        total = 0.0
        for proc in clr_map:
            total += bkgs[r].get(proc, [0, 0])[0]
        totals.append(total)
    return np.array(totals)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def draw_barchart(
    sig,
    data,
    bkgs,
    save_name,
    logy=False,
    sig_multiplier=1.0,
    ylow=None,
):
    regions = list(sig.keys())
    bkg_procs = list(clr_map.keys())

    fig, ax = plt.subplots(figsize=(10, 6))

    if logy:
        ax.set_yscale("log")

    x = np.arange(len(regions))
    width = 0.6

    # -------------------------------------------------------------------------
    # Draw bars
    # -------------------------------------------------------------------------
    for i, region in enumerate(regions):
        bottom = 0.0

        for proc in bkg_procs:
            val = bkgs[region].get(proc, [0, 0])[0]
            ax.bar(
                i,
                val,
                bottom=bottom,
                width=width,
                color=clr_map[proc],
                label=proc if i == 0 else "",
            )
            bottom += val

        # Signal (outline only)
        sig_val = sig[region].get("Signal", [0, 0])[0]
        sig_label = f"Signal ×{sig_multiplier:g}" if sig_multiplier != 1 else "Signal"
        ax.bar(
            i,
            sig_val,
            width=width,
            fill=False,
            edgecolor=sig_clr,
            linewidth=2,
            label=sig_label if i == 0 else "",
        )

        # Data (outline, dashed)
        if data is not None:
            data_val = data[region].get("Data", [0, 0])[0]
            ax.bar(
                i,
                data_val,
                width=width,
                fill=False,
                edgecolor=data_clr,
                linestyle="--",
                linewidth=2,
                label="Data" if i == 0 else "",
            )

    # -------------------------------------------------------------------------
    # Axis formatting
    # -------------------------------------------------------------------------
    ax.set_xticks(x)
    ax.set_xticklabels(regions, rotation=30, ha="right")
    ax.set_ylabel("Yield")
    ax.legend()

    # -------------------------------------------------------------------------
    # Y-axis lower bound logic
    # -------------------------------------------------------------------------
    if ylow is not None:
        if logy and ylow <= 0:
            raise ValueError("--ylow must be > 0 when using --logy")
        ax.set_ylim(bottom=ylow)
    elif logy:
        # Auto-protect log scale: find smallest non-zero stack
        stack_totals = compute_stack_totals(bkgs, regions)
        positive = stack_totals[stack_totals > 0]
        if len(positive):
            ax.set_ylim(bottom=positive.min() * 0.5)

    # -------------------------------------------------------------------------
    # Styling
    # -------------------------------------------------------------------------
    ax.tick_params(axis="y", labelsize=15)
    ax.tick_params(axis="x", labelsize=13)
    ax.yaxis.get_offset_text().set_fontsize(14)

    plt.tight_layout()
    plt.savefig(save_name, dpi=150)
    plt.close()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Draw stacked bar chart from yields JSON")
    parser.add_argument("input_json", help="Input yields JSON")
    parser.add_argument("-o", "--output", default=None, help="Output filename")
    parser.add_argument("--outdir", default=None, help="Output directory")
    parser.add_argument("--logy", action="store_true", help="Log y-axis")
    parser.add_argument("--ylow", type=float, default=None, help="Fix y-axis lower bound")
    parser.add_argument("--noall", action="store_true", help="Remove all_events")
    parser.add_argument("--unblind", action="store_true", help="Show data")
    parser.add_argument("-x", "--sig_multiplier", type=float, default=1.0, help="Signal scale")

    args = parser.parse_args()

    data_all = load_json(args.input_json)

    if args.noall and "all_events" in data_all:
        del data_all["all_events"]

    cutflow_name = os.path.basename(os.path.dirname(os.path.dirname(args.input_json)))
    output_name = args.output or f"{cutflow_name}_cutflow.pdf"

    outdir = args.outdir or f"{output_dir}/ewkcoffea/{cutflow_name}/"
    create_folder(outdir)
    outname = os.path.join(outdir, output_name)

    sig = {
        r: {"Signal": np.array(v["Signal"], dtype=float) * args.sig_multiplier}
        for r, v in data_all.items()
    }

    data = (
        {r: {"Data": v["Data"]} for r, v in data_all.items()}
        if args.unblind
        else None
    )

    bkgs = {
        r: {k: v[k] for k in v if k in clr_map}
        for r, v in data_all.items()
    }

    draw_barchart(
        sig,
        data,
        bkgs,
        save_name=outname,
        logy=args.logy,
        sig_multiplier=args.sig_multiplier,
        ylow=args.ylow,
    )

    print(outname)


if __name__ == "__main__":
    main()