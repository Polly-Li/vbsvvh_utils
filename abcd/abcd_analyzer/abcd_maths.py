# abcd/abcd_analyzer/abcd_maths.py

import logging
import math
from array import array

import numpy as np
import ROOT

logger = logging.getLogger(__name__)


def rebin_ABCD(hist2D, nbinx, nbiny):
    """
    Rebin a 2D histogram into 2x2 regions (A, B, C, D) based on bin cuts.
    """

    # --- Safety checks ---
    nx = hist2D.GetNbinsX()
    ny = hist2D.GetNbinsY()

    # if not (2 <= nbinx <= nx - 1):
    #     raise ValueError(f"nbinx={nbinx} invalid, must be in [1, {nx-1}]")
    # if not (2 <= nbiny <= ny - 1):
    #     raise ValueError(f"nbiny={nbiny} invalid, must be in [1, {ny-1}]")

    # --- Get axis info ---
    xaxis = hist2D.GetXaxis()
    yaxis = hist2D.GetYaxis()

    x_low = xaxis.GetXmin()
    x_up = xaxis.GetXmax()
    y_low = yaxis.GetXmin()
    y_up = yaxis.GetXmax()

    x_cut = xaxis.GetBinLowEdge(nbinx)
    y_cut = yaxis.GetBinLowEdge(nbiny)

    # --- Define new bin edges ---
    xbins = array("d", [x_low, x_cut, x_up])
    ybins = array("d", [y_low, y_cut, y_up])

    # --- Create new histogram ---
    hname = hist2D.GetName() + f"_rebin_ABCD_{nbinx}_{nbiny}"
    htitle = hist2D.GetTitle() + f" (rebin @ x={nbinx}, y={nbiny})"
    h2_new = ROOT.TH2F(hname, htitle, 2, xbins, 2, ybins)
    h2_new.Sumw2()  # ensure error storage

    # --- Accumulate contents and errors ---
    for ix in range(1, nx + 1):
        xcenter = xaxis.GetBinCenter(ix)
        ix_new = 1 if xcenter < x_cut else 2

        for iy in range(1, ny + 1):
            ycenter = yaxis.GetBinCenter(iy)
            iy_new = 1 if ycenter < y_cut else 2

            val = hist2D.GetBinContent(ix, iy)
            err = hist2D.GetBinError(ix, iy)

            old_val = h2_new.GetBinContent(ix_new, iy_new)
            old_err = h2_new.GetBinError(ix_new, iy_new)

            h2_new.SetBinContent(ix_new, iy_new, old_val + val)
            h2_new.SetBinError(ix_new, iy_new, math.sqrt(old_err**2 + err**2))

    return h2_new


def get_ABCD(hist_ABCD):
    ABCD = [
        hist_ABCD.GetBinContent(1, 1),
        hist_ABCD.GetBinContent(1, 2),
        hist_ABCD.GetBinContent(2, 1),
        hist_ABCD.GetBinContent(2, 2),
    ]
    errors = [
        hist_ABCD.GetBinError(1, 1),
        hist_ABCD.GetBinError(1, 2),
        hist_ABCD.GetBinError(2, 1),
        hist_ABCD.GetBinError(2, 2),
    ]
    return ABCD, errors


def fitting_ABCD(ABCD, error_map):
    if ABCD[0] == 0:
        return np.nan, np.nan

    pred = ABCD[1] * ABCD[2] / ABCD[0]
    variance = sum(
        (error_map[i] / ABCD[i]) ** 2 if ABCD[i] != 0 else 0 for i in [0, 1, 2]
    )
    return pred, pred * math.sqrt(variance)


def get_cutmap(nbin1, min1, max1, nbin2, min2, max2):
    cut_map = np.zeros((nbin1, nbin2, 2))
    for ix in range(nbin1):
        for iy in range(nbin2):
            cut_map[ix, iy] = [
                min1 + ix * (max1 - min1) / nbin1,
                min2 + iy * (max2 - min2) / nbin2,
            ]
    return cut_map
