# histogramming helpers for abcd analyzer
import logging
import math
from typing import Optional

import numpy as np
import ROOT

from utils.rdf_hists import book2D, bookHistogram, wrap_overflow2d

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Histogram booking helpers
# --------------------------------------------------
def book_histo1d(
    name: str,
    df,
    var: str,
    nbin: int,
    edges,
    weight: Optional[str],
):
    """
    Book an 1D histogram from arrayed binning
    """
    if weight:
        h = df.Histo1D(
            (name, "", nbin, edges),
            var,
            weight,
        )
    else:
        h = df.Histo1D(
            (name, "", nbin, edges),
            var,
        )
    return h


def book_histo2d(
    name: str,
    df,
    varx: str,
    vary: str,
    nx: int,
    xedges,
    ny: int,
    yedges,
    weight: Optional[str],
):
    """
    Book a 2D histogram from arrayed binning
    """
    if weight:
        h = df.Histo2D(
            (name, "", nx, xedges, ny, yedges),
            varx,
            vary,
            weight,
        )
    else:
        h = df.Histo2D(
            (name, "", nx, xedges, ny, yedges),
            varx,
            vary,
        )

    return h


def create_TH2D_simple(name, title, nbinx, xmin, xmax, nbiny, ymin, ymax):
    h = ROOT.TH2D(name, title, nbinx, xmin, xmax, nbiny, ymin, ymax)
    h.Sumw2()
    return h


def safe_SetBinContent2D(hist, ix, iy, value):
    if math.isfinite(value):
        hist.SetBinContent(int(ix), int(iy), value)
    else:
        hist.SetBinContent(int(ix), int(iy), 0.0)


def convert_hist1D(arr, name, title=None, err=None):
    """
    Convert a 1D numpy array to a ROOT.TH1D histogram.
    """
    if title is None:
        title = name

    nbin = len(arr)
    hist = ROOT.TH1D(name, title, nbin, 0.5, nbin + 0.5)  # bins centered at 1,2,...

    for i, val in enumerate(arr, start=1):
        hist.SetBinContent(i, float(val))
        if err is not None:
            hist.SetBinError(i, float(err[i - 1]))
        else:
            hist.SetBinError(i, 0)

    hist.SetDirectory(0)  # detach from gDirectory
    return hist


def convert_scatter(arr, name, title=None, err=None):
    """
    Convert a 2D numpy array (x,y[,errors]) to a ROOT.TGraphErrors.
    """
    if title is None:
        title = name

    npoints = arr.shape[0]
    x = arr[:, 0].astype(float)
    y = arr[:, 1].astype(float)

    if err is None:
        graph = ROOT.TGraph(npoints, x, y)
    else:
        err = np.asarray(err)
        # if given shape (N,2): use as symmetric x/y error
        if err.shape[1] == 2:
            xerr = err[:, 0].astype(float)
            yerr = err[:, 1].astype(float)
            graph = ROOT.TGraphErrors(npoints, x, y, xerr, yerr)
        else:
            raise ValueError("err should be shape (N, 2): [x_err, y_err].")

    graph.SetName(name)
    graph.SetTitle(title)
    return graph
