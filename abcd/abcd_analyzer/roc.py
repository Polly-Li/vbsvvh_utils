# well, I can do this for general kinematic variable though

import logging
import sys

logger = logging.getLogger(__name__)


def true_positive_rate(df_sig, name, score_var, nbins=50, xmin=1, xmax=1):
    return positive_rate(df_sig, name, score_var, nbins, xmin, xmax)


def false_positive_rate(df_bkg, name, score_var, nbins=50, xmin=1, xmax=1):
    return positive_rate(df_bkg, name, score_var, nbins, xmin, xmax)


def positive_rate(df, name, score_var, nbins=50, xmin=1, xmax=1):
    # if df is sig, then it is tpr; if bkg then fpr
    def calculate_cut_at(nbins, xmin, xmax):
        return [i * ((xmax - xmin) / nbins) + xmin for i in range(0, nbins + 2, 1)]

    pr_array = []  # to return

    h = df.Histo1D((name, score_var, nbins, xmin, xmax), score_var).GetValue()

    # absorb underflow into first bin
    h.SetBinContent(1, h.GetBinContent(0) + h.GetBinContent(1))
    h.SetBinError(1, (h.GetBinError(0) ** 2 + h.GetBinError(1) ** 2) ** 0.5)

    # absorb overflow into last bin
    last_bin = h.GetNbinsX()
    h.SetBinContent(last_bin, h.GetBinContent(last_bin) + h.GetBinContent(last_bin + 1))
    h.SetBinError(
        last_bin,
        (h.GetBinError(last_bin) ** 2 + h.GetBinError(last_bin + 1) ** 2) ** 0.5,
    )
    h.SetBinContent(last_bin + 1, 0)
    h.SetBinError(last_bin + 1, 0)

    total = h.Integral(0, nbins + 1)  # include under/overflow
    if total <= 0:
        print("no events found?")
        sys.exit(1)

    integral = total
    cuts = calculate_cut_at(nbins, xmin, xmax)

    for i in range(nbins + 1):
        integral -= h.GetBinContent(i)  # events >nbin threshold
        pr = integral / total
        pr_array.append([cuts[i], pr, integral])

    # this gives last bin != 0 if score == 1 event exists
    # so here drops the last bin so the integral combine overflows into the 2nd last bin
    # pr_array[nbins] = [cuts[nbins],0.0,0.0]
    # removed because last bin is set to 0

    return pr_array, h
