""" prototype for getting ABCD 
"""
import ROOT


def print_bin_info(rootfile, sample, region, nx, ny):
    """
    Print bin info for given (nx, ny).

    Parameters
    ----------
    rootfile : str
        Path to ROOT file
    sample : str
        'sig' or 'bkg'
    region : str
        'A', 'B', 'C', or 'D'
    nx, ny : int
        Bin indices (ROOT-style, starting from 1)
    """
    f = ROOT.TFile.Open(rootfile)
    if not f or f.IsZombie():
        raise RuntimeError("Could not open ROOT file")

    d = f.Get(sample)
    if not d:
        raise RuntimeError(f"Directory '{sample}' not found")

    h_val = d.Get(f"{sample}_value_{region}")
    h_err = d.Get(f"{sample}_err_{region}")

    if not h_val or not h_err:
        raise RuntimeError("Histogram not found")

    x_low = h_val.GetXaxis().GetBinLowEdge(nx)
    value = h_val.GetBinContent(nx, ny)
    error = h_err.GetBinContent(nx, ny)

    print(f"x_low      = {x_low}")
    print(f"{sample}_value = {value}")
    print(f"{sample}_err   = {error}")

    f.Close()
