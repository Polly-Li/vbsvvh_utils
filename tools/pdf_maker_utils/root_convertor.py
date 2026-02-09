import numpy as np
import ROOT

def th1_to_numpy(hist):
    if not isinstance(hist, ROOT.TH1):
        raise TypeError(f"Expected TH1, got {type(hist)}")

    x, y, e = [], [], []
    for i in range(1, hist.GetNbinsX() + 1):
        x.append(hist.GetBinCenter(i))
        y.append(hist.GetBinContent(i))
        e.append(hist.GetBinError(i))
    return np.array(x), np.array(y), np.array(e)


def th2_to_numpy(hist):
    if not isinstance(hist, ROOT.TH2):
        raise TypeError(f"Expected TH2, got {type(hist)}")

    nx, ny = hist.GetNbinsX(), hist.GetNbinsY()
    arr = np.zeros((ny, nx))

    for ix in range(1, nx + 1):
        for iy in range(1, ny + 1):
            arr[iy - 1, ix - 1] = hist.GetBinContent(ix, iy)

    return arr


def tgraph_to_numpy(graph):
    if not isinstance(graph, ROOT.TGraph):
        raise TypeError(f"Expected TGraph, got {type(graph)}")

    n = graph.GetN()
    x = np.array([graph.GetPointX(i) for i in range(n)])
    y = np.array([graph.GetPointY(i) for i in range(n)])
    return x, y
