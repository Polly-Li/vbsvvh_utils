import ROOT
import numpy as np

class RootLoader:
    def __init__(self, root_path):
        self.file = ROOT.TFile.Open(root_path)
        if not self.file or self.file.IsZombie():
            raise IOError(f"Cannot open {root_path}")

    def get(self, key):
        obj = self.file.Get(key)
        if not obj:
            raise KeyError(f"Object not found: {key}")
        return obj

    def th1_to_numpy(self, hist):
        x, y, e = [], [], []
        for i in range(1, hist.GetNbinsX()+1):
            x.append(hist.GetBinCenter(i))
            y.append(hist.GetBinContent(i))
            e.append(hist.GetBinError(i))
        return np.array(x), np.array(y), np.array(e)

    def th2_to_numpy(self, hist):
        nx, ny = hist.GetNbinsX(), hist.GetNbinsY()
        arr = np.zeros((ny, nx))
        for ix in range(1, nx+1):
            for iy in range(1, ny+1):
                arr[iy-1, ix-1] = hist.GetBinContent(ix, iy)
        return arr

    def tgraph_to_numpy(self, graph):
        n = graph.GetN()
        x = np.zeros(n)
        y = np.zeros(n)
        for i in range(n):
            graph.GetPoint(i, x, y)
        return x, y
