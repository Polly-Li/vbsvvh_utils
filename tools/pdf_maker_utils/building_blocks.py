import matplotlib.pyplot as plt
from tools.pdf_maker_utils.root_convertor import th1_to_numpy, th2_to_numpy, tgraph_to_numpy
import ROOT
import numpy as np

class Block:
    def render(self, ax):
        raise NotImplementedError

class TextBlock(Block):
    def __init__(self, text, fontsize=12, ha="left"):
        self.text = text
        self.fontsize = fontsize
        self.ha = ha

    def render(self, ax):
        ax.axis("off")
        ax.text(
            0, 1, self.text,
            fontsize=self.fontsize,
            ha=self.ha,
            va="top",
            wrap=True,
            transform=ax.transAxes
        )

class PlotBlock(Block):
    def __init__(self, fig):
        self.fig = fig

    def render(self, ax):
        src_ax = self.fig.axes[0]

        for line in src_ax.lines:
            ax.plot(*line.get_data(), marker='.')

        for im in src_ax.images:
            ax.imshow(im.get_array(), origin="lower", aspect="auto")

        ax.set_xlim(src_ax.get_xlim())
        ax.set_ylim(src_ax.get_ylim())
        ax.set_title(src_ax.get_title())
        ax.set_xlabel(src_ax.get_xlabel())
        ax.set_ylabel(src_ax.get_ylabel())

    @staticmethod
    def from_th1(hist, xlabel="", ylabel="", title=None):
        x, y, e = th1_to_numpy(hist)

        fig, ax = plt.subplots()
        ax.errorbar(x, y, yerr=e, fmt='o')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title or hist.GetTitle())
        ax.grid(True)

        return PlotBlock(fig)

    @staticmethod
    def from_th2(hist, xlabel="", ylabel="", title=None, cmap="viridis"):
        arr = th2_to_numpy(hist)

        fig, ax = plt.subplots()
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title or hist.GetTitle())

        return PlotBlock(fig)

    @staticmethod
    def from_th2(hist, xlabel="", ylabel="", title=None, cmap="viridis", vmin=None, vmax=None):
        """
        Create a PlotBlock from a TH2 histogram.
        
        Parameters
        ----------
        hist : TH2
            ROOT 2D histogram
        xlabel, ylabel : str
            Axis labels
        title : str
            Plot title (defaults to hist title)
        cmap : str
            Matplotlib colormap
        vmin, vmax : float
            Minimum and maximum for the color scale (z-axis)
        """
        arr = th2_to_numpy(hist)

        fig, ax = plt.subplots()
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title or hist.GetTitle())

        return PlotBlock(fig)
    
    @classmethod
    def from_th1_list(cls, hists, labels=None, **kwargs):
        fig, ax = plt.subplots()
        print(hists)
        #for i, h in enumerate(hists):
            #label = labels[i] if labels else None
        for h in hists:
            print(ax)
            print(type(h))
            cls._draw_th1(ax, h)
        ax.legend()
        return cls(fig, **kwargs)

    @classmethod
    def from_tgraph_list(cls, graphs, labels=None, **kwargs):
        fig, ax = plt.subplots()
        for i, g in enumerate(graphs):
            label = labels[i] if labels else None
            cls._draw_tgraph(ax, g)
        ax.legend()
        return cls(fig, **kwargs)


    @staticmethod
    def _draw_th1(ax, h):
        x, y, e = th1_to_numpy(h)
        ax.errorbar(x, y, yerr=e, fmt='o')
        ax.set_title(h.GetTitle())


    @staticmethod
    def _draw_tgraph(ax, g):
        x, y = tgraph_to_numpy(g)
        ax.plot(x, y, marker='.')
        ax.set_title(g.GetTitle())


    @staticmethod
    def create_barchart(**kwargs): # cheating for barchart creation
        return BarChartBlock(**kwargs)
    
class TableBlock(Block):
    def __init__(self, data, col_labels=None, fontsize=12,location ='upper center',align = 'left'):
        """
        data: list of rows or dict {key: value}
        """
        if isinstance(data, dict):
            self.data = [[k, v] for k, v in data.items()]
        else:
            self.data = data

        self.col_labels = col_labels
        self.fontsize = fontsize
        self.loc = location
        self.align = align

    def render(self, ax):
        ax.axis("off")
        table = ax.table(
            cellText=self.data,
            colLabels=self.col_labels,
            loc=self.loc,
        )
        for (row, col), cell in table.get_celld().items():
            cell.get_text().set_ha(self.align)
        table.auto_set_font_size(False)
        table.set_fontsize(self.fontsize)
        table.scale(1, 1.5)

class BarChartBlock(Block):
    def __init__(self, bins, values, errors=None,
                 title=None, x_label=None, y_label=None,
                 color="tab:blue", legend=None,
                 y_min=None, y_max=None, log=False):
        self.bins = bins
        self.values = values
        self.errors = errors
        self.title = title
        self.x_label = x_label
        self.y_label = y_label
        self.color = color
        self.legend = legend
        self.y_min = y_min
        self.y_max = y_max
        self.log = log

    def render(self, ax):

        if self.log:
            ax.set_yscale("log")

        x = np.arange(len(self.bins))

        ax.bar(x, self.values, align="center")

        if self.errors is not None:
            ax.errorbar(
                x, self.values, yerr=self.errors,
                fmt="o", capsize=2, color="black"
            )

        ax.set_xticks(x)
        ax.set_xticklabels(self.bins, rotation=45, ha="right")

        ax.set_title(self.title)
        ax.set_xlabel(self.x_label)
        ax.set_ylabel(self.y_label)

        if self.y_min is not None or self.y_max is not None:
            ax.set_ylim(self.y_min, self.y_max)

        ax.grid(True)