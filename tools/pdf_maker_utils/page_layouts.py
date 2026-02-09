import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

class Page:
    """
    Runtime page renderer.

    Takes a PageLayout and concrete blocks and renders them.
    """

    def __init__(self, layout, title=None):
        self.layout = layout
        self.title = title
        self._content = {}  # slot_name -> list[Block]
        self.figsize = (10,16)

    def add(self, slot_name, blocks):
        if not isinstance(blocks, list):
            blocks = [blocks]
        self._content[slot_name] = blocks

    def render(self, pdf):
        fig = plt.figure(figsize=self.figsize)

        if self.title:
            fig.suptitle(self.title, fontsize=16)

        gs = self.layout.make_gridspec(fig)

        for slot_name, blocks in self._content.items():
            if slot_name not in self.layout.slots:
                raise KeyError(f"Unknown slot: {slot_name}")

            row, col = self.layout.slots[slot_name]
            ax = fig.add_subplot(gs[row, col])

            for block in blocks:
                block.render(ax)

        pdf.savefig(fig)
        plt.close(fig)

class PageSpec:
    """
    Declarative page specification.

    Parameters
    ----------
    rows : list[Row]
    ncols : int
    title : str or None
    """

    def __init__(self, rows, ncols, title=None):
        self.rows = rows
        self.ncols = ncols
        self.title = title


class PageLayout:
    """
    Concrete layout derived from PageSpec.

    Contains GridSpec configuration and slot mapping.
    """

    def __init__(self, nrows, ncols, slots,
                 height_ratios=None, width_ratios=None):
        self.nrows = nrows
        self.ncols = ncols
        self.slots = slots
        self.height_ratios = height_ratios
        self.width_ratios = width_ratios

    def make_gridspec(self, fig):
        return GridSpec(
            self.nrows,
            self.ncols,
            figure=fig,
            height_ratios=self.height_ratios,
            width_ratios=self.width_ratios,
        )

    
class Cell:
    """
    cell(column unit) inside a row (declarative).

    Parameters
    ----------
    block : Block
        PlotBlock, TextBlock, TableBlock, etc.
    span : int or None
        Number of columns this cell spans.
        If None, fills remaining columns in the row.
    name : str or None
        Optional name (used for slot naming / saving plots)
    """

    def __init__(self, block, span=None, name=None):
        self.block = block
        self.span = span
        self.name = name

class Row:
    """
    One row in a page layout (declarative).

    Parameters
    ----------
    cells : list[Cell]
        Cells laid out from left to right
    height : float
        Height ratio of this row
    name : str or None
        Optional row name
    """

    def __init__(self, cells, height=1.0, name=None):
        self.cells = cells
        self.height = height
        self.name = name

    def normalize(self, ncols):
        """
        Convert cell spans into concrete column ranges.

        Returns
        -------
        list of (Cell, col_start, col_end)
        """
        col = 0
        placements = []

        for cell in self.cells:
            span = cell.span if cell.span is not None else (ncols - col)

            if col + span > ncols:
                raise ValueError(
                    f"Row '{self.name}': span overflow "
                    f"(col {col}, span {span}, ncols {ncols})"
                )

            placements.append((cell, col, col + span))
            col += span

        if col != ncols:
            raise ValueError(
                f"Row '{self.name}': total span {col} != ncols {ncols}"
            )

        return placements
