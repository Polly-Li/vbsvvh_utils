"""
Generic PDF report generator.

- Builds PDF from declarative PageSpec objects
- Saves individual plots to <output_name>_plots/<slotname>.png
"""

import os

from tools.pdf_maker_utils.pdf_builder import PDFReport
from tools.pdf_maker_utils.page_layouts import Page, PageLayout
from tools.pdf_maker_utils.page_layouts import PageSpec, Row, Cell
from tools.pdf_maker_utils.building_blocks import PlotBlock


def generate_pagelayout_from_pagespec(pagespec):
    """
    Create a PageLayout from a PageSpec.
    """

    height_ratios = []
    slots = {}

    for row_idx, row in enumerate(pagespec.rows):
        height_ratios.append(row.height)

        placements = row.normalize(pagespec.ncols)

        for i, (cell, cstart, cend) in enumerate(placements):
            row_name = row.name or f"row{row_idx}"
            cell_name = cell.name or f"cell{i}"

            slot_name = f"{row_name}.{cell_name}"
            slots[slot_name] = (row_idx, slice(cstart, cend))

    return PageLayout(
        nrows=len(pagespec.rows),
        ncols=pagespec.ncols,
        height_ratios=height_ratios,
        slots=slots,
    )

def save_block_plot(block, outdir, slot_name):
    """
    Save PlotBlock figures to disk.
    """
    if not isinstance(block, PlotBlock):
        return

    os.makedirs(outdir, exist_ok=True)

    path = os.path.join(outdir, f"{slot_name}.png")
    block.fig.savefig(path, dpi=150, bbox_inches="tight")

def fill_page_from_pagespec(page, pagespec, plot_dir=None):
    """
    Add all blocks defined in PageSpec into a Page.
    """

    for row_idx, row in enumerate(pagespec.rows):
        placements = row.normalize(pagespec.ncols)

        for i, (cell, _, _) in enumerate(placements):
            row_name = row.name or f"row{row_idx}"
            cell_name = cell.name or f"cell{i}"

            slot_name = f"{row_name}.{cell_name}"

            page.add(slot_name, cell.block)

            if plot_dir is not None:
                save_block_plot(cell.block, plot_dir, slot_name)

def make_report(pagespecs, outname="ABCD_report.pdf",outdir="ABCD_reports"):
    """
    Build a PDF report from PageSpec objects.

    Parameters
    ----------
    pagespecs : list[PageSpec]
        One PageSpec per PDF page
    outname : str
        Output PDF file name
    """
    os.makedirs(outdir, exist_ok=True)
    pdf_path = os.path.join(outdir, outname)
    report = PDFReport(pdf_path)

    plot_dir = os.path.join(outdir,outname.replace(".pdf", "") + "_plots")
    os.makedirs(plot_dir, exist_ok=True)

    for pagespec in pagespecs:
        layout = generate_pagelayout_from_pagespec(pagespec)
        page = Page(layout, title=pagespec.title)

        fill_page_from_pagespec(page, pagespec, plot_dir=plot_dir)

        report.add(page)

    report.build()