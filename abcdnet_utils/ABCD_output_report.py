from abcdnet_utils.output_readers.pdf_adapters import AnalyzerPDFAdapter
from abcdnet_utils.output_readers.analyzed_result_reader import AnalyzerResult

from tools.pdf_maker_utils.building_blocks import TableBlock, TextBlock, PlotBlock 
from tools.pdf_maker_utils.page_layouts import PageSpec, Row, Cell
from tools.make_pdf_report import make_report

import os
outdir = '/home/users/pyli/projects/vbsvvh_utils/output/ABCD_reports/'
output_name= "ABCD_report.pdf"
from utils.common_utils import create_folder
create_folder(output_name)

res = AnalyzerResult(
    path="/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch/result_4batch_best_epoch.root",
)

adapter = AnalyzerPDFAdapter(res)

header_info = "test header text"
total_loss = adapter.to_plot_block(
        [
            "loss/train_loss",
            "loss/test_loss",
        ],
        same=True,
)
bce_loss = adapter.to_plot_block(
        [
            "loss/train_bce",
            "loss/test_bce",
        ],
        same=True,
)
disco_loss = adapter.to_plot_block(
        [
            "loss/train_disco",
            "loss/test_disco",
        ],
        same=True,
)

# fill in cells
header_cell = Cell(TextBlock(text=header_info), span=6)
total_loss_cell =Cell(total_loss, span=2)
bce_loss_cell =Cell(bce_loss, span=2)
disco_loss_cell =Cell(disco_loss, span=2)

# ROC_score1_cell =Cell(PlotBlock(ROC1), span=3)
# ROC_score2_cell =Cell(PlotBlock(ROC2))

# score1_dist_count_cell =Cell(PlotBlock(score1_dist_count))
# score2_dist_count_cell =Cell(PlotBlock(score2_dist_count))
# sigscore_count_profs_cell =Cell(PlotBlock(sigscore_count_profs))
# bkgscore_count_profX_cell =Cell(PlotBlock(bkgscore_count_profX))
# bkgscore_count_profY_cell =Cell(PlotBlock(bkgscore_count_profY))
# count_correl_text_cell =Cell(TextBlock(text=count_correl_info))

# score1_dist_yield_cell =Cell(PlotBlock(score1_dist_yield))
# score2_dist_yield_cell =Cell(PlotBlock(score2_dist_yield))
# sigscore_yield_profs_cell =Cell(PlotBlock(sigscore_yield_profs))
# bkgscore_yield_profX_cell =Cell(PlotBlock(bkgscore_yield_profX))
# bkgscore_yield_profY_cell =Cell(PlotBlock(bkgscore_yield_profY))
# yield_correl_text_cell =Cell(TextBlock(text=yield_correl_info))



# pass_count1_cell = Cell(PlotBlock(pass_count1))
# pass_yield1_cell = Cell(PlotBlock(pass_yield1))
# signif_score1_cell =Cell(PlotBlock(signif_score1))
# pass_count2_cell = Cell(PlotBlock(pass_count2))
# pass_yield2_cell = Cell(PlotBlock(pass_yield2))
# signif_score2_cell =Cell(PlotBlock(signif_score2))

signif_2d_cell =Cell(adapter.to_plot_block('significance'))
# confusion_table1_cell =Cell(TableBlock(confusion_table1))
# confusion_table2_cell =Cell(TableBlock(confusion_table2))
# ABCD_sig_barchart_cell =Cell(PlotBlock(ABCD_sig_barchart))
# ABCD_bkg_barchart_cell =Cell(PlotBlock(ABCD_bkg_barchart))
# ABCD_result_table_cell =Cell(TableBlock(ABCD_result_table))
# limit_info_cell =Cell(TextBlock(text=limit_info))

#build rows
rows=[
    Row([header_cell],height=1,name="header"),
    Row([total_loss_cell,bce_loss_cell,disco_loss_cell],height=1,name="losses"),
    # Row([ROC_score1_cell,ROC_score2_cell],height=1,name="rocs"),

    # Row([score1_dist_count_cell,score2_dist_count_cell],height=1,name="score_count_dist"),
    # Row([sigscore_count_profs_cell,bkgscore_count_profX_cell,bkgscore_count_profY_cell],height=1,name="score_count_profs"),
    # Row([count_correl_text_cell],height=1,name="score_count_infos"),

    # Row([score1_dist_yield_cell,score2_dist_yield_cell],height=1,name="score_yield_dist"),
    # Row([sigscore_yield_profs_cell,bkgscore_yield_profX_cell,bkgscore_yield_profY_cell],height=1,name="score_yield_profs"),
    # Row([yield_correl_text_cell],height=1,name="score_yield_infos"),

    # Row([pass_count1_cell,pass_yield1_cell,signif_score1_cell],height=1,name="signif_score1"),
    # Row([pass_count2_cell,pass_yield2_cell,signif_score2_cell],height=1,name="signif_score2"),
    Row([signif_2d_cell],height=5,name="signif2d"),
    # Row([confusion_table1_cell,confusion_table2_cell],height=1,name="confusion_table"),
    # Row([ABCD_sig_barchart_cell,ABCD_bkg_barchart_cell],height=1,name="ABCD_barchart"),
    # Row([ABCD_result_table_cell],height=1,name="ABCD_table"),
    # Row([limit_info_cell],height=1,name="limit_info"),
]
#build page
pagespec1 = PageSpec(
    rows=rows,
    ncols=6
)
#build report 
report_pagespecs = [pagespec1]

make_report(report_pagespecs, outname=output_name,outdir=outdir)