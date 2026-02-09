from configs.paths import setup_ewkpath

setup_ewkpath()

#!/usr/bin/env python3
import os
import argparse
import ewkplt.config.plotting_config as CONFIG

from ewkplt.plotter_utils.helpers.general_io import resolve_input_list,resolve_outdir,print_yield_nicely,save_yield_dict
from ewkplt.plotter_utils.histo_reader.loader import load_hist_collection,unpack_hist,cut_order
from ewkplt.plotter_utils.histo_reader.sample_info import ProcessMap
from ewkplt.plotter_utils.plotting.draw import draw

from ewkplt.plotter_utils.plotting.plot_settings import PLOT_PRESETS,preset_list
from ewkplt.plotter_utils.metrics.dataMC import DataMCMetric

import warnings
warnings.filterwarnings("ignore", message="List indexing selection is experimental.*")


histo_path = '/home/users/pyli/projects/analysis_VVH/coffea/ewkcoffea/analysis/vbs_vvh/histos/metpt300_finalized/MET_met300_objsel/MET_met300_objsel_hists.pkl.gz'

input_list = [histo_path]
output_dir = './MC_reweighting/plots/'
proc_map = ProcessMap.from_csv(CONFIG.PROC_MAP_CSV)


hist_collection_all = load_hist_collection(
    pkl_paths=input_list,
    proc_map=proc_map,
    cutname='has_vbs_pair',
)['has_vbs_pair']

hist_collection_objsel = load_hist_collection(
    pkl_paths=input_list,
    proc_map=proc_map,
    cutname='AK4_Bveto',
)['AK4_Bveto']

var = 'Met_pt'


_,bkg_all,data_all = unpack_hist(hist_collection_all,var,proc_map)
_,bkg_objsel,data_objsel = unpack_hist(hist_collection_objsel,var,proc_map)

metric_all = DataMCMetric(sig=None, bkg=bkg_all, data=data_all)
result_all = metric_all.compute()
metric_objsel = DataMCMetric(sig=None, bkg=bkg_objsel, data=data_objsel)
result_objsel = metric_objsel.compute()

import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.errorbar(result_all.x, result_all.y, yerr=result_all.yerr, fmt=".",color='red',label='has_vbs')
ax.errorbar(result_objsel.x, result_objsel.y, yerr=result_objsel.yerr, fmt=".",color='blue',label='pass_objsel')
ax.set_ylim(0,5)
ax.legend()

os.makedirs(output_dir, exist_ok=True)
fig.savefig(os.path.join(output_dir,'datamc.png'))