"""
should be merged into produce_hpg_input later
draw weight distribution for bkg and sig
"""
result_dir = '/home/users/pyli/projects/vbsvvh_utils/output/cutroots/MET_ABCDnoscores'


sig_files = [f'{result_dir}/test_sample/cut_{year}_sig.root' for year in ['2016preVFP','2017','2016postVFP','2018']]
bkg_files = [f'{result_dir}/test_sample/cut_{year}_bkg.root' for year in ['2016preVFP','2017','2016postVFP','2018']]

outdir = './output/useful_plots/'