
from configs.paths import output_dir
# use plot style from ewkcoffea 
from configs.paths import setup_ewkpath
setup_ewkpath()
import ewkplt.config.plotting_config as plotting_config #type:ignore
from ewkplt.plotter_utils.histo_reader.sample_info import ProcessMap #type:ignore

proc_map = ProcessMap.from_csv(plotting_config.PROC_MAP_CSV)

