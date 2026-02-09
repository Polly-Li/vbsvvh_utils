"""
getting ABCD Input (analyzer info) from ABCDnet config (MLname)
"""

import json
import logging
import os

import yaml
from configs.rdf_sample_names import years
from abcd.abcd_analyzer.abcd_input_packer import ABCDInput

logger = logging.getLogger(__name__)

def build_input(ML_name):

    years = _select_years() #return all years

    result_dir, ML_project, config_dict, learning_dict = get_MLjsons(ML_name)
    
    sig_files = [f"{result_dir}/test_sample/cut_{y}_sig.root" for y in years]
    bkg_files = [f"{result_dir}/test_sample/cut_{y}_bkg.root" for y in years]

    data_files = [f"{result_dir}/test_sample/cut_{y}_data.root" for y in years]
    if all(os.path.exists(f) for f in data_files):
        data_files = data_files
    else:
        logger.warning(
            "One or more data files not found — running ABCD without data"
        )
        for f in data_files:
            if not os.path.exists(f):
                logger.debug(f"Missing data file: {f}")
        data_files = None

    # var and binning def. want to make this: 
    # if abcdnet score: find in the sig file the list of var. use best epoch if specify. else loop all 
    # if singledisco, use binning in var config
    var1,var2 = "best_epoch_score1", "best_epoch_score2"
    var1_binning = (50,0,1)
    var2_binning = (50,0,1)
    # e.g.
    # training_type = config_dict.get("discotype", "single")
    # if training_type == "double":
    #     var2 = "abcdnet_score2"

    abcd_input = ABCDInput(
        sig_files=sig_files,
        bkg_files=bkg_files,
        data_files=data_files,
        var1=var1,
        var2=var2,
        binning1=var1_binning,
        binning2=var2_binning,
        weight_col="weight",
    )

    return abcd_input

def get_MLjsons(ML_name):
    """
    read config_json and learning_json of a ML training, return dict
    """

    ABCD_output_dict_file = "/home/users/pyli/projects/vbsvvh_utils/configs/ABCDnet/train_result_paths_double.yaml"
    with open(ABCD_output_dict_file) as f:
        ABCD_output_dict = yaml.safe_load(f)
        
    config_json = ABCD_output_dict[ML_name]["config_json"]
    learning_json = ABCD_output_dict[ML_name]["learning_json"]

    result_dir = os.path.dirname(config_json)
    ML_project = os.path.basename(os.path.dirname(result_dir))

    with open(config_json) as f:
        config_dict = json.load(f)

    with open(learning_json) as f:
        learning_dict = json.load(f)

    return result_dir, ML_project, config_dict, learning_dict

def _select_years(ML_name=None):
    if ML_name == "16A_18":
        return ["2016postVFP", "2018"]
    elif ML_name == "16P_17":
        return ["2016preVFP", "2017"]
    else:
        return years #all sample years
