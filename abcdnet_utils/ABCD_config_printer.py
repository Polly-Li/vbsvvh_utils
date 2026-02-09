from abcdnet_utils.config_reader.config_reader import TrainingConfigReader

from tools.pdf_maker_utils.building_blocks import TableBlock, TextBlock, PlotBlock 
from tools.pdf_maker_utils.page_layouts import PageSpec, Row, Cell
from tools.make_pdf_report import make_report

from configs.paths import double_training_result_path

import argparse
import yaml




def read_config(file_path):
    with open(file_path, 'r') as file:
        ABCD_output_dict = yaml.safe_load(file)
    return ABCD_output_dict

def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_name","-n", help = "all to run every report, else run the ML_output")
    args = parser.parse_args()
    ML_names = args.input_name
    ABCD_output_dict = read_config('/home/users/pyli/projects/vbsvvh_utils/configs/ABCDnet/train_result_paths_double.yaml')

    
    training_config_path =None