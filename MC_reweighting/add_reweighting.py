# add a reweighting weight to a root file
import ROOT
import os, sys

import argparse
import json
from array import array

from utils.rdf_handling import read_root, save_df
from utils.rdf_plots import set_drawing_options, c_to_jpg
from configs.paths import root_file_folder, base_dir
from utils.common_utils import create_folder, get_basename
from configs.rdf_sample_names import filter_sample_type,oring_sample_names
from utils.rdf_handling import decode_sample_code
from utils.rdf_handling import define_column,check_column

OUTPUT_DIR = os.path.join(base_dir,'MC_reweighting','plots')

from configs.rdf_project_name import get_project_filter
from utils.rdf_handling import apply_filters

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input_json",
        help="json file that stores the reweighting weight per bin"
    )
    parser.add_argument(
        "--input_root","-r",
        help="input root file. also search for rdf output path"
    )
    parser.add_argument(
        "--draw_weight",
        default=False,
        action="store_true",
        help="save histogram of weight"
    )
    parser.add_argument(
        "-o", "--outname",
        default=None,
        help="Output name of root file. will use the dir of the input root if not specified. plots will not be saved there",
    )
    parser.add_argument(
        "--replace_weight",
        default=None,
        help="specify a reweighting to replace the weight column. use with caution",
    )
    
    parser.add_argument(
        "--selection",
        default=None,
        help="output cut",
    )
    return parser.parse_args()

def read_weight_json(jsonname):
    """
    read an input json: {"binning":arr, weight1:arr1, weight2:arr2,...}
    and return
        binning: array 
        weight dict: {weight_name:[weight arr]}
    """
    with open(jsonname, "r") as f:
        data = json.load(f)

    if "binning" not in data:
        raise KeyError(f"'binning' not found in {jsonname}")

    binning = data["binning"]
    weight_dict = {}
    weight_dict['weighting'] = data['reweighting']

    return binning, weight_dict

def plot_weight(binning, weight_dict, outname):
    """
    x (variable binning): binning,
    y each arr in weight_dict
    legend: key of weight_dict
    """
    set_drawing_options()

    canvas = ROOT.TCanvas("c_weight", "weight", 800, 600)
    legend = ROOT.TLegend(0.65, 0.65, 0.88, 0.88)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)

    hists = []
    color = 1

    # --- modify binning: last bin = overflow-like bin
    plot_binning = list(binning)
    plot_binning[-1] = plot_binning[-2] + (plot_binning[1]-plot_binning[0])

    nbins = len(plot_binning) - 1
    edges = array('d', plot_binning)

    # --- compute global y-range over ALL weights
    all_weights = []
    for w in weight_dict.values():
        all_weights.extend(w)

    y_min = min(all_weights)
    y_max = max(all_weights)

    # padding
    y_pad = 0.15 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    for name, weights in weight_dict.items():

        h = ROOT.TH1D(
            f"h_{name}",
            ";Variable;Weight",
            nbins,
            edges
        )

        for i in range(nbins):
            h.SetBinContent(i + 1, weights[i])

        # set y-range only once (ROOT uses first drawn hist)
        if not hists:
            h.SetMinimum(y_min)
            h.SetMaximum(y_max)

        h.SetLineColor(color)
        h.SetLineWidth(2)
        color += 1

        draw_opt = "E" if not hists else "E same"
        h.Draw(draw_opt)
        legend.AddEntry(h, name, "l")

        hists.append(h)

    legend.Draw()
    c_to_jpg(canvas, outname)

    return 0


def resolve_input(input_root):
    # try as-is
    if os.path.isfile(input_root):
        return input_root

    # filename only
    if os.path.basename(input_root) == input_root:
        candidate = os.path.join(root_file_folder, input_root)
        if not candidate.endswith(".root"):
            candidate += ".root"
        if os.path.isfile(candidate):
            return candidate

    print(f"ERROR: input root file not found:")
    print(f"  {input_root}")
    print(f"  {os.path.join(root_file_folder, input_root)}")
    sys.exit(1)
    
    
def resolve_output(input_root, outname):
    if outname is not None:
        # outname may contain folder
        outdir = os.path.dirname(outname)
        if outdir:
            create_folder(outdir)
        return os.path.dirname(outname), os.path.basename(outname)

    elif input_root is not None:
        in_dir = os.path.dirname(input_root)
        in_base = get_basename(input_root)
        outdir = in_dir
        outname = f"{in_base}_weighted.root"
        return outdir,  outname


def add_reweighting_col(df,binning,weight_arr, var='Met_pt', col_name = 'reweighting_weight', func_tag=0):
    """
    func_tag is for avoiding redefining cpp function. needed when applying more than 1 weight col
    """
    def _format_weight_dict(binning, weight_arr):
        """
        in: bin_arr, weight_arr
        out: weights = {(bin_lower, bin_upper): weight} dict(tuple: float)
        """
        if weight_arr[-1] == 0:
            weight_arr = weight_arr[:-1]
        if len(binning) != len(weight_arr) + 1:
            raise ValueError(
                f"Length mismatch: binning has {len(binning)} entries, "
                f"weight_arr has {len(weight_arr)} entries"
            )

        weights = {}
        for i in range(len(weight_arr)):
            lower = binning[i]
            upper = binning[i + 1]
            weights[(lower, upper)] = weight_arr[i]

        return weights

    weights = _format_weight_dict(binning, weight_arr)

    items = list(weights.items())

    cpp_code = f"""float get_weight_{func_tag}(const float &{var}, const float &weight) """
    cpp_code += "{\n"
    for i, ((lower_bin_edge, upper_bin_edge), w) in enumerate(items):
        if i == len(items) - 1:
            # last bin: no upper condition
            cpp_code += (
                f"  if ({var} >= {lower_bin_edge}) return {w};\n"
            )
        else:
            cpp_code += (
                f"  if ({var} >= {lower_bin_edge} && {var} < {upper_bin_edge}) "
                f"return {w};\n"
            )
    cpp_code += "  return -1;\n}\n"

    # Inject into ROOT
    ROOT.gInterpreter.Declare(cpp_code)
    ROOT._encode_sample_code_declared = True  # marker attribute

    # Define column
    df = df.Define(col_name, f"get_weight_{func_tag}({var}, weight)") # changed from sample name to name
    return df

def add_reweighting_col_per_type(
    df,
    binning,
    weight_arr,
    sample_type="QCD",
    var="Met_pt",
    col_name="reweighting_weight_qcd",
    weight_col="weight",
    func_tag=0,
):
    """
    Same as add_reweighting_col, but:
    - Only applies reweighting if sample name matches sample_type
    - Otherwise returns original weight
    """

    def _format_weight_dict(binning, weight_arr):
        if len(binning) != len(weight_arr) + 1:
            raise ValueError(
                f"Length mismatch: binning has {len(binning)} entries, "
                f"weight_arr has {len(weight_arr)} entries"
            )

        weights = {}
        for i in range(len(weight_arr)):
            lower = binning[i]
            upper = binning[i + 1]
            weights[(lower, upper)] = weight_arr[i]

        return weights

    weights = _format_weight_dict(binning, weight_arr)
    items = list(weights.items())

    condition_sample_name = oring_sample_names(sample_type=sample_type)

    cpp_code = f"""
    float get_weight_{func_tag}(
        const float &{var},
        const float &w,
        const std::string &name
    ) {{
        if ({condition_sample_name}) {{
    """

    for i, ((lower, upper), wgt) in enumerate(items):
        if i == len(items) - 1:
            # last bin: no upper edge
            cpp_code += (
                f"            if ({var} >= {lower}) return {wgt} * w;\n"
            )
        else:
            cpp_code += (
                f"            if ({var} >= {lower} && {var} < {upper}) "
                f"return {wgt} * w;\n"
            )

    cpp_code += """
            return w;  // inside sample type, but outside bins
        }
        return w;      // sample not in this type
    }
    """

    # Inject into ROOT
    ROOT.gInterpreter.Declare(cpp_code)
    ROOT._encode_sample_code_declared = True
    if not check_column(df, 'name'):
        df = define_column(df,'name','sample_name')

    # Define column
    df = df.Define(
        col_name,
        f"get_weight_{func_tag}({var}, {weight_col}, name)"
    )

    return df

def add_reweighting_from_dict(df,col_name,reweighting_dict):
    

    return df

def main(args):
    binning, weight_dict = read_weight_json(args.input_json)
    
    print(len(binning))
    for k,a in weight_dict.items():
        print(k,len(a))

    #optional plotting weight
    if args.draw_weight:
        plot_outname = os.path.join(OUTPUT_DIR,f'{get_basename(args.input_json)}.png')
        plot_weight(binning, weight_dict, plot_outname)
    
    #add weighting to input root
    if args.input_root is not None:
        root_file= resolve_input(args.input_root)
        outdir, outname = resolve_output(root_file, args.outname)
        print('output will be saved at',outdir, outname)
        df = read_root(root_file)
        if args.selection is not None:
            print('apply cut',get_project_filter(args.selection))
            df = apply_filters(df,get_project_filter(args.selection))
        
        if check_column(df, 'sample_code') and not (check_column(df, 'name') or check_column(df, 'sample_name')):
            df = decode_sample_code(df)
        
        if args.replace_weight is None:
            for weight_name, weight_arr in weight_dict.items():
                print(f"Adding weight:{weight_name}")
                if weight_name=='weighting':
                    df = add_reweighting_col(df,binning,weight_arr,col_name=f'reweight_{weight_name}',func_tag=weight_name)
                elif weight_name == 'QCD_only_weighting':
                    df = add_reweighting_col_per_type(df,binning,weight_arr,sample_type='QCD',col_name=f'reweight_{weight_name}',func_tag=weight_name)
            save_df(df,outdir, outname)
        else:
            weight_name = args.replace_weight
            weight_arr = weight_dict[weight_name]
            weight_col = f'reweight_{weight_name}'
            df = add_reweighting_col(df,binning,weight_arr,col_name=weight_col,func_tag=weight_name)
            df = df.Redefine("weight",f"weight*{weight_col}")
            save_df(df,outdir, outname)


if __name__ == "__main__":
    args = parse_args()
    main(args)
