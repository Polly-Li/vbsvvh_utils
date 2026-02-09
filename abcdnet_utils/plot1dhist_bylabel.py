#!/usr/bin/env python3

import json
import os

import ROOT
import yaml
from ROOT import TH1D, RDataFrame, TCanvas, TFile, gStyle

from configs.read_varlist import create_ranges
from utils.rdf_handling import read_root
from utils.rdf_hists import bookHistogram

gStyle.SetOptStat(0)
# --------------------------
# Config variables (fill in)
# --------------------------
# input_bkg_files = []  # list of background ROOT files
# input_sig_files = []  # list of signal ROOT files
# var_name = ""  # variable to histogram
weight_col = "weight"  # weight column in ROOT tree
# condition = ""  # condition string e.g. "score1>0.5 && score2>0.3"
# output_dir = ""  # directory to save output
# name_tfile_out = ""  # output ROOT file name

ML = 'noweight'
best_cut = {
    'noweight': [0.74, 0.6],
    'MCweight': [0.82,0.66],
    'weight_allnormed': [0.74, 0.6],
}


condition = {
    "best_cut": f"best_epoch_score1>={best_cut[ML][0]} && best_epoch_score2 >={best_cut[ML][1]}",  # to change by best cut
}

varlist = [
    "Higgs_eta",
    "Higgs_msoftdrop",
    "Higgs_phi",
    "Higgs_pt",
    "Met_phi",
    "Met_pt",
    "Met_significance",
    "V1_eta",
    "V1_msoftdrop",
    "V1_phi",
    "V1_pt",
    "vbsj1_eta",
    "vbsj1_m",
    "vbsj1_phi",
    "vbsj1_pt",
    "vbsj2_eta",
    "vbsj2_m",
    "vbsj2_phi",
    "vbsj2_pt",
    "best_epoch_score1",
    "best_epoch_score2",
]
binning = create_ranges(
    var_list="/home/users/pyli/projects/vbsvvh_utils/configs/rdf_varlists/varlist_ML.csv"
)

cuts = condition.keys()


# ----------------------------------
# Function to make 1D histogram for given df and condition
# ----------------------------------
def make_hist(
    df_sig, df_bkg, df_sigtruth, df_sigfalse, df_bkgtruth, df_bkgfalse, varname, binning
):
    """
    Returns dict of TH1D histograms for the 6 categories:
      tsig_lsig, tsig_lbkg, tbkg_lsig, tbkg_lbkg, total_sig, total_bkg
    """
    hist_dict = {}

    # Create histograms
    hist_dict["tsiglsig"] = bookHistogram(
        df_sigtruth,
        varname,
        binning,
        f"{varname}_tsls",
        f"{varname}_tsiglsig",
        weight=weight_col,
    )
    hist_dict["tsiglbkg"] = bookHistogram(
        df_sigfalse,
        varname,
        binning,
        f"{varname}_tslb",
        f"{varname}_tsiglbkg",
        weight=weight_col,
    )
    hist_dict["tbkglsig"] = bookHistogram(
        df_bkgtruth,
        varname,
        binning,
        f"{varname}_tbls",
        f"{varname}_tbkglsig",
        weight=weight_col,
    )
    hist_dict["tbkglbkg"] = bookHistogram(
        df_bkgfalse,
        varname,
        binning,
        f"{varname}_tblb",
        f"{varname}_tbkglbkg",
        weight=weight_col,
    )

    # Total signal and background
    hist_dict["allsig"] = bookHistogram(
        df_sig,
        varname,
        binning,
        f"{varname}_allsig",
        f"{varname}_allsig",
        weight=weight_col,
    )
    hist_dict["allbkg"] = bookHistogram(
        df_bkg,
        varname,
        binning,
        f"{varname}_allbkg",
        f"{varname}_allsig",
        weight=weight_col,
    )

    return hist_dict


# ----------------------------------
# Function to write histograms to TFile and save png plots
# ----------------------------------
def draw_hist(nametag, hist_dict_1var, output_dir):

    # Canvas for drawing
    c = TCanvas("c", "c", 800, 600)

    for key, hist in hist_dict_1var.items():
        hist.Write()
        # Style
        if key == "tsig_lsig":
            hist.SetLineColor(ROOT.kOrange)
            hist.SetLineWidth(2)
        elif key == "tsig_lbkg":
            hist.SetLineColor(ROOT.kYellow)
            hist.SetLineWidth(2)
        elif key == "tbkg_lsig":
            hist.SetLineColor(ROOT.kGreen)
            hist.SetLineWidth(2)
        elif key == "tbkg_lbkg":
            hist.SetLineColor(ROOT.kBlue)
            hist.SetLineWidth(2)
        elif key == "allsig":
            hist.SetLineColor(ROOT.kRed)
            hist.SetLineWidth(2)
            hist.SetLineStyle(ROOT.kDashed)
        elif key == "allbkg":
            hist.SetLineColor(ROOT.kGray)
            hist.SetLineWidth(2)
            hist.SetLineStyle(ROOT.kDashed)

        hist.Draw("HIST" if key == "tsig_lsig" else "HIST SAME")

    # Add legend
    legend = ROOT.TLegend(0.6, 0.6, 0.88, 0.88)
    legend.AddEntry(hist_dict_1var["tsiglsig"], "tsig_lsig", "l")
    legend.AddEntry(hist_dict_1var["tsiglbkg"], "tsig_lbkg", "l")
    legend.AddEntry(hist_dict_1var["tbkglsig"], "tbkg_lsig", "l")
    legend.AddEntry(hist_dict_1var["tbkglbkg"], "tbkg_lbkg", "l")
    legend.AddEntry(hist_dict_1var["allsig"], "total_sig", "l")
    legend.AddEntry(hist_dict_1var["allbkg"], "total_bkg", "l")
    legend.Draw()

    # Save canvas as PNG
    c.SaveAs(os.path.join(output_dir, f"{nametag}.png"))


def read_config(file_path):
    with open(file_path, "r") as file:
        ABCD_output_dict = yaml.safe_load(file)
    return ABCD_output_dict


def make_all_percut(df_sig, df_bkg, output_dir, cutname):

    # Split signal and background into truth/false based on condition
    df_tsiglsig = df_sig.Filter(condition[cutname])
    df_tsiglbkg = df_sig.Filter(f"!({condition[cutname]})")
    df_tbkglsig = df_bkg.Filter(condition[cutname])
    df_tbkglbkg = df_bkg.Filter(f"!({condition[cutname]})")

    hist_dict = {}
    # loop over all var
    for var in varlist:
        # Make histograms
        hist_dict[var] = make_hist(
            df_tsiglsig,
            df_tsiglbkg,
            df_tbkglsig,
            df_tbkglbkg,
            var,
            binning[var],
            weight_col,
        )
        nametag = f"{cutname}_{var}"
        # Write histograms and save plots
        draw_hist(nametag, hist_dict[var], output_dir)


# ----------------------------------
# Main function
# ----------------------------------
def main(ML_name):
    # Read signal and background ROOT files
    ABCD_output_dict = read_config(
        "/home/users/pyli/projects/vbsvvh_utils/configs/ABCDnet/train_result_paths_double.yaml"
    )

    config_json = ABCD_output_dict[ML_name]["config_json"]
    result_dir = os.path.dirname(config_json)
    sig_files = [
        f"{result_dir}/test_sample/cut_{year}_sig.root"
        for year in ["2016preVFP", "2017", "2016postVFP", "2018"]
    ]
    bkg_files = [
        f"{result_dir}/test_sample/cut_{year}_bkg.root"
        for year in ["2016preVFP", "2017", "2016postVFP", "2018"]
    ]
    df_sig = read_root(sig_files)
    df_bkg = read_root(bkg_files)
    print("path to root file:", f"{result_dir}/test_sample/cut_*.root")

    output_dir = "./hist1d/"
    for cutname in cuts:
        outdir = os.path.join(output_dir, cutname)
        name_tfile_out = os.path.join(outdir, f"hist1d_{cutname}.root")
        os.makedirs(outdir, exist_ok=True)

        print("outfile", name_tfile_out)
        tfile_out = TFile(name_tfile_out, "RECREATE")
        make_all_percut(df_sig, df_bkg, outdir, cutname)

        tfile_out.Close()


# --------------------------
if __name__ == "__main__":
    main(ML)
