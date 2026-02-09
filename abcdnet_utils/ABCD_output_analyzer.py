# because the old version is terrible

# build a root file that store output plot
# loss, bce, disco (line 1D)
# ROC (scatter)
# distribution by count/yield for score1, score2 (line 1D)
# dist by count, yield (2D)
# profX, proY for count/yield (line 1D)
# pass count, yield, significance scan (line 1D)
# significance scan (2D)
# A,B,C,D, pred (2D)
# err +pred_err + total_err (2D)
# cut map (for convenience) (2D x2)
# mask map (2D)
# masked significance (2D)

import argparse
import copy
import json
import math
import os
import sys
import timeit
from array import array

import matplotlib.pyplot as plt
import numpy as np
import ROOT
import yaml

from combine_utils.run_combine import run_combine, run_combine_abcd
from configs.paths import double_training_result_path, output_dir
from configs.rdf_sample_names import filter_sample_type, sample_names, sample_types
from utils.common_utils import create_folder
from utils.rdf_handling import decode_sample_code, read_root
from utils.rdf_hists import book2D, bookHistogram, wrap_overflow2d

skip_low_limit = True

# needed for data blinding
blind_cut1 = 0.7
blind_cut2 = 0.7
no_ttx = False
no_high_weight = False
data_blinded_tight = True

reweight = False
# reweight_formula = 'weight*reweight_weighting'
reweight_formula = "reweight_QCD_only_weighting"

import logging

logging.basicConfig(
    filename="run_combine_failures.txt",
    filemode="a",  # append
    level=logging.ERROR,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def read_config(file_path):
    with open(file_path, "r") as file:
        ABCD_output_dict = yaml.safe_load(file)
    return ABCD_output_dict


def create_TH1D(name, title, nbins, xmin, xmax):
    h = ROOT.TH1D(name, title, nbins, xmin, xmax)
    return h


def create_TH2D(name, title, nbinsx, xmin, xmax, nbinsy, ymin, ymax):
    h = ROOT.TH2D(name, title, nbinsx, xmin, xmax, nbinsy, ymin, ymax)
    return h


def rebin_ABCD(hist2D, nbinx, nbiny):
    """
    Rebin a 2D histogram into 2x2 regions (A, B, C, D) based on bin cuts.
    """

    # --- Safety checks ---
    nx = hist2D.GetNbinsX()
    ny = hist2D.GetNbinsY()

    # if not (2 <= nbinx <= nx - 1):
    #     raise ValueError(f"nbinx={nbinx} invalid, must be in [1, {nx-1}]")
    # if not (2 <= nbiny <= ny - 1):
    #     raise ValueError(f"nbiny={nbiny} invalid, must be in [1, {ny-1}]")

    # --- Get axis info ---
    xaxis = hist2D.GetXaxis()
    yaxis = hist2D.GetYaxis()

    x_low = xaxis.GetXmin()
    x_up = xaxis.GetXmax()
    y_low = yaxis.GetXmin()
    y_up = yaxis.GetXmax()

    x_cut = xaxis.GetBinLowEdge(nbinx)
    y_cut = yaxis.GetBinLowEdge(nbiny)

    # --- Define new bin edges ---
    xbins = array("d", [x_low, x_cut, x_up])
    ybins = array("d", [y_low, y_cut, y_up])

    # --- Create new histogram ---
    hname = hist2D.GetName() + f"_rebin_ABCD_{nbinx}_{nbiny}"
    htitle = hist2D.GetTitle() + f" (rebin @ x={nbinx}, y={nbiny})"
    h2_new = ROOT.TH2F(hname, htitle, 2, xbins, 2, ybins)
    h2_new.Sumw2()  # ensure error storage

    # --- Accumulate contents and errors ---
    for ix in range(1, nx + 1):
        xcenter = xaxis.GetBinCenter(ix)
        ix_new = 1 if xcenter < x_cut else 2

        for iy in range(1, ny + 1):
            ycenter = yaxis.GetBinCenter(iy)
            iy_new = 1 if ycenter < y_cut else 2

            val = hist2D.GetBinContent(ix, iy)
            err = hist2D.GetBinError(ix, iy)

            old_val = h2_new.GetBinContent(ix_new, iy_new)
            old_err = h2_new.GetBinError(ix_new, iy_new)

            h2_new.SetBinContent(ix_new, iy_new, old_val + val)
            h2_new.SetBinError(ix_new, iy_new, math.sqrt(old_err**2 + err**2))

    return h2_new


def get_ABCD(hist_ABCD):
    """from a 2x2 hist2D, return BinContent and Error in dict
    return array [0,1,2,3] where
     [[1,3]
      [0,2]]
    """
    ABCD = [
        hist_ABCD.GetBinContent(1, 1),
        hist_ABCD.GetBinContent(1, 2),
        hist_ABCD.GetBinContent(2, 1),
        hist_ABCD.GetBinContent(2, 2),
    ]

    error_map = [
        hist_ABCD.GetBinError(1, 1),
        hist_ABCD.GetBinError(1, 2),
        hist_ABCD.GetBinError(2, 1),
        hist_ABCD.GetBinError(2, 2),
    ]

    return ABCD, error_map


def fitting_ABCD(ABCD, error_map):
    """
    ABCD, error_map: dict containing BinContent and BinError of each region
    Return prediciton and error of A
    """
    # Compute variance for each region
    if ABCD[0] == 0:
        return np.nan, np.nan
    else:
        prediction = ABCD[1] * ABCD[2] / ABCD[0]
        variance = sum(
            [(error_map[i] / ABCD[i]) ** 2 if ABCD[i] != 0 else 0 for i in [0, 1, 2]]
        )

        error = prediction * math.sqrt(variance)
        return prediction, error


def clone_hist(hist, name, title=None):
    """
    Clone an existing histogram and return an empty histogram (same binning and axes).
    """
    if not hist:
        raise ValueError("Input histogram is None.")

    # Clone structure
    new_title = title if title else hist.GetTitle()
    h_clone = hist.Clone(name)
    h_clone.SetTitle(new_title)
    h_clone.Reset()
    return h_clone


def fill_test_hist(hist, multiplier=1.0, error=0.1, include_flow=False):
    """
    for testing
    """
    nx = hist.GetNbinsX()
    ny = hist.GetNbinsY()

    # Range of bins to loop over
    xbins = range(0 if include_flow else 1, nx + 2 if include_flow else nx + 1)
    ybins = range(0 if include_flow else 1, ny + 2 if include_flow else ny + 1)

    for ix in xbins:
        for iy in ybins:
            hist.SetBinContent(ix, iy, multiplier * (ix + iy))
            hist.SetBinError(ix, iy, multiplier * error)


def safe_SetBinContent2D(hist, ix, iy, value):
    """To only save valid value into histogram. Also handle when ix,iy is not recognized as int"""
    if math.isfinite(value):
        hist.SetBinContent(int(ix), int(iy), value)
    else:
        hist.SetBinContent(int(ix), int(iy), 0.0)  # or skip entirely


def get_cutmap(nbin1, min1, max1, nbin2, min2, max2):
    """return any np array dim(nbinx,nbiny,2) that (x,y) gives cutx,cuty"""
    cut_map = np.zeros((nbin1, nbin2, 2))
    for ix in range(nbin1):
        for iy in range(nbin2):
            cut_map[ix, iy, :] = [
                min1 + (ix) * (max1 - min1) / nbin1,
                min2 + (iy) * (max2 - min2) / nbin2,
            ]
    return cut_map


def convert_hist1D(arr, name, title=None, err=None):
    """
    Convert a 1D numpy array to a ROOT.TH1D histogram.
    """
    if title is None:
        title = name

    nbin = len(arr)
    hist = ROOT.TH1D(name, title, nbin, 0.5, nbin + 0.5)  # bins centered at 1,2,...

    for i, val in enumerate(arr, start=1):
        hist.SetBinContent(i, float(val))
        if err is not None:
            hist.SetBinError(i, float(err[i - 1]))
        else:
            hist.SetBinError(i, 0)

    hist.SetDirectory(0)  # detach from gDirectory
    return hist


def convert_scatter(arr, name, title=None, err=None):
    """
    Convert a 2D numpy array (x,y[,errors]) to a ROOT.TGraphErrors.
    """
    if title is None:
        title = name

    npoints = arr.shape[0]
    x = arr[:, 0].astype(float)
    y = arr[:, 1].astype(float)

    if err is None:
        graph = ROOT.TGraph(npoints, x, y)
    else:
        err = np.asarray(err)
        # if given shape (N,2): use as symmetric x/y error
        if err.shape[1] == 2:
            xerr = err[:, 0].astype(float)
            yerr = err[:, 1].astype(float)
            graph = ROOT.TGraphErrors(npoints, x, y, xerr, yerr)
        else:
            raise ValueError("err should be shape (N, 2): [x_err, y_err].")

    graph.SetName(name)
    graph.SetTitle(title)
    return graph


def true_positive_rate(df_sig, name, score_var, nbins=50, xmin=1, xmax=1):
    return positive_rate(df_sig, name, score_var, nbins, xmin, xmax)


def false_positive_rate(df_bkg, name, score_var, nbins=50, xmin=1, xmax=1):
    return positive_rate(df_bkg, name, score_var, nbins, xmin, xmax)


def positive_rate(df, name, score_var, nbins=50, xmin=1, xmax=1):
    # if df is sig, then it is tpr; if bkg then fpr
    def calculate_cut_at(nbins, xmin, xmax):
        return [i * ((xmax - xmin) / nbins) + xmin for i in range(0, nbins + 2, 1)]

    pr_array = []  # to return

    h = df.Histo1D((name, score_var, nbins, xmin, xmax), score_var).GetValue()

    # absorb underflow into first bin
    h.SetBinContent(1, h.GetBinContent(0) + h.GetBinContent(1))
    h.SetBinError(1, (h.GetBinError(0) ** 2 + h.GetBinError(1) ** 2) ** 0.5)

    # absorb overflow into last bin
    last_bin = h.GetNbinsX()
    h.SetBinContent(last_bin, h.GetBinContent(last_bin) + h.GetBinContent(last_bin + 1))
    h.SetBinError(
        last_bin,
        (h.GetBinError(last_bin) ** 2 + h.GetBinError(last_bin + 1) ** 2) ** 0.5,
    )
    h.SetBinContent(last_bin + 1, 0)
    h.SetBinError(last_bin + 1, 0)

    total = h.Integral(0, nbins + 1)  # include under/overflow
    if total <= 0:
        print("no events found?")
        sys.exit(1)

    integral = total
    cuts = calculate_cut_at(nbins, xmin, xmax)

    for i in range(nbins + 1):
        integral -= h.GetBinContent(i)  # events >nbin threshold
        pr = integral / total
        pr_array.append([cuts[i], pr, integral])

    # this gives last bin != 0 if score == 1 event exists
    # so here drops the last bin so the integral combine overflows into the 2nd last bin
    # pr_array[nbins] = [cuts[nbins],0.0,0.0]
    # removed because last bin is set to 0

    return pr_array, h


def profiles(df, var1, var2, nbin1, min1, max1, nbin2, min2, max2, weight="weight"):
    hist2D = book2D(
        df,
        var1,
        [nbin1, min1, max1],
        var2,
        [nbin2, min2, max2],
        f"{var1}-{var2}",
        weight,
    ).GetValue()
    hist2D = wrap_overflow2d(hist2D)

    profX_hist = hist2D.ProfileX("profX")
    profY_hist = hist2D.ProfileY("profY")
    profX = []
    profY = []
    profX_err = []
    profY_err = []
    for i in range(1, nbin1):
        profX.append(profX_hist.GetBinContent(i))
        profX_err.append(profX_hist.GetBinError(i))
    for i in range(1, nbin2):
        profY.append(profY_hist.GetBinContent(i))
        profY_err.append(profY_hist.GetBinError(i))

    return profX, profX_err, profY, profY_err, profX_hist, profY_hist


def main(ML_name, var1, var2, extra=None, skip_limit=False):
    # var setting
    nbin1, min1, max1 = 50, 0, 1
    nbin2, min2, max2 = 50, 0, 1
    weight = "weight"
    region_labels = ["A", "B", "C", "D"]  # ll,ul,lr,ur(sig) in root convention

    # read trained result
    config_json = ABCD_output_dict[ML_name]["config_json"]
    with open(config_json) as f:
        config_dict = json.load(f)
    learning_json = ABCD_output_dict[ML_name]["learning_json"]
    # output_epoch = ABCD_output_dict[ML_name]['output_epoch']
    result_dir = os.path.dirname(config_json)
    ML_project = os.path.basename(os.path.dirname(result_dir))

    with open(learning_json) as f:
        learning_dict = json.load(f)

    # sig_files = [f'{result_dir}/output/cut_{year}_sig.root' for year in ['2016preVFP','2016postVFP','2017','2018']]
    # bkg_files = [f'{result_dir}/output/cut_{year}_bkg.root' for year in ['2016preVFP','2016postVFP','2017','2018']]
    if ML_name == "16A_17":
        sig_files = [
            f"{result_dir}/test_sample/cut_{year}_sig.root"
            for year in ["2016postVFP", "2018"]
        ]
        bkg_files = [
            f"{result_dir}/test_sample/cut_{year}_bkg.root"
            for year in ["2016postVFP", "2018"]
        ]
    elif ML_name == "16A_17":
        sig_files = [
            f"{result_dir}/test_sample/cut_{year}_sig.root"
            for year in ["2016preVFP", "2017"]
        ]
        bkg_files = [
            f"{result_dir}/test_sample/cut_{year}_bkg.root"
            for year in ["2016preVFP", "2017"]
        ]
    else:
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
    if reweight:
        df_bkg = df_bkg.Redefine("weight", reweight_formula)
    df_sig = decode_sample_code(df_sig)
    df_bkg = decode_sample_code(df_bkg)
    if no_ttx:
        df_bkg = df_bkg.Filter("sample_code != 147")
    #     sample_name_no_ttx = []
    #     for sample_type in ["ttbar","ST", "WJets","ZJets", "EWK","QCD","Other"]:
    #         for sample_name in sample_names[sample_type]:
    #             sample_name_no_ttx.append(sample_name)

    #     df_bkg = df_bkg.Filter(" || ".join(f"sample_name == \"{name}\"" for name in sample_name_no_ttx))

    if no_high_weight:
        original_count = df_bkg.Count().GetValue()
        df_bkg = df_bkg.Filter("weight <3 && weight >-3")
        new_count = df_bkg.Count().GetValue()
        print(
            'removed df_bkg.Filter("weight <1 && weight >-1") old count/new count:',
            original_count,
            new_count,
        )

    sig_train_sample = [
        f"{result_dir}/train_sample/cut_{year}_sig.root"
        for year in ["2016preVFP", "2016postVFP", "2017", "2018"]
    ]
    try:
        df_sig_train = read_root(sig_train_sample)
        df_sig_train = decode_sample_code(df_sig_train)
        print("read train sample.")
    except (FileNotFoundError, OSError):
        df_sig_train = None
        print("[abcd analyzer] cannot find train sample. skipped.")

    data_files = [
        f"{result_dir}/test_sample/cut_{year}_data.root"
        for year in ["2016preVFP", "2016postVFP", "2017", "2018"]
    ]
    try:
        df_data = read_root(data_files)
        df_data = decode_sample_code(df_data)
        # df_data = df_data.Define(var1,"HiggsScore")
        # df_data = df_data.Define(var2,"V1Score")
        # print('debug faking abcdnet score need to change later')
        print(f"read df data. blind at {var1}>={blind_cut1} and {var2}>={blind_cut2}")
    except (FileNotFoundError, OSError):
        df_data = None
        print("[abcd analyzer] cannot find data. skipped.")
    try:
        df_data = df_data.Filter(
            f"{var1}<{blind_cut1} || {var2}<{blind_cut2}"
        )  # blinding
        print(f"data blinding at {var1}<{blind_cut1} || {var2}<{blind_cut2}")
    except:
        df_data = None
        print("cannot do data blinding. data set to none")

    hist_sig_count = book2D(
        df_sig,
        var1,
        [nbin1, min1, max1],
        var2,
        [nbin2, min2, max2],
        "hsig_count",
        "signal scores",
        weight=None,
    )
    hist_sig_yield = book2D(
        df_sig,
        var1,
        [nbin1, min1, max1],
        var2,
        [nbin2, min2, max2],
        "hsig_yield",
        "signal scores",
        weight=weight,
    )
    hist_bkg_count = book2D(
        df_bkg,
        var1,
        [nbin1, min1, max1],
        var2,
        [nbin2, min2, max2],
        "hbkg_count",
        "background scores (by count)",
        weight=None,
    )
    hist_bkg_yield = book2D(
        df_bkg,
        var1,
        [nbin1, min1, max1],
        var2,
        [nbin2, min2, max2],
        "hbkg_yield",
        "background scores (weighted)",
        weight=weight,
    )

    # try:
    #     hist_sig_train_count = book2D(df_sig_train,var1,[nbin1, min1, max1],var2,[nbin2, min2, max2],'hsig_train_count',"signal scores (train sample)",weight=None)
    #     hist_sig_train_yield = book2D(df_sig_train,var1,[nbin1, min1, max1],var2,[nbin2, min2, max2],'hsig_train_weight',"signal scores (train sample)",weight=weight)
    # except Exception as e:
    #     print(f'can find train sample but reading scores error {e}')
    hist_sig_train_count = None
    hist_sig_train_yield = None

    output_root_file = (
        f"{output_dir}/{ML_project}/{ML_name}/result_{ML_name}_{extra}_temp.root"
        if extra is not None
        else f"{ML_project}/ABCDnet/result_{ML_name}.root"
    )
    if no_ttx:
        output_root_file = (
            f"{output_dir}/{ML_project}/{ML_name}_nottbb/result_{ML_name}_{extra}.root"
            if extra is not None
            else f"{ML_project}/ABCDnet/result_{ML_name}.root"
        )
    if no_high_weight:
        output_root_file = (
            f"{output_dir}/{ML_project}/{ML_name}_no_high_weight/result_{ML_name}_{extra}.root"
            if extra is not None
            else f"{ML_project}/ABCDnet/result_{ML_name}.root"
        )
    if data_blinded_tight:
        output_root_file = (
            f"{output_dir}/{ML_project}/{ML_name}_data_blinded/result_{ML_name}_{extra}.root"
            if extra is not None
            else f"{ML_project}/ABCDnet/result_{ML_name}.root"
        )

    # Check if the folder already exists
    create_folder(output_root_file)
    tfile = ROOT.TFile(output_root_file, "RECREATE")
    print(f"created output file {output_root_file}")

    # save distribution plots
    tfile.cd()
    tfile.mkdir("dist2D")
    tfile.cd("dist2D")
    hist_sig_count.Write()
    hist_bkg_count.Write()
    hist_sig_yield.Write()
    hist_bkg_yield.Write()
    if hist_sig_train_count is not None and hist_sig_train_count is not None:
        hist_sig_train_count.Write()  # type: ignore
        hist_sig_train_yield.Write()  # type: ignore

    if df_data is not None:
        hist_data = book2D(
            df_data,
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, max2],
            "hdata",
            "data scores (should be blinded)",
        )
        hist_data.Write()
    else:
        hist_data = None

    # for convenience
    range_dict = {
        var1: [nbin1, min1, max1],
        var2: [nbin2, min2, max2],
    }
    df_dict = {"sig": df_sig, "bkg": df_bkg}

    # create holders
    input_hist_dict = {
        "sig": hist_sig_yield,
        "bkg": hist_bkg_yield,
    }
    if df_sig_train is not None:
        input_hist_dict["sig_train"] = hist_sig_train_yield

    hist_name = (
        [f"value_{i}" for i in region_labels]  # store ABCD value
        + [f"err_{i}" for i in region_labels]  # store ABCD error
        + ["pred", "pred_err", "total_err", "valid_value"]
    )  # valid value store 1 if all values in ABCD is not nan
    h_dict = {
        "sig": {
            n: create_TH2D("sig_" + n, "sig_" + n, nbin1, min1, max1, nbin2, min2, max2)
            for n in hist_name
        },
        "bkg": {
            n: create_TH2D("bkg_" + n, "bkg_" + n, nbin1, min1, max1, nbin2, min2, max2)
            for n in hist_name
        },
        "common": {
            # from 2d dist
            "significance": create_TH2D(
                "significance", "significance", nbin1, min1, max1, nbin2, min2, max2
            ),
            "closure_mask": create_TH2D(
                "closure_mask", "closure_mask", nbin1, min1, max1, nbin2, min2, max2
            ),
            "masked_significance": create_TH2D(
                "masked_significance",
                "masked_significance",
                nbin1,
                min1,
                max1,
                nbin2,
                min2,
                max2,
            ),
            "bkg_closure_diff": create_TH2D(
                "bkg_closure_diff",
                "bkg_closure_diff",
                nbin1,
                min1,
                max1,
                nbin2,
                min2,
                max2,
            ),
            "relative_closure": create_TH2D(
                "relative_closure",
                "relative_closure",
                nbin1,
                min1,
                max1,
                nbin2,
                min2,
                max2,
            ),  # abs(pred/act)/error
            "limit": create_TH2D(
                "limit", "limit(sig,bkg,obs=bkg)", nbin1, min1, max1, nbin2, min2, max2
            ),
            "masked_limit": create_TH2D(
                "masked_limit",
                "limit(sig,bkg,obs=bkg)",
                nbin1,
                min1,
                max1,
                nbin2,
                min2,
                max2,
            ),
        },
        "loss": {
            # for loss in learning config
        },
        "ROC": {
            # var1, var2
        },
        "dist1d": {
            # dist1d for count, yield for var1, var2
            # proX proY for count, yield, for var1, var2
            # pass count, yield, significance scan
        },
        "per_sample_type": {
            # distribution per sample_type
        },
        f"{var1}_var_correlation": {
            # hist2d(score1, input var)
        },
        f"{var2}_var_correlation": {
            # hist2d(score2, input var)
        },
    }
    result_template = {
        "ABCD_map": np.zeros((nbin1, nbin2, 4)),
        "err_map": np.zeros((nbin1, nbin2, 4)),
        "pred_map": np.zeros((nbin1, nbin2)),
        "pred_err_map": np.zeros((nbin1, nbin2)),
        "total_err_map": np.zeros((nbin1, nbin2)),
        "closure_diff": np.zeros((nbin1, nbin2)),
    }
    result = {
        "sig": copy.deepcopy(result_template),
        "bkg": copy.deepcopy(result_template),
    }
    cut_map = get_cutmap(nbin1, min1, max1, nbin2, min2, max2)

    # plot per sample type
    tfile.cd()
    tfile.mkdir("per_sample_type")
    tfile.cd("per_sample_type")
    for sig_type in sample_types["sig"]:
        h_dict["per_sample_type"][(sig_type, "count")] = book2D(
            filter_sample_type(df_sig, sig_type),
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, max2],
            f"{sig_type}_count",
            f"{sig_type} by count",
            weight=None,
        )
        h_dict["per_sample_type"][(sig_type, "yield")] = book2D(
            filter_sample_type(df_sig, sig_type),
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, max2],
            f"{sig_type}_yield",
            f"{sig_type} by yield",
            weight=weight,
        )
        h_dict["per_sample_type"][(sig_type, "count")].Write()
        h_dict["per_sample_type"][(sig_type, "yield")].Write()

    for bkg_type in sample_types["bkg"]:
        h_dict["per_sample_type"][(bkg_type, "count")] = book2D(
            filter_sample_type(df_bkg, bkg_type),
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, max2],
            f"{bkg_type}_count",
            f"{bkg_type} by count",
            weight=None,
        )
        h_dict["per_sample_type"][(bkg_type, "yield")] = book2D(
            filter_sample_type(df_bkg, bkg_type),
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, max2],
            f"{bkg_type}_yield",
            f"{bkg_type} by yield",
            weight=weight,
        )
        h_dict["per_sample_type"][(bkg_type, "count")].Write()
        h_dict["per_sample_type"][(bkg_type, "yield")].Write()

    input_list = {
        var1: config_dict["ingress"]["features1"],
        var2: config_dict["ingress"]["features2"],
    }
    input_var_nbin = 50
    for var in [var1, var2]:
        h_dict[f"{var}_var_correlation"] = {
            ("sig", "count"): {},
            ("sig", "yield"): {},
            ("bkg", "count"): {},
            ("bkg", "yield"): {},
        }

        for sample_type in df_dict.keys():
            tfile.cd()
            tfile.mkdir(f"{var}_{sample_type}_correlation")
            tfile.cd(f"{var}_{sample_type}_correlation")
            for input_var in input_list[var]:
                arr = np.array([x for x in df_sig.AsNumpy([input_var])[input_var]])

                q10, q90 = np.percentile(arr, [10, 90])
                print("debug doing correl plot", var, q10, q90)

                h_dict[f"{var}_var_correlation"][(sample_type, "count")][input_var] = (
                    book2D(
                        df_dict[sample_type],
                        var,
                        [nbin1, min1, max1],
                        input_var,
                        [input_var_nbin, q10, q90],
                        f"{var}-{input_var}_{sample_type}_count",
                        f"{var}-{input_var} for {sample_type} (count)",
                        weight=None,
                    )
                )
                h_dict[f"{var}_var_correlation"][(sample_type, "count")][
                    input_var
                ].Write()

                h_dict[f"{var}_var_correlation"][(sample_type, "yield")][input_var] = (
                    book2D(
                        df_dict[sample_type],
                        var,
                        [nbin1, min1, max1],
                        input_var,
                        [input_var_nbin, q10, q90],
                        f"{var}-{input_var}_{sample_type}_yield",
                        f"{var}-{input_var} for {sample_type} (yield)",
                        weight=weight,
                    )
                )
                h_dict[f"{var}_var_correlation"][(sample_type, "yield")][
                    input_var
                ].Write()

    # generate loss plots
    tfile.cd()
    tfile.mkdir("loss")
    tfile.cd("loss")
    for key, arr in learning_dict.items():
        h_dict["loss"][key] = convert_hist1D(arr, key)
        h_dict["loss"][key].Write()
    print("done loss")

    # calculate ROC
    tfile.cd()
    tfile.mkdir("ROC")
    tfile.cd("ROC")

    tpr1, tpr1_h = true_positive_rate(df_sig, "sig_tpr1", var1, nbin1, min1, max1)
    fpr1, fpr1_h = false_positive_rate(df_bkg, "bkg_fpr1", var1, nbin1, min1, max1)

    ROC1_x = [fpr1[i][1] for i in range(len(fpr1))]
    ROC1_y = [tpr1[i][1] for i in range(len(tpr1))]
    ROC1 = np.column_stack((ROC1_x, ROC1_y))
    ROC1_h = convert_scatter(ROC1, "ROC1", f"{var1} ROC")
    tpr1_h.Write("tpr1")
    fpr1_h.Write("fpr1")
    ROC1_h.Write("ROC1")

    tpr2, tpr2_h = true_positive_rate(df_sig, "sig_tpr2", var2, nbin2, min2, max2)
    fpr2, fpr2_h = false_positive_rate(df_bkg, "bkg_fpr2", var2, nbin2, min2, max2)

    ROC2_x = [fpr2[i][1] for i in range(len(fpr2))]
    ROC2_y = [tpr2[i][1] for i in range(len(tpr2))]
    ROC2 = np.column_stack((ROC2_x, ROC2_y))
    ROC2_h = convert_scatter(ROC2, "ROC2", f"{var2} ROC")

    tpr2_h.Write("tpr2")
    fpr2_h.Write("fpr2")
    ROC2_h.Write("ROC2")

    # if df_sig_train is not None:

    #     tpr1_train,tpr1_train_h = true_positive_rate(df_sig_train,'sig_train_tpr1',var1,nbin1,min1,max1)

    #     ROC1_y_train = [tpr1_train[i][1] for i in range(len(tpr1))]
    #     ROC1_train = np.column_stack((ROC1_x, ROC1_y_train))
    #     ROC1_train_h = convert_scatter(ROC1_train,'ROC1_train',f'{var1} ROC (train)')
    #     tpr1_train_h.Write('tpr1_train')
    #     ROC1_train_h.Write('ROC1_train')

    #     tpr2_train,tpr2_train_h = true_positive_rate(df_sig_train,'sig_train_tpr2',var2,nbin2,min2,max2)

    #     ROC2_y_train = [tpr2_train[i][1] for i in range(len(tpr2))]
    #     ROC2_train = np.column_stack((ROC2_x, ROC2_y_train))
    #     ROC2_train_h = convert_scatter(ROC2_train,'ROC2_train',f'{var2} ROC (train)')
    #     tpr2_train_h.Write('tpr2_train')
    #     ROC2_train_h.Write('ROC2_train')

    print("done ROC")

    # generated 1d dist plots

    hist_1d = {}
    for var in [var1, var2]:
        tfile.cd()
        tfile.mkdir(var)
        tfile.cd(var)
        for sample in df_dict.keys():
            hist_1d[sample, var, "count"] = bookHistogram(
                df_dict[sample],
                var,
                range_dict[var],
                f"{sample}_{var}_count",
                f"{sample}_{var}_count",
                weight=None,
            )
            hist_1d[sample, var, "yield"] = bookHistogram(
                df_dict[sample],
                var,
                range_dict[var],
                f"{sample}_{var}_yield",
                f"{sample}_{var}_yield",
            )
            hist_1d[sample, var, "count"].Write()
            hist_1d[sample, var, "yield"].Write()

            hist_1d[sample, var, "count_pass"] = hist_1d[
                sample, var, "count"
            ].GetCumulative(True, "_pass")
            hist_1d[sample, var, "yield_pass"] = hist_1d[
                sample, var, "yield"
            ].GetCumulative(True, "_pass")
            hist_1d[sample, var, "count_pass"].Write()
            hist_1d[sample, var, "yield_pass"].Write()

    print("done 1d graphs")

    # profiles
    tfile.cd()
    tfile.mkdir("prof")
    tfile.cd("prof")
    total_h_dict = {
        "sig_count": hist_sig_count,
        "bkg_count": hist_bkg_count,
        "sig_yield": hist_sig_yield,
        "bkg_yield": hist_bkg_yield,
    }
    profX_hist = {}
    profY_hist = {}
    for i, h in total_h_dict.items():
        profX_hist[h] = h.ProfileX(f"{i}_profX")
        profY_hist[h] = h.ProfileY(f"{i}_profY")
        profX_hist[h].Write()
        profY_hist[h].Write()

    if hist_data is not None:
        h_data_x = book2D(
            df_data,
            var1,
            [nbin1, min1, blind_cut1],
            var2,
            [nbin2, min2, max2],
            "hdata_Xblind",
            "data scores blinded for X>0.5",
        )
        h_data_y = book2D(
            df_data,
            var1,
            [nbin1, min1, max1],
            var2,
            [nbin2, min2, blind_cut2],
            "hdata_Yblind",
            "data scores blinded for Y>0.5",
        )
        profX_hist["data"] = h_data_x.ProfileX(f"data_profX")
        profY_hist["data"] = h_data_y.ProfileY(f"data_profY")
        profX_hist["data"].Write()
        profY_hist["data"].Write()
    print("done profile plots")

    # calculate ABCD result
    tfile.cd()
    tfile.mkdir("ABCD")
    for sample in ["sig", "bkg"]:
        input_hist = input_hist_dict[sample]

        tfile.cd()
        tfile.cd("ABCD")
        for ix in range(1, nbin1 + 1):  # loop from 2 to nbin1-1
            for iy in range(1, nbin2 + 1):

                # rebin to ABCD
                h_temp = rebin_ABCD(input_hist, ix, iy)
                h_temp.Write(f"{sample}_{ix}_{iy}")

                # calculate prediction
                ABCD, err = get_ABCD(h_temp)
                pred, pred_err = fitting_ABCD(ABCD, err)
                total_error = math.sqrt(err[3] ** 2 + pred_err**2)

                # fill result
                result[sample]["ABCD_map"][ix - 1, iy - 1, :] = ABCD
                result[sample]["err_map"][ix - 1, iy - 1, :] = err
                result[sample]["pred_map"][ix - 1, iy - 1] = pred
                result[sample]["pred_err_map"][ix - 1, iy - 1] = pred_err
                result[sample]["total_err_map"][ix - 1, iy - 1] = total_error
                result[sample]["closure_diff"][ix - 1, iy - 1] = abs(pred - ABCD[3])

                safe_SetBinContent2D(h_dict[sample][f"pred"], ix, iy, pred)
                safe_SetBinContent2D(h_dict[sample][f"pred_err"], ix, iy, pred_err)
                safe_SetBinContent2D(h_dict[sample][f"total_err"], ix, iy, total_error)

                if (
                    math.isfinite(pred)
                    and math.isfinite(pred_err)
                    and math.isfinite(total_error)
                ):
                    h_dict[sample][f"valid_value"].SetBinContent(ix, iy, 1)
                else:
                    h_dict[sample][f"valid_value"].SetBinContent(ix, iy, 0)

                for i, region in enumerate(region_labels):
                    h_dict[sample][f"value_{region}"].SetBinContent(ix, iy, ABCD[i])
                    h_dict[sample][f"err_{region}"].SetBinContent(ix, iy, err[i])

                # prevent overwriting warning
                # h_temp.Delete()
                # del h_temp

        tfile.cd()
        tfile.mkdir(sample)
        tfile.cd(sample)
        for name, h in h_dict[sample].items():
            h.Write()

    print("done ABCD result")
    tfile.cd()

    # --- Create mask ---
    closure_mask = result["bkg"]["closure_diff"] < result["bkg"]["total_err_map"]
    closure_mask_img = np.where(closure_mask, 1, 0)

    significance = result["sig"]["ABCD_map"][:, :, 3] / np.sqrt(
        result["bkg"]["pred_map"]
    )
    mask_signif = np.where(closure_mask, significance, 0)
    relative_closure = result["bkg"]["closure_diff"] / result["bkg"]["total_err_map"]

    for ix in range(1, nbin1 + 1):
        for iy in range(1, nbin2 + 1):
            h_dict["common"]["closure_mask"].SetBinContent(
                ix, iy, closure_mask_img[ix - 1, iy - 1]
            )
            safe_SetBinContent2D(
                h_dict["common"]["significance"], ix, iy, significance[ix - 1, iy - 1]
            )
            safe_SetBinContent2D(
                h_dict["common"]["masked_significance"],
                ix,
                iy,
                mask_signif[ix - 1, iy - 1],
            )
            safe_SetBinContent2D(
                h_dict["common"]["bkg_closure_diff"],
                ix,
                iy,
                result["bkg"]["closure_diff"][ix - 1, iy - 1],
            )
            safe_SetBinContent2D(
                h_dict["common"]["relative_closure"],
                ix,
                iy,
                relative_closure[ix - 1, iy - 1],
            )

    for name, h in h_dict["common"].items():
        if name == "limit":
            continue  # because limit is not yet calculated
        h.Write()
    print("done closure map")

    # find the cut where signif is max within closure
    limit = np.zeros((nbin1, nbin2))

    idx1, idx2 = np.unravel_index(
        np.argmax(mask_signif), result["bkg"]["closure_diff"].shape
    )
    s = result["sig"]["ABCD_map"][idx1, idx2, 3]
    b = result["bkg"]["pred_map"][idx1, idx2]
    b_err = result["bkg"]["pred_err_map"][
        idx1, idx2
    ]  # change to use only propagated unc
    limit_at_max_signif = run_combine(
        sig=s, bkg=b, uncertainty_bkg=b_err, obs=b, print_datacard=False
    )["m"]
    limit[idx1, idx2] = limit_at_max_signif
    safe_SetBinContent2D(
        h_dict["common"]["limit"], idx1 + 1, idx2 + 1, limit_at_max_signif
    )  # +1 because idx is in np convention, use safe setbin because idx somehow is not int. (-_-)
    if closure_mask_img[idx1, idx2] == 1:
        safe_SetBinContent2D(
            h_dict["common"]["masked_limit"], idx1 + 1, idx2 + 1, limit_at_max_signif
        )

    print("max idx", idx1, idx2, cut_map[idx1, idx2, :])
    print(f"limit at max significance (s={s:.3f},b={b:.3f}) {limit_at_max_signif:.3f}")

    if skip_limit:
        print("skip limit calculation")
        tfile.Close()
        return None
    # coarse limit scan
    space = 1
    for ix in range(1, nbin1, space):  # using root convention for index
        for iy in range(1, nbin2, space):
            if ix > nbin1 or iy > nbin2:
                continue

            sa = h_dict["sig"]["value_A"].GetBinContent(ix, iy)
            sb = h_dict["sig"]["value_B"].GetBinContent(ix, iy)
            sc = h_dict["sig"]["value_C"].GetBinContent(ix, iy)
            sd = h_dict["sig"]["value_D"].GetBinContent(ix, iy)

            sae = h_dict["sig"]["err_A"].GetBinContent(ix, iy)
            sbe = h_dict["sig"]["err_B"].GetBinContent(ix, iy)
            sce = h_dict["sig"]["err_C"].GetBinContent(ix, iy)
            sde = h_dict["sig"]["err_D"].GetBinContent(ix, iy)

            ba = h_dict["bkg"]["value_A"].GetBinContent(ix, iy)
            bb = h_dict["bkg"]["value_B"].GetBinContent(ix, iy)
            bc = h_dict["bkg"]["value_C"].GetBinContent(ix, iy)
            bd = h_dict["bkg"]["value_D"].GetBinContent(ix, iy)

            bae = h_dict["bkg"]["err_A"].GetBinContent(ix, iy)
            bbe = h_dict["bkg"]["err_B"].GetBinContent(ix, iy)
            bce = h_dict["bkg"]["err_C"].GetBinContent(ix, iy)
            bde = h_dict["bkg"]["err_D"].GetBinContent(ix, iy)

            s = h_dict["sig"]["value_D"].GetBinContent(ix, iy)
            b = h_dict["bkg"]["pred"].GetBinContent(ix, iy)
            b_err = h_dict["bkg"]["total_err"].GetBinContent(ix, iy)
            print(s, b)
            if s > 0 and b > 0:
                l = -1
                if skip_low_limit and (
                    b > 5  # or (ix < 25 or iy < 25) or (ix > 41 or iy > 41)
                ):
                    l = -1
                else:
                    # l = run_combine(sig=s,bkg=b,uncertainty_bkg=b_err,obs=b,print_datacard=True)["m"]
                    try:
                        l = run_combine_abcd(
                            [sa, sb, sc, sd],
                            [ba, bb, bc, bd],
                            [sae, sbe, sce, sde],
                            [bae, bbe, bce, bde],
                            observation=None,
                            ordering=["D", "C", "B", "sig_region"],
                            isdata=True,
                            print_datacard=False,
                        )["m"]
                        print(l)
                    except Exception as e:
                        logger.error(
                            "run_combine_abcd failed | "
                            "ix=%d iy=%d | "
                            "sa,sb,sc,sd=%g,%g,%g,%g | "
                            "ba,bb,bc,bd=%g,%g,%g,%g | "
                            "err=%s",
                            ix,
                            iy,
                            sa,
                            sb,
                            sc,
                            sd,
                            ba,
                            bb,
                            bc,
                            bd,
                            repr(e),
                        )
                        l = -1
            else:
                l = -1
            limit[ix - 1, iy - 1] = l  # using root convention for index
            print(
                cut_map[ix - 1, iy - 1, :],
                "limit",
                l,
                "sig",
                s,
                "bkg",
                b,
                "uncertainty_bkg",
                b_err,
            )
            h_dict["common"]["limit"].SetBinContent(ix, iy, limit[ix - 1, iy - 1])

            is_closed = closure_mask_img[ix - 1, iy - 1]
            if is_closed == 1:
                h_dict["common"]["masked_limit"].SetBinContent(
                    ix, iy, limit[ix - 1, iy - 1]
                )
            else:
                h_dict["common"]["masked_limit"].SetBinContent(ix, iy, 0)

    # scan near lowest valid limit
    mask = (limit != -1) & (limit != 0)
    mask_limit = np.where(mask, limit, 99)
    idx1, idx2 = np.unravel_index(np.argmin(mask_limit), limit.shape)
    print("max limit idx", idx1, idx2, cut_map[idx1, idx2, :], limit[idx1, idx2])

    # switch idx to rdf convention
    idx1 += 1
    idx2 += 1
    for ix in range(idx1 - space + 1, idx1 + space - 1):
        for iy in range(idx2 - space + 1, idx2 + space - 1):
            if ix > nbin1 or iy > nbin2:
                continue
            s = h_dict["sig"]["value_D"].GetBinContent(ix, iy)
            b = h_dict["bkg"]["pred"].GetBinContent(ix, iy)
            b_err = h_dict["bkg"]["total_err"].GetBinContent(ix, iy)
            print(s, b)
            is_closed = closure_mask_img[ix - 1, iy - 1]
            if s > 0 and b > 0 and limit[ix - 1, iy - 1] == 0 and is_closed:
                l = run_combine(
                    sig=s, bkg=b, uncertainty_bkg=b_err, obs=b, print_datacard=False
                )["m"]
            elif limit[ix - 1, iy - 1] != 0:
                l = limit[ix - 1, iy - 1]
            else:
                l = -1
            limit[ix - 1, iy - 1] = l
            print(cut_map[ix - 1, iy - 1, :], "limit", l)
            h_dict["common"]["limit"].SetBinContent(ix, iy, limit[ix - 1, iy - 1])

            is_closed = closure_mask_img[ix - 1, iy - 1]
            if is_closed == 1:
                h_dict["common"]["masked_limit"].SetBinContent(
                    ix, iy, limit[ix - 1, iy - 1]
                )
            else:
                h_dict["common"]["masked_limit"].SetBinContent(ix, iy, 0)

    # this is skipped because run combine limit has included bkg uncert
    # #scan near highest limit wwithin closure
    # mask = (closure_mask) & (limit != -1) & (limit != 0)
    # mask_limit = np.where(mask,limit,99)
    # idx1, idx2 =  np.unravel_index(np.argmin(mask_limit),limit.shape)
    # print("max limit idx in closure",idx1,idx2,cut_map[idx1,idx2,:],limit[idx1,idx2])

    # #switch idx to rdf convention
    # idx1 +=1
    # idx2 +=1
    # for ix in range(idx1-space+1, idx1+space-1):
    #     for iy in range(idx2-space+1, idx2+space-1):
    #         if ix>nbin1 or iy>nbin2: continue
    #         s = h_dict['sig']['value_D'].GetBinContent(ix,iy)
    #         b = h_dict['bkg']['pred'].GetBinContent(ix,iy)
    #         b_err = h_dict['bkg']['total_err'].GetBinContent(ix,iy)
    #         print(s,b)
    #         is_closed = closure_mask_img[ix-1,iy-1]
    #         if s>0 and b>0 and limit[ix-1,iy-1]==0 and is_closed:
    #             l = run_combine(sig=s,bkg=b,uncertainty_bkg=b_err,obs=b,print_datacard=False)["m"]
    #         elif limit[ix-1,iy-1]!=0:
    #             l =limit[ix-1,iy-1]
    #         else:
    #             l = -1
    #         limit[ix-1,iy-1] = l
    #         print(cut_map[ix-1,iy-1,:],'limit',l)
    #         h_dict['common']['limit'].SetBinContent(ix,iy,limit[ix-1,iy-1])

    #         is_closed = closure_mask_img[ix-1,iy-1]
    #         if is_closed ==1:
    #             h_dict['common']['masked_limit'].SetBinContent(ix,iy,limit[ix-1,iy-1])
    #         else:
    #             h_dict['common']['masked_limit'].SetBinContent(ix,iy,0)

    h_dict["common"]["limit"].Write()
    h_dict["common"]["masked_limit"].Write()
    tfile.Close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_name",
        "-n",
        default="all",
        help="all to run every report, else run the ML_output",
    )
    parser.add_argument(
        "--skip_limit", action="store_true", default=False, help="skip limit"
    )
    parser.add_argument(
        "--best_epoch",
        action="store_true",
        default=False,
        help="check only the best epoch",
    )
    args = parser.parse_args()
    ML_names = args.input_name
    # ABCD_output_dict = read_config(double_training_result_path)
    ABCD_output_dict = read_config(
        "/home/users/pyli/projects/vbsvvh_utils/configs/ABCDnet/train_result_paths_double.yaml"
    )
    # ABCD_output_dict = read_config('/home/users/pyli/projects/vbsvvh_utils/configs/ABCDnet/train_result_paths_double2.yaml') # for min input

    var_dict = {
        key: [f"{key}_score1", f"{key}_score2"]
        for key in [f"ep{i}" for i in range(50, 3050, 50)]
    }
    if args.best_epoch:
        var_dict = {"best_epoch": ["best_epoch_score1", "best_epoch_score2"]}

    if ML_names == "all":
        for ML_name in ABCD_output_dict.keys():
            for ep, varpair in var_dict.items():
                t_start = timeit.default_timer()
                print("ML_name:", ML_name)
                main(
                    ML_name,
                    varpair[0],
                    varpair[1],
                    extra=ep,
                    skip_limit=args.skip_limit,
                )
                t_end = timeit.default_timer()
                print(f"finish a round with time {t_end- t_start:.1f}s")
                # try:
                #     main(ML_name,varpair[0],varpair[1],extra=ep,skip_limit=args.skip_limit)
                # except Exception as e:
                #     print(f"{e} for {ML_name} (probably) {varpair} failed. skipping")

    else:
        main(
            ML_names,
            var1="abcdnet_score1",
            var2="abcdnet_score2",
            skip_limit=args.skip_limit,
        )
