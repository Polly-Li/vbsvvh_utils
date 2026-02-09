"""
1. hbkg, hsig, hdata + profile
2. abcd+pred in full region (0,1)x(0,1) for sig, bkg
3. abcd+pred in sub region x_half (0,0.5)x(0,1) for bkg, data
4. abcd+pred in sub region y_half (0,1)x(0,0.5) for bkg, data
5. abcd prediction for sig, data

for 2~5, need
exact number for each region, (yield + err)
2dplot + overlay with number,
2dplot + overlay with profile
"""

import math
import os
from array import array

import ROOT

from combine_utils.run_combine import run_combine, run_combine_abcd

"""
use as 
run_combine_abcd(sig, bkg,uncertainty_sig, uncertainty_bkg, observation=None,
                     ordering=['sig_region','B','C','D'], #use combine_abcd_ordering defined below
                     print_datacard=True): #no need to specify
"""
combine_abcd_ordering = ["D", "C", "B", "sig_region"]  # need for changing convention
from utils.common_utils import print_table

setx = 38
sety = 34

# ============================================================
# Global configuration
# ============================================================

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch/result_4batch_best_epoch_fix.root"

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_drop_high_weight/result_4batch_best_epoch_drop_high_weight.root"
# OUTPUT_DIR = './output/useful_plots_no_high_weight/'

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_data_blinded_tight/result_4batch_reweighted_hasvbs_allbkg.root"
# OUTPUT_DIR = './output/useful_plots_hasvbs_reweighting_qcd/'
# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_data_blinded_tight/result_4batch_reweighted_hasvbs_qcd.root"

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_drop_high_weight/result_4batch_reweighted_hasvbs_allbkg.root"
# OUTPUT_DIR = './output/useful_plots_nohighweights_reweighting_hasvbs_allbkg/'

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_drop_high_weight/result_4batch_reweighted_hasvbs_qcd.root"

# INPUT_ROOT_FILE = "output/overtrain_study/4batch_reweighted_data_blinded_tight/result_4batch_reweighted_best_epoch.root"
# OUTPUT_DIR = './output/useful_plots_nohighweights_reweighting_hasvbs_qcd/'

basepath = "/home/users/pyli/projects/vbsvvh_utils/output"
#INPUT_ROOT_FILE = f"/home/users/pyli/projects/vbsvvh_utils/output/pt300_backup/weight_allnormed_data_blinded_tight/result_weight_allnormed_best_epoch.root"
#INPUT_ROOT_FILE = '/home/users/pyli/projects/vbsvvh_utils/output/pt300_backup/noweight_data_blinded_tight/result_noweight_best_epoch.root'
#INPUT_ROOT_FILE ='/home/users/pyli/projects/vbsvvh_utils/output/pt300_backup/MCweight_data_blinded_tight/result_MCweight_best_epoch.root'
INPUT_ROOT_FILE = '/home/users/pyli/projects/vbsvvh_utils/output/pt300/no_norm_data_blinded/result_no_norm_best_epoch.root'
print(INPUT_ROOT_FILE)
# INPUT_ROOT_FILE = f"{basepath}/pt300_backup/noweight_data_blinded_tight/result_noweight_best_epoch.root"
# INPUT_ROOT_FILE = f"{basepath}/pt300_backup/weight_allnormed_data_blinded_tight/result_weight_allnormed_best_epoch.root"

folder_name = os.path.basename(os.path.dirname(INPUT_ROOT_FILE))
filename = os.path.basename(INPUT_ROOT_FILE)
# root_with_data = (
#     f"{basepath}/pt300/{folder_name}/{filename}"  # <--  external data file
# )

FONT_SIZE = 0.045  # controls axis, legend, title (even if unused)
# fixed_edge = (int(0.68*50+1),int(0.62*50+1))
fixed_edge = False
MAIN_OUT_DIR = "./output/abcd_result_plot/"
OUTPUT_DIR = MAIN_OUT_DIR + os.path.basename(os.path.dirname(INPUT_ROOT_FILE))
print(OUTPUT_DIR)

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.gStyle.SetPaintTextFormat(".3g")
nbin_cutx = setx
nbin_cuty = sety
print(f"using set bin: {setx},{sety} = {(setx-1)*0.02},{(sety-1)*0.02}")

# ============================================================
# Input root structure
# ============================================================

hist_dict = {
    # all have the same binning
    "hbkg": "dist2D/hbkg_yield",  # has errorbar
    "hsig": "dist2D/hsig_yield",  # has errorbar
    "hdata": "dist2D/hdata",  # no errors, use poisson instead
    "limit": "limit",
}


# ============================================================
# Helpers
# ============================================================
def get_integral(h, nx_low, nx_up, ny_low, ny_up):
    val = 0.0
    err2 = 0.0
    for ix in range(nx_low, nx_up + 1):
        for iy in range(ny_low, ny_up + 1):
            v = h.GetBinContent(ix, iy)
            e = h.GetBinError(ix, iy)
            val += v
            err2 += e * e
    return val, math.sqrt(err2)


def get_4bin_yield(h, xbins, ybins):
    x_low, nx, x_up = xbins
    y_low, ny, y_up = ybins
    A, errA = get_integral(h, x_low, nx - 1, y_low, ny - 1)
    B, errB = get_integral(h, nx, x_up + 1, y_low, ny - 1)
    C, errC = get_integral(h, x_low, nx - 1, ny, y_up + 1)
    D, errD = get_integral(h, nx, x_up + 1, ny, y_up + 1)

    return [A, B, C, D], [errA, errB, errC, errD]


def produce_4bin_hist(h_base, xbins, ybins):
    """
    Produce a 2x2 TH2 histogram where each bin contains the
    sum of h_base in that quadrant, using get_4bin_yield to
    get the exact yield.

    Parameters:
        h_base: TH2 histogram
        xbins: [x_low, x_cut, x_up]  # indices for get_4bin_yield
        ybins: [y_low, y_cut, y_up]  # indices for get_4bin_yield

    Returns:
        h4: TH2F 2x2 histogram with bin contents and errors
    """
    # First get the yields and errors
    yields, errs = get_4bin_yield(h_base, xbins, ybins)

    # Build the 2x2 histogram
    x_edges = [i * 0.02 for i in xbins]  # placeholder, will match plotting
    y_edges = [i * 0.02 for i in ybins]  # placeholder, will match plotting

    h4 = ROOT.TH2F(
        h_base.GetName() + "_4bin", "", 2, array("d", x_edges), 2, array("d", y_edges)
    )
    h4.Sumw2()

    # Fill bins with the yields
    for i in range(2):
        for j in range(2):
            idx = i * 2 + j  # mapping: 0:A(1,1),1:B(2,1),2:C(1,2),3:D(2,2)
            # But ROOT bin indices: binx=1,2 ; biny=1,2
            if idx == 0:  # A
                binx, biny = 1, 1
            elif idx == 1:  # B
                binx, biny = 2, 1
            elif idx == 2:  # C
                binx, biny = 1, 2
            else:  # D
                binx, biny = 2, 2

            h4.SetBinContent(binx, biny, yields[idx])
            h4.SetBinError(binx, biny, errs[idx])

    return h4


def profileX_rebin(hbase, rebinning=10):
    prof = hbase.ProfileX()
    prof.Rebin(rebinning)
    return prof


def profileY_rebin(hbase, rebinning=10):
    prof = hbase.ProfileY()
    prof.Rebin(rebinning)
    return prof


def save_canvas(canvas, outname):
    canvas.SaveAs(outname + ".png")
    canvas.SaveAs(outname + ".pdf")


def get_ABCD_prediction(yields, errs):
    prediction = yields[1] * yields[2] / yields[0] if yields[0] != 0 else -1
    variance = sum(
        [(errs[i] / yields[i]) ** 2 if yields[i] != 0 else 0 for i in [0, 1, 2]]
    )
    error = prediction * math.sqrt(variance)
    return prediction, error


def draw_2d_with_overlay(h2d, h4, profx, profy, outname, nx=None, ny=None):
    c = ROOT.TCanvas("c_" + outname, "", 800, 700)
    h2d.Draw("COLZ")
    if h4:
        h4.SetFillStyle(0)
        h4.SetLineColor(ROOT.kBlack)
    if profx:
        profx.SetLineWidth(3)
        profx.SetLineColor(ROOT.kMagenta)
        profx.Draw("SAME")
    if profy:
        gpy = profileY_to_graph(profy)
        gpy.SetLineWidth(2)
        gpy.SetMarkerStyle(0)
        gpy.SetMarkerColor(ROOT.kOrange + 7)
        gpy.SetLineColor(ROOT.kOrange + 7)
        gpy.Draw("P SAME")

    if h4:
        h4.Draw("TEXT SAME")
    save_canvas(c, outname)
    c.Close()
    c2 = ROOT.TCanvas("c_h4test" + outname, "", 800, 700)
    h4.Draw("")
    h4.Draw("TEXT SAME")
    save_canvas(c2, outname + "testh4")


def profileY_to_graph(profy):
    g = ROOT.TGraphErrors()
    ip = 0

    ax = profy.GetXaxis()  # this is the Y axis of the original TH2

    for i in range(1, profy.GetNbinsX() + 1):
        if profy.GetBinEntries(i) <= 0:
            continue

        y = ax.GetBinCenter(i)
        ey = ax.GetBinWidth(i) * 0.5

        x = profy.GetBinContent(i)
        ex = profy.GetBinError(i)

        g.SetPoint(ip, x, y)
        g.SetPointError(ip, ex, ey)
        ip += 1

    return g


import os

import matplotlib.pyplot as plt
import numpy as np


def draw_ABCD_barchart(
    yields, errs, title, outname, labels=["A", "B", "C", "D", "pred."], isSig=False
):
    """
    Draw a 5-bin ABCD + prediction bar chart with matplotlib

    Parameters:
        yields: list of 5 floats
        errs: list of 5 floats
        title: str, plot title
        outname: str, full path without extension
        labels: list of 5 strings for x-axis
    """
    assert len(yields) == 5
    assert len(errs) == 5
    assert len(labels) == 5
    if isSig:
        yields = yields[0:-1]
        errs = errs[0:-1]
        labels = labels[0:-1]

    fig, ax = plt.subplots(figsize=(7, 6))
    x = np.arange(len(yields))

    bars = ax.bar(x, yields, yerr=errs)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Yield", fontsize=14)
    ax.set_xlabel("Region", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    # save both png and pdf
    plt.savefig(outname + ".png")
    plt.savefig(outname + ".pdf")
    plt.close()


def zoom_hist(hbase, xrange, yrange):
    """
    Return a copy of hbase with x and y axis ranges set to xrange and yrange.
    The binning and all bin contents stay unchanged.

    Parameters:
        hbase: ROOT.TH2 histogram
        xrange: [xmin, xmax] to display
        yrange: [ymin, ymax] to display

    Returns:
        hzoom: new TH2 histogram (clone) with zoomed axis
    """
    hzoom = hbase.Clone(hbase.GetName() + "_zoom")
    hzoom.GetXaxis().SetRangeUser(xrange[0], xrange[1])
    hzoom.GetYaxis().SetRangeUser(yrange[0], yrange[1])
    return hzoom


# ============================================================
# Main functionalities
# ============================================================


def main():
    # get each hist
    # get lowest positive limit bin = best_cuts
    # get (2) with best_cuts
    # get (3),(4) with cut at (0.25,0.5)=(13,25) and (0.5,0.25)=(25,13) respectively
    # get (5) with best_cuts return 0 if __name__ == "__main__": main()

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    # --------------------------------------------------------
    # Open MC/template ROOT file
    # --------------------------------------------------------
    f = ROOT.TFile.Open(INPUT_ROOT_FILE)
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open MC ROOT file: {INPUT_ROOT_FILE}")

    hbkg = f.Get(hist_dict["hbkg"])
    hsig = f.Get(hist_dict["hsig"])

    if not hbkg or not hsig:
        raise RuntimeError("Failed to load hbkg or hsig from MC file")

    # --------------------------------------------------------
    # Open DATA ROOT file
    # --------------------------------------------------------
    # f_data = ROOT.TFile.Open(root_with_data)
    # if not f_data or f_data.IsZombie():
    #     raise RuntimeError(f"Cannot open DATA ROOT file: {root_with_data}")

    # hdata = f_data.Get(hist_dict["hdata"])
    # if not hdata:
    #     raise RuntimeError("Failed to load hdata from DATA file")
    
    hdata = f.Get(hist_dict["hdata"])
    hlim = f.Get(hist_dict["limit"])
    bkg_corr = hbkg.GetCorrelationFactor()
    print("bkg corr", bkg_corr)

    # --------------------------------------------------------
    # Find best cuts from limit histogram
    # --------------------------------------------------------
    min_val = float("inf")
    bestlim_nx = bestlim_ny = None
    for ix in range(15, hlim.GetNbinsX() + 1):
        for iy in range(15, hlim.GetNbinsY() + 1):
            v = hlim.GetBinContent(ix, iy)
            if v > 0 and v < min_val:
                min_val = v
                bestlim_nx, bestlim_ny = ix, iy
    # bestlim_nx, bestlim_ny = setx, sety

    print(f"best limit {min_val} at ({bestlim_nx}, {bestlim_ny})")

    if fixed_edge:
        bestlim_nx, bestlim_ny = fixed_edge
    print(
        f'Using cut at bin ({bestlim_nx}, {bestlim_ny}) = {(bestlim_nx-1)*0.02},{(bestlim_ny-1)*0.02}")'
    )

    # --------------------------------------------------------
    # (2) Full region ABCD for sig, bkg
    # --------------------------------------------------------
    result_table_header = ["sample", "A", "B", "C", "D", "pred."]

    print("full reg ABCD result")
    results = []

    for tag, h in [("sig", hsig), ("bkg", hbkg)]:
        yields, errs = get_4bin_yield(h, [0, bestlim_nx, 50], [0, bestlim_ny, 50])

        pred, pred_err = get_ABCD_prediction(yields, errs)

        h4 = produce_4bin_hist(h, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
        profx = profileX_rebin(h)
        profy = profileY_rebin(h)

        draw_2d_with_overlay(
            h,
            h4,
            profx,
            profy,
            os.path.join(OUTPUT_DIR, f"{tag}_full"),
            nx=bestlim_nx,
            ny=bestlim_ny,
        )
        results.append([tag] + yields + [pred])
        results.append([f"{tag}_err"] + errs + [pred_err])
        if tag == "sig":
            sig_yields = yields
            sig_err = errs
        if tag == "bkg":
            bkg_yields = yields
            bkg_err = errs

        draw_ABCD_barchart(
            yields=yields + [pred],
            errs=errs + [pred_err],
            title=tag,
            outname=os.path.join(OUTPUT_DIR, f"{tag}_ABCDbar.png"),
            isSig=(tag == "sig"),
        )

    l = run_combine_abcd(
        sig=sig_yields,
        bkg=bkg_yields,
        uncertainty_sig=sig_err,
        uncertainty_bkg=bkg_err,
        observation=None,
        ordering=combine_abcd_ordering,
        print_datacard=False,
        isdata=False,
    )
    print("sig-bkgMC limit:")
    print(l)
    print("sig, bkg")
    # print(sig_yields)
    # print(bkg_yields)

    # limits = run_combine(results[0][4],results[2][5],results[3][5])
    print_table(results, header=result_table_header)

    h4_bkg = produce_4bin_hist(hbkg, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
    draw_2d_with_overlay(
        hbkg,
        h4_bkg,
        profx=None,
        profy=None,
        outname=os.path.join(OUTPUT_DIR, f"bkg_2d"),
    )

    ## custom cut

    print("custom ABCD result")
    results = []

    for tag, h in [("sig", hsig), ("bkg", hbkg)]:
        yields, errs = get_4bin_yield(h, [0, setx, 50], [0, sety, 50])

        pred, pred_err = get_ABCD_prediction(yields, errs)

        h4 = produce_4bin_hist(h, [0, setx, 50], [0, sety, 50])
        profx = profileX_rebin(h)
        profy = profileY_rebin(h)

        draw_2d_with_overlay(
            h,
            h4,
            profx,
            profy,
            os.path.join(OUTPUT_DIR, f"{tag}_custom"),
            nx=setx,
            ny=sety,
        )
        results.append([tag] + yields + [pred])
        results.append([f"{tag}_err"] + errs + [pred_err])
        if tag == "sig":
            sig_yields = yields
            sig_err = errs
        if tag == "bkg":
            bkg_yields = yields
            bkg_err = errs

        # draw_ABCD_barchart(
        #     yields=yields+[pred],
        #     errs=errs+[pred_err],
        #     title=tag,
        #     outname=os.path.join(OUTPUT_DIR, f"set_{tag}_ABCDbar.png"),isSig=(tag=='sig')
        # )

    l = run_combine_abcd(
        sig=sig_yields,
        bkg=bkg_yields,
        uncertainty_sig=sig_err,
        uncertainty_bkg=bkg_err,
        observation=None,
        ordering=combine_abcd_ordering,
        print_datacard=False,
        isdata=False,
    )
    print("sig-bkgMC custom limit:")
    print(l)
    print("sig, bkg")
    print_table(results, header=result_table_header)

    # bestlim_nx= setx
    # bestlim_ny= sety

    # limits = run_combine(results[0][4],results[2][5],results[3][5])
    # print_table(results,header=result_table_header)
    # print(limits)

    # h4_bkg = produce_4bin_hist(hbkg, [0,bestlim_nx,50], [0,bestlim_ny,50])
    # draw_2d_with_overlay(
    #         hbkg, h4_bkg,
    #         profx=None,
    #         profy=None,
    #         outname=os.path.join(OUTPUT_DIR, f"bkg_2d_set"),
    #     )

    # --------------------------------------------------------
    # (3) x-half region (0,0.5)x(0,1) for bkg, data
    # --------------------------------------------------------
    print("sub reg X ABCD result")
    nx_xhalf = 13  # int((nbin_cutx+1)/2) #13
    ny_xhalf = 25

    results = []
    for tag, h in [("bkg", hbkg), ("data", hdata)]:
        h_temp = zoom_hist(h, [0, 0.5], [0, 1])
        yields, errs = get_4bin_yield(h, [0, nx_xhalf, 25], [0, ny_xhalf, 50])
        pred, pred_err = get_ABCD_prediction(yields, errs)

        h4 = produce_4bin_hist(h, [0, nx_xhalf, 25], [0, ny_xhalf, 50])
        draw_2d_with_overlay(
            h_temp,
            h4,
            profx=None,
            profy=None,
            outname=os.path.join(OUTPUT_DIR, f"{tag}_xhalf"),
            nx=nx_xhalf,
            ny=ny_xhalf,
        )
        results.append([tag] + yields + [pred])
        results.append([f"{tag}_err"] + errs + [pred_err])
        draw_ABCD_barchart(
            yields=yields + [pred],
            errs=errs + [pred_err],
            title=tag,
            outname=os.path.join(OUTPUT_DIR, f"{tag}_ABCDbar_subregX.png"),
        )

        profx_temp = profileX_rebin(h_temp)
        profy_temp = profileX_rebin(h_temp)
        draw_2d_with_overlay(
            h_temp,
            h4,
            profx_temp,
            profy_temp,
            os.path.join(OUTPUT_DIR, f"{tag}_xhalf_profile"),
            nx=bestlim_nx,
            ny=bestlim_ny,
        )
    print_table(results, header=result_table_header)

    # --------------------------------------------------------
    # (4) y-half region (0,1)x(0,0.5) for bkg, data
    # --------------------------------------------------------
    print("sub reg Y ABCD result")
    nx_yhalf = 25
    ny_yhalf = 13  # int((nbin_cutx+1)/2) #13

    results = []
    for tag, h in [("bkg", hbkg), ("data", hdata)]:
        h_temp = zoom_hist(h, [0, 1], [0, 0.5])
        yields, errs = get_4bin_yield(h, [0, nx_yhalf, 50], [0, ny_yhalf, 25])
        pred, pred_err = get_ABCD_prediction(yields, errs)

        h4 = produce_4bin_hist(h, [0, nx_yhalf, 50], [0, ny_yhalf, 25])
        draw_2d_with_overlay(
            h_temp,
            h4,
            profx=None,
            profy=None,
            outname=os.path.join(OUTPUT_DIR, f"{tag}_yhalf"),
            nx=nx_yhalf,
            ny=ny_yhalf,
        )
        results.append([tag] + yields + [pred])
        results.append([f"{tag}_err"] + errs + [pred_err])
        draw_ABCD_barchart(
            yields=yields + [pred],
            errs=errs + [pred_err],
            title=tag,
            outname=os.path.join(OUTPUT_DIR, f"{tag}_ABCDbar_subregY.png"),
        )
        profx_temp = profileX_rebin(h_temp)
        profy_temp = profileX_rebin(h_temp)
        draw_2d_with_overlay(
            h_temp,
            h4,
            profx_temp,
            profy_temp,
            os.path.join(OUTPUT_DIR, f"{tag}_yhalf_profile"),
            nx=bestlim_nx,
            ny=bestlim_ny,
        )
    print_table(results, header=result_table_header)

    # --------------------------------------------------------
    # (5) ABCD prediction for sig, data using best cuts
    # --------------------------------------------------------
    print("sig-data full reg ABCD result")
    sig, sig_err = get_4bin_yield(hsig, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
    data, data_err = get_4bin_yield(hdata, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
    sig_pred, sig_pred_err = get_ABCD_prediction(sig, sig_err)
    data_pred, data_pred_err = get_ABCD_prediction(data, data_err)

    results = []
    results.append(["sig"] + sig + [sig_pred])
    results.append(["sig_err"] + sig_err + [sig_pred_err])
    results.append(["data"] + data + [data_pred])
    results.append(["data_err"] + data_err + [data_pred_err])
    print_table(results, header=result_table_header)
    draw_ABCD_barchart(
        yields=data + [data_pred],
        errs=data_err + [data_pred_err],
        title="data",
        outname=os.path.join(OUTPUT_DIR, f"data_ABCDbar.png"),
    )
    h4_sig = produce_4bin_hist(hsig, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
    draw_2d_with_overlay(
        hsig,
        h4_sig,
        profx=None,
        profy=None,
        outname=os.path.join(OUTPUT_DIR, f"sig_2d"),
    )
    h4_data = produce_4bin_hist(hdata, [0, bestlim_nx, 50], [0, bestlim_ny, 50])
    draw_2d_with_overlay(
        hdata,
        h4_data,
        profx=None,
        profy=None,
        outname=os.path.join(OUTPUT_DIR, f"data_2d"),
    )

    # limits = run_combine(sig[3],data_pred,data_pred_err)
    # print(limits)
    print(sig)
    from combine_utils.run_combine import build_abcd_card
    print(build_abcd_card(
        sig=sig,
        bkg=data,
        uncertainty_sig=sig_err,
        uncertainty_bkg=data_err,
        observation=None,
        ordering=combine_abcd_ordering,
        isdata=True,
    )
    )


    l = run_combine_abcd(
        sig=sig,
        bkg=data,
        uncertainty_sig=sig_err,
        uncertainty_bkg=data_err,
        observation=None,
        ordering=combine_abcd_ordering,
        print_datacard=True,
        isdata=True,
    )
    print("sig-data limit")
    print(l)

    f.Close()

    print(
        f'Used cut at bin ({bestlim_nx}, {bestlim_ny}) = {(bestlim_nx-1)*0.02},{(bestlim_ny-1)*0.02}")'
    )


if __name__ == "__main__":
    main()
