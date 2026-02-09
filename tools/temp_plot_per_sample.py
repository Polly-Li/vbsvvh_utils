import math
import os
from array import array

import ROOT

from combine_utils.run_combine import run_combine, run_combine_abcd
from utils.common_utils import print_dict_table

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

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_data_blinded_tight/result_4batch_reweighted_best_epoch_hasvbs_reweighted_allbkg.root"
# OUTPUT_DIR = './output/useful_plots_hasvbs_reweighting_allbkg/per_sample/'
# INPUT_ROOT_FILE = '/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch/result_4batch_best_epoch_fix.root'
# OUTPUT_DIR = './output/useful_plots/per_sample/'

# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_drop_high_weight/result_4batch_reweighted_hasvbs_allbkg.root"
# OUTPUT_DIR = './output/useful_plots_nohighweights_reweighting_hasvbs_allbkg/'
# INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/overtrain_study/4batch_reweighted_drop_high_weight/result_4batch_reweighted_hasvbs_qcd.root"
INPUT_ROOT_FILE = "/home/users/pyli/projects/vbsvvh_utils/output/pt300_backup/weight_allnormed_data_blinded_tight/result_weight_allnormed_best_epoch.root"
MAIN_OUT_DIR = "./output/abcd_result_plot/"
OUTPUT_DIR = (
    MAIN_OUT_DIR + os.path.basename(os.path.dirname(INPUT_ROOT_FILE)) + "/persample"
)

FONT_SIZE = 0.045  # controls axis, legend, title (even if unused)
# fixed_edge = (int(0.68*50+1),int(0.62*50+1))
fixed_edge = False

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.gStyle.SetPaintTextFormat(".3g")
nbin_cutx = setx
nbin_cuty = sety
print(f"using set bin: {setx},{sety} = {(setx-1)*0.02},{(sety-1)*0.02}")

sig_samples = ["WWH_OS", "WWH_SS", "WZH", "ZZH"]
bkg_samples = ["ttbar", "ttx", "ST", "WJets", "ZJets", "EWK", "QCD", "Other"]

histname_dict_count = {
    sample: f"per_sample_type/{sample}_count" for sample in sig_samples + bkg_samples
}
histname_dict_yield = {
    sample: f"per_sample_type/{sample}_yield" for sample in sig_samples + bkg_samples
}

list_var = (
    ["Higgs_eta", "Higgs_phi", "Higgs_pt", "Higgs_msoftdrop"]
    + ["V1_eta", "V1_phi", "V1_pt", "V1_msoftdrop"]
    + ["vbsj1_eta", "vbsj1_phi", "vbsj1_pt", "vbsj1_m"]
    + ["vbsj2_eta", "vbsj2_phi", "vbsj2_pt", "vbsj2_m"]
    + ["Met_pt", "Met_significance", "Met_phi"]
)

histname_score1_var_correl_count_bkg = {
    var: f"best_epoch_score1_bkg_correlation/best_epoch_score1-{var}_bkg_count"
    for var in list_var
}
histname_score1_var_correl_yield_bkg = {
    var: f"best_epoch_score1_bkg_correlation/best_epoch_score1-{var}_bkg_yield"
    for var in list_var
}
histname_score2_var_correl_count_bkg = {
    var: f"best_epoch_score2_bkg_correlation/best_epoch_score2-{var}_bkg_count"
    for var in list_var
}
histname_score2_var_correl_yield_bkg = {
    var: f"best_epoch_score2_bkg_correlation/best_epoch_score2-{var}_bkg_yield"
    for var in list_var
}
histname_score1_var_correl_count_sig = {
    var: f"best_epoch_score1_sig_correlation/best_epoch_score1-{var}_sig_count"
    for var in list_var
}
histname_score1_var_correl_yield_sig = {
    var: f"best_epoch_score1_sig_correlation/best_epoch_score1-{var}_sig_yield"
    for var in list_var
}
histname_score2_var_correl_count_sig = {
    var: f"best_epoch_score2_sig_correlation/best_epoch_score2-{var}_sig_count"
    for var in list_var
}
histname_score2_var_correl_yield_sig = {
    var: f"best_epoch_score2_sig_correlation/best_epoch_score2-{var}_sig_yield"
    for var in list_var
}

# helpers


def get_integral(h):
    return h.Integral()


def get_correl(h):
    return h.GetCorrelationFactor()


def profileX_rebin(hbase, rebinning=10):
    prof = hbase.ProfileX()
    prof.Rebin(rebinning)
    return prof


def profileY_rebin(hbase, rebinning=10):
    prof = hbase.ProfileY()
    prof.Rebin(rebinning)
    return prof


def draw_2d_with_overlay(h2d, h4, profx, profy, outname, nx=None, ny=None):
    c = ROOT.TCanvas("c_" + outname, "", 800, 700)
    h2d.Draw("COLZ")
    if h4 and h4 != None:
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

    if h4 and h4 != None:
        h4.Draw("TEXT SAME")
    save_canvas(c, outname)
    c.Close()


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


def save_canvas(canvas, outname):
    canvas.SaveAs(outname + ".png")
    canvas.SaveAs(outname + ".pdf")


# main


def main():
    # get each hist
    # get lowest positive limit bin = best_cuts
    # get (2) with best_cuts
    # get (3),(4) with cut at (0.25,0.5)=(13,25) and (0.5,0.25)=(25,13) respectively
    # get (5) with best_cuts return 0 if __name__ == "__main__": main()

    bestlim_nx, bestlim_ny = setx, sety
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    f = ROOT.TFile.Open(INPUT_ROOT_FILE)
    if not f or f.IsZombie():
        raise RuntimeError("Cannot open input ROOT file")

    hists_count = {
        sample: f.Get(histname_dict_count[sample])
        for sample in histname_dict_count.keys()
    }
    hists_yield = {
        sample: f.Get(histname_dict_yield[sample])
        for sample in histname_dict_yield.keys()
    }
    output_result = {sample: None for sample in bkg_samples + sig_samples}
    h4 = None
    for sample in bkg_samples + sig_samples:
        h_count = hists_count[sample]
        profx = profileX_rebin(h_count)
        profy = profileY_rebin(h_count)
        draw_2d_with_overlay(
            h_count,
            h4,
            profx,
            profy,
            os.path.join(OUTPUT_DIR, f"{sample}_count"),
            nx=bestlim_nx,
            ny=bestlim_ny,
        )
        corr_count = h_count.GetCorrelationFactor()

        h_yield = hists_yield[sample]
        profx_yield = profileX_rebin(h_yield)
        profy_yield = profileY_rebin(h_yield)
        draw_2d_with_overlay(
            h_yield,
            h4,
            profx_yield,
            profy_yield,
            os.path.join(OUTPUT_DIR, f"{sample}_yield"),
            nx=bestlim_nx,
            ny=bestlim_ny,
        )
        corr_yield = h_yield.GetCorrelationFactor()
        count = get_integral(h_count)
        weight = get_integral(h_yield)
        output_result[sample] = [count, weight, corr_count, corr_yield]

    print("correlation")
    for values in output_result.values():
        print(values)

    print_dict_table(
        output_result, header=["sample", "count", "yield", "x-correl", "y-correl"]
    )

    h_count_bkg = f.Get("dist2D/hbkg_count")
    profx_count_bkg = profileX_rebin(h_count_bkg)
    profy_count_bkg = profileY_rebin(h_count_bkg)
    draw_2d_with_overlay(
        h_count_bkg,
        h4,
        profx_count_bkg,
        profy_count_bkg,
        os.path.join(OUTPUT_DIR, f"bkg_count"),
        nx=bestlim_nx,
        ny=bestlim_ny,
    )
    h_yield_bkg = f.Get("dist2D/hbkg_yield")
    profx_yield_bkg = profileX_rebin(h_yield_bkg)
    profy_yield_bkg = profileY_rebin(h_yield_bkg)
    draw_2d_with_overlay(
        h_yield_bkg,
        h4,
        profx_yield_bkg,
        profy_yield_bkg,
        os.path.join(OUTPUT_DIR, f"bkg_yield"),
        nx=bestlim_nx,
        ny=bestlim_ny,
    )
    h_count_sig = f.Get("dist2D/hsig_count")
    profx_count_sig = profileX_rebin(h_count_sig)
    profy_count_sig = profileY_rebin(h_count_sig)
    draw_2d_with_overlay(
        h_count_sig,
        h4,
        profx_count_sig,
        profy_count_sig,
        os.path.join(OUTPUT_DIR, f"sig_count"),
        nx=bestlim_nx,
        ny=bestlim_ny,
    )
    h_yield_sig = f.Get("dist2D/hsig_yield")
    profx_yield_sig = profileX_rebin(h_yield_sig)
    profy_yield_sig = profileY_rebin(h_yield_sig)
    draw_2d_with_overlay(
        h_yield_sig,
        h4,
        profx_yield_sig,
        profy_yield_sig,
        os.path.join(OUTPUT_DIR, f"sig_yield"),
        nx=bestlim_nx,
        ny=bestlim_ny,
    )

    bkg_score1_dependence = {var: [None, None] for var in list_var}  # count, yield
    bkg_score2_dependence = {var: [None, None] for var in list_var}
    sig_score1_dependence = {var: [None, None] for var in list_var}
    sig_score2_dependence = {var: [None, None] for var in list_var}
    for var in list_var:
        bkg_score1_count_correl = get_correl(
            f.Get(histname_score1_var_correl_count_bkg[var])
        )
        bkg_score1_yield_correl = get_correl(
            f.Get(histname_score1_var_correl_yield_bkg[var])
        )
        bkg_score2_count_correl = get_correl(
            f.Get(histname_score2_var_correl_count_bkg[var])
        )
        bkg_score2_yield_correl = get_correl(
            f.Get(histname_score2_var_correl_yield_bkg[var])
        )
        sig_score1_count_correl = get_correl(
            f.Get(histname_score1_var_correl_count_sig[var])
        )
        sig_score1_yield_correl = get_correl(
            f.Get(histname_score1_var_correl_yield_sig[var])
        )
        sig_score2_count_correl = get_correl(
            f.Get(histname_score2_var_correl_count_sig[var])
        )
        sig_score2_yield_correl = get_correl(
            f.Get(histname_score2_var_correl_yield_sig[var])
        )
        bkg_score1_dependence[var] = [bkg_score1_count_correl, bkg_score1_yield_correl]
        bkg_score2_dependence[var] = [bkg_score2_count_correl, bkg_score2_yield_correl]
        sig_score1_dependence[var] = [sig_score1_count_correl, sig_score1_yield_correl]
        sig_score2_dependence[var] = [sig_score2_count_correl, sig_score2_yield_correl]
    # print_dict_table(bkg_score1_dependence,header=['var','count','yield'])
    # print_dict_table(bkg_score2_dependence,header=['var','count','yield'])
    # print_dict_table(sig_score1_dependence,header=['var','count','yield'])
    # print_dict_table(sig_score2_dependence,header=['var','count','yield'])

    def sort_by_second_abs(d):
        outdict = {}
        for var, arr in sorted(d.items(), key=lambda x: abs(x[1][1]), reverse=True):
            outdict[var] = arr
        return outdict

    print_dict_table(
        sort_by_second_abs(bkg_score1_dependence), header=["var", "count", "yield"]
    )
    print_dict_table(
        sort_by_second_abs(bkg_score2_dependence), header=["var", "count", "yield"]
    )
    print_dict_table(
        sort_by_second_abs(sig_score1_dependence), header=["var", "count", "yield"]
    )
    print_dict_table(
        sort_by_second_abs(sig_score2_dependence), header=["var", "count", "yield"]
    )

    f.Close()


if __name__ == "__main__":
    main()
