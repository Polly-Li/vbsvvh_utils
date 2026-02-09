import ROOT
import os

ROOT.gROOT.SetBatch(True)
from configs.paths import ntuple_file
from utils.rdf_handling import apply_filters
from configs.rdf_project_name import get_project_filter
from configs.rdf_sample_names import years
# -------------------------
# Input files
# -------------------------

basic_sel = {
    'bkg_files':[f"/data/userdata/pyli/projects/VVHjj/outputs/reweighted_event/{year}_bkg_reweighted_basic.root" for year in years],
    'basic_event_filters':get_project_filter('MET_basicsel'),
}

objsel = {
    'bkg_files':[f"/data/userdata/pyli/projects/VVHjj/outputs/reweighted_event/{year}_bkg_reweighted_objsel.root" for year in years],
    'basic_event_filters':get_project_filter('MET_objsel'),
}
testing_sets = {
    'has_vbs':basic_sel,
    'objsel':objsel,
}

data_files=[ntuple_file[(sample_year,'data')] for sample_year in years]
tree_name = "Events"
# -------------------------
# Plot configuration
# -------------------------
plots = [
    ("MET_pt_to800.png",  50, 0, 800),
    ("MET_pt_to1600.png", 50, 0, 1600),
]

var = "Met_pt"

bkg_weights = [
    ("weight", "Bkg nominal", ROOT.kBlack),
    ("reweighting_weight", "Bkg reweighted", ROOT.kRed),
    ("reweighting_weight_qcd", "Bkg QCD reweighted", ROOT.kBlue),
]

data_weight = "weight"


# -------------------------
# Helper: build histogram
# -------------------------
def make_hist(df, name, nbins, xmin, xmax, var, weight):
    model = ROOT.RDF.TH1DModel(name, "", nbins, xmin, xmax)
    h = df.Histo1D(model, var, weight)
    h.Sumw2()
    return h


# -------------------------
# Main plotting
# -------------------------
for key,setting in testing_sets.items():
    bkg_files = setting['bkg_files']
    basic_event_filters = setting['basic_event_filters']

    df_bkg  = ROOT.RDataFrame(tree_name, bkg_files)
    df_data = ROOT.RDataFrame(tree_name, data_files)
    df_data = apply_filters(df_data,basic_event_filters)
    df_bkg = apply_filters(df_bkg,basic_event_filters)
    for outname, nbins, xmin, xmax in plots:

        # --- canvas with pads
        canvas = ROOT.TCanvas("c", "", 800, 800)

        pad_top = ROOT.TPad("pad_top", "", 0, 0.3, 1, 1.0)
        pad_bot = ROOT.TPad("pad_bot", "", 0, 0.0, 1, 0.3)

        pad_top.SetBottomMargin(0.02)
        pad_bot.SetTopMargin(0.05)
        pad_bot.SetBottomMargin(0.35)

        pad_top.Draw()
        pad_bot.Draw()

        # =====================
        # TOP PAD: Bkg + Data
        # =====================
        pad_top.cd()

        leg = ROOT.TLegend(0.55, 0.65, 0.88, 0.88)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)

        hists_bkg = []

        for weight, label, color in bkg_weights:
            h = make_hist(
                df_bkg,
                f"h_bkg_{weight}_{xmax}",
                nbins, xmin, xmax,
                var, weight
            )
            h.SetLineColor(color)
            h.SetLineWidth(2)
            h.SetStats(0)

            hists_bkg.append(h)
            leg.AddEntry(h.GetPtr(), label, "l")

        h_data = make_hist(
            df_data,
            f"h_data_{xmax}",
            nbins, xmin, xmax,
            var, "weight"
        )
        h_data.SetMarkerStyle(20)
        h_data.SetMarkerSize(1.0)
        h_data.SetLineColor(ROOT.kBlack)
        h_data.SetStats(0)

        leg.AddEntry(h_data.GetPtr(), "Data", "lep")

        max_y = max([h.GetMaximum() for h in hists_bkg + [h_data]])
        hists_bkg[0].SetMaximum(1.4 * max_y)
        hists_bkg[0].GetYaxis().SetTitle("Events")

        hists_bkg[0].Draw("hist")
        for h in hists_bkg[1:]:
            h.Draw("hist same")
        h_data.Draw("E same")

        leg.Draw()

        # =====================
        # BOTTOM PAD: Ratio reweighted / nominal
        # =====================
        pad_bot.cd()
        h_ratio = h_data.GetPtr().Clone(f"h_ratio_{xmax}")
        h_ratio.Divide(hists_bkg[0].GetPtr())
        h_ratio.SetLineColor(ROOT.kBlack)
        h_ratio.SetMarkerColor(ROOT.kBlack)
        h_ratio.SetMarkerStyle(20)
        h_ratio.SetStats(0)

        h_ratio_rw = h_data.GetPtr().Clone(f"h_ratio_rw_{xmax}")
        h_ratio_rw.Divide(hists_bkg[1].GetPtr())
        h_ratio_rw.SetLineColor(ROOT.kRed)
        h_ratio_rw.SetMarkerColor(ROOT.kRed)
        h_ratio_rw.SetMarkerStyle(20)
        h_ratio_rw.SetStats(0)

        h_ratio_qcd = h_data.GetPtr().Clone(f"h_ratio_qcd_{xmax}")
        h_ratio_qcd.Divide(hists_bkg[2].GetPtr())
        h_ratio_qcd.SetLineColor(ROOT.kBlue)
        h_ratio_qcd.SetMarkerColor(ROOT.kBlue)
        h_ratio_qcd.SetMarkerStyle(21)
        h_ratio_qcd.SetStats(0)

        # format axes
        for h in [h_ratio_rw, h_ratio_qcd]:
            h.GetYaxis().SetTitle("Reweight / nominal")
            h.GetXaxis().SetTitle("MET p_{T} [GeV]")
            h.GetYaxis().SetNdivisions(505)
            h.GetYaxis().SetTitleSize(0.10)
            h.GetYaxis().SetLabelSize(0.08)
            h.GetYaxis().SetTitleOffset(0.45)
            h.GetXaxis().SetTitleSize(0.12)
            h.GetXaxis().SetLabelSize(0.10)
            h.SetMinimum(0.5)
            h.SetMaximum(1.5)

        h_ratio_rw.Draw("E")
        h_ratio_qcd.Draw("E same")
        h_ratio.Draw("E same")

        # unity line
        line = ROOT.TLine(xmin, 1.0, xmax, 1.0)
        line.SetLineStyle(2)
        line.SetLineColor(ROOT.kGray + 2)
        line.Draw()
        # legend for ratio
        leg_ratio = ROOT.TLegend(0.55, 0.7, 0.88, 0.88)
        leg_ratio.SetBorderSize(0)
        leg_ratio.SetFillStyle(0)
        leg_ratio.AddEntry(h_ratio_rw, "Reweighted", "lep")
        leg_ratio.AddEntry(h_ratio_qcd, "QCD Reweighted", "lep")
        leg_ratio.Draw()

        # =====================
        canvas.SaveAs(key+outname)
        print(f"Saved {outname}")