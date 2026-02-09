import ROOT
import numpy as np
import json
import os

from utils.rdf_handling import apply_filters, save_df, read_root, get_count, get_weight
from utils.rdf_hists import bookHistogram,wrap_overflow1d
from configs.rdf_project_name import get_project_filter
from configs.rdf_sample_names import filter_sample_type,oring_sample_names

from configs.paths import ntuple_file
from configs.rdf_sample_names import years,sample_categories


from array import array

from utils.common_utils import save_dict_to_json
ROOT.gROOT.SetBatch(True)

# =========================
# CONFIG
# =========================

#VAR_NAME = "Met_pt" 
VAR_NAME = "Met_significance"
RANGE_MIN = 0
RANGE_MAX = 6000
FINE_BIN_WIDTH = 1
UNCERTAINTY_LIMIT = 0.03
OUTPUT_DIR = f"MC_reweighting/datamc_reweight_coarse/{VAR_NAME}/"
os.makedirs(OUTPUT_DIR, exist_ok=True)
output_root_file = OUTPUT_DIR+'weighting_plots.root'

BKG_FILES = [ntuple_file[(sample_year,'bkg')] for sample_year in years]
DATA_FILES = [ntuple_file[(sample_year,'data')] for sample_year in years]

selections = {
    'objsel': get_project_filter('MET_objsel'),
    'has_vbs': get_project_filter('MET_basicsel') 
}
SELECTION = 'has_vbs'

TREE_NAME = "Events"
WEIGHT_NAME = "weight"  #needed for both bkg & data for good event selection

def adaptive_binning_from_hist(
    hist_in,
    rel_uncertainty=0.1,
):
    """
    Build adaptive binning from a TH1 based on relative statistical uncertainty.

    Parameters
    ----------
    hist : ROOT.TH1
        Input histogram (must have Sumw2 enabled).
    rel_uncertainty : float
        Target relative uncertainty (error / content).

    Returns
    -------
    np.ndarray
        Array of bin edges (length = n_bins + 1).
    """

    # Ensure we are working with a proper histogram
    hist = hist_in.Clone()
    hist.Sumw2()

    xaxis = hist.GetXaxis()
    nbins = hist.GetNbinsX()

    bin_edges = [xaxis.GetXmin()]

    sum_w = 0.0
    sum_w2 = 0.0

    # Merge regular bins
    for i in range(1, nbins + 1):
        c = hist.GetBinContent(i)
        e = hist.GetBinError(i)

        sum_w += c
        sum_w2 += e * e

        if sum_w > 0 and (sum_w2 ** 0.5) / sum_w <= rel_uncertainty:
            bin_edges.append(xaxis.GetBinUpEdge(i))
            sum_w = 0.0
            sum_w2 = 0.0

    # Make sure the last edge is included
    if bin_edges[-1] < xaxis.GetXmax():
        bin_edges.append(xaxis.GetXmax())

    return bin_edges

def make_irre_hist(df, bin_edges, name, weight=None):
    bins = array('d', bin_edges)

    if weight is not None:
        h = df.Histo1D(
            (name, "", len(bins) - 1, bins),
            VAR_NAME,
            weight
        )   
    else:
        h = df.Histo1D(
            (name, "", len(bins) - 1, bins),
            VAR_NAME
        )   
    h.Sumw2()
    return h.GetValue()

def save_plot(hist, fname, ylabel,log_x=False):
    c = ROOT.TCanvas()
    hist.SetMarkerStyle(20)
    hist.SetLineWidth(2)
    hist.GetYaxis().SetTitle(ylabel)
    hist.Draw("E1")
    if log_x:
        c.SetLogx()
    c.SaveAs(os.path.join(OUTPUT_DIR, fname))
    del c

def main():
    print('var',VAR_NAME)
    #setting
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tfile_out = ROOT.TFile(output_root_file, "RECREATE")

    nbins_fine = int((RANGE_MAX - RANGE_MIN) / FINE_BIN_WIDTH)

    df_bkg = ROOT.RDataFrame(TREE_NAME, BKG_FILES)
    df_data = ROOT.RDataFrame(TREE_NAME, DATA_FILES)
    df_bkg = apply_filters(df_bkg,selections[SELECTION])
    df_data = apply_filters(df_data,selections[SELECTION])

    #calculate binning
    h_bkg_fine = bookHistogram(df_bkg,variable=VAR_NAME,ranges=[nbins_fine, RANGE_MIN, RANGE_MAX],name='h_bkg_fine',title='h_bkg_fine',weight=WEIGHT_NAME).GetValue()
    h_bkg_fine.Sumw2()

    binning = adaptive_binning_from_hist(h_bkg_fine,rel_uncertainty=UNCERTAINTY_LIMIT)
    print(len(binning),binning)
    
    #draw binned hist
    h_bkg = make_irre_hist(df_bkg, binning, "h_bkg", WEIGHT_NAME)
    h_data = make_irre_hist(df_data,binning, "h_data", WEIGHT_NAME)
    n_bkg = make_irre_hist(df_bkg, binning, "h_bkg")

    #draw correlation 
    h_corr = h_data.Clone("h_corr")
    h_corr.Sumw2()
    h_corr.Divide(h_bkg)
    
    h_bkg.Write('bkg')
    h_data.Write('data')
    h_corr.Write('dataMC_reweighting')
    n_bkg.Write('nbkg')

    save_plot(h_bkg, f"bkg_{VAR_NAME}.png", "Events")
    save_plot(h_data, f"data_{VAR_NAME}.png", "Events")
    save_plot(h_corr, f"dataMC_{VAR_NAME}.png", "Data / MC")
    save_plot(n_bkg, f"n_bkg_{VAR_NAME}.png", "number of bkg events")

    datamc_corr = []
    corr_err = []
    for i in range(1, len(binning)+1):
        datamc_corr.append(h_corr.GetBinContent(i))
        corr_err.append(h_corr.GetBinError(i))

    out_json = {
        "bkg_files": BKG_FILES,
        "data_files": DATA_FILES,
        "varname": VAR_NAME,
        'binning':binning, 
        'reweighting':datamc_corr,
        'uncertainty':corr_err
    }
    save_dict_to_json(out_json,OUTPUT_DIR+f'datamc_reweighting_{VAR_NAME}.json')
    print(len(binning),len(datamc_corr),len(corr_err))
    tfile_out.Close()


if __name__=="__main__":
    main()