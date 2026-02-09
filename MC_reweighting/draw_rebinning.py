#current script producing reweighting json
import ROOT
from utils.rdf_handling import apply_filters, save_df, read_root, get_count, get_weight
from configs.rdf_project_name import get_project_filter
from configs.rdf_sample_names import filter_sample_type,oring_sample_names

from configs.paths import ntuple_file
from configs.rdf_sample_names import years,sample_categories

from utils.rdf_hists import bookHistogram,wrap_overflow1d
from array import array

default_binning_max = 5000 #a useful number to include all events
plotting_range = [50,0,800]

list_of_bkg_files = [ntuple_file[(sample_year,'bkg')] for sample_year in years]
list_of_data_files = [ntuple_file[(sample_year,'data')] for sample_year in years]
objsel_event_filters = get_project_filter('MET_objsel')
basic_event_filters = get_project_filter('MET_basicsel')

def get_bkg(year = None,do_print=False):
    if year is None:
        df_bkg = read_root(list_of_bkg_files) 
    else:
        df_bkg = read_root(ntuple_file[(year,'bkg')])
    
    df_bkg_all = apply_filters(df_bkg,basic_event_filters)
    df_bkg_objsel = apply_filters(df_bkg,objsel_event_filters)
    if do_print:
        print(f'bkg has {get_weight(df_bkg)}/{get_count(df_bkg)} events')
        print(f'[has all object] bkg has {get_weight(df_bkg_all)}/{get_count(df_bkg_all)} events')
        print(f'[pass objsel] bkg has {get_weight(df_bkg_objsel)}/{get_count(df_bkg_objsel)} events')
    return df_bkg_all, df_bkg_objsel

def get_data(year = None,do_print=False):
    if year is None:
        df_data = read_root(list_of_data_files) 
    else:
        df_data = read_root(ntuple_file[(year,'data')])
    
    df_data_all = apply_filters(df_data,basic_event_filters)
    df_data_objsel = apply_filters(df_data,objsel_event_filters)
    if do_print:
        print(f'data has {get_weight(df_data)}/{get_count(df_data)} events')
        print(f'[has all object] data has {get_weight(df_data_all)}/{get_count(df_data_all)} events')
        print(f'[pass objsel] data has {get_weight(df_data_objsel)}/{get_count(df_data_objsel)} events')
    return df_data_all, df_data_objsel

def get_bincut(df,lower_cut,bin_size=400,var='Met_pt'):
    df_cut = df.Filter(f'{var}>={lower_cut}')
    total = get_count(df_cut)
    nbin = int(total/bin_size) +1 # for last bin, 

    bin_low_edges = [lower_cut] 

    values = df_cut.AsNumpy([var])[var]  
    values = list(values)
    values.sort()
    for i in range(1,nbin):
        ave = (values[bin_size*i] + values[bin_size*i+1])/2
        bin_low_edges.append(ave)
    return bin_low_edges

def define_reweighting_col(df, weights_dict,var='Met_pt',col_name = 'reweighting_weight',tag=0):
    #weight_dict is {(lower_bin_edge,upper_bin_edge):weight}

    cpp_code = f"""float get_weight_{tag}(const float &{var},const float &weight) """
    cpp_code += "{"
    for (lower_bin_edge,upper_bin_edge), weight in weights_dict.items():
        cpp_code += f'  if ({var} >= {lower_bin_edge} && {var} < {upper_bin_edge} ) return {weight}*weight;\n'
    cpp_code += "  return -1;\n}\n"

    # Inject into ROOT
    ROOT.gInterpreter.Declare(cpp_code)
    ROOT._encode_sample_code_declared = True  # marker attribute

    # Define column
    df = df.Define(col_name, f"get_weight_{tag}({var}, weight)") # changed from sample name to name
    return df

def define_reweighting_col_per_type(df, weight_dict_type, sample_type='QCD', var='Met_pt', col_name='reweighting_weight_qcd', weight_col='weight',tag=0):
    """
    Define a per-sample-type reweighting column.
    - weight_dict_type: {(low, high): weight}
    - Only applied if sample name matches sample_type
    - Multiples original weight
    """
    condition_sample_name = oring_sample_names(sample_type=sample_type)

    # Build C++ function
    cpp_code = f"""
    float get_weight_pertype_{tag}(const float &{var}, const float &w, const std::string &name) {{
        if ({condition_sample_name}) {{
    """
    for (low, high), wgt in weight_dict_type.items():
        cpp_code += f"            if ({var} >= {low} && {var} < {high}) return {wgt} * w;\n"
    cpp_code += "            return w;  // default if outside all bins\n"
    cpp_code += "        } else { return w; }  // sample not in this type\n"
    cpp_code += "    }\n"

    # Inject into ROOT
    ROOT.gInterpreter.Declare(cpp_code)
    ROOT._encode_sample_code_declared = True

    # Define column using both var, original weight, and sample name
    df = df.Define(col_name, f"get_weight_pertype_{tag}({var}, {weight_col}, name)")

    return df


def build_hist(df, name, binning, var='Met_pt', weight_col=None):
    """
    Build a TH1D from an RDataFrame using variable binning.
    """

    # Convert binning to C array
    nbins = len(binning) - 1
    bins_array = array('d', binning)

    # Define histogram model
    hmodel = ROOT.ROOT.RDF.TH1DModel(
        name,
        "",
        nbins,
        bins_array,
    )

    # Fill histogram
    if weight_col:
        h_ptr = df.Histo1D(hmodel, var, weight_col)
    else:
        h_ptr = df.Histo1D(hmodel, var)

    # Materialize TH1D
    h = h_ptr.GetValue()

    # Wrap overflow
    wrap_overflow1d(h)

    return h

def compute_ratio_weights(h_data, h_mc):
    """
    Return {(low, high): weight} dictionary from Data/MC histogram ratio.
    """
    weights = {}
    nbins = h_data.GetNbinsX()

    for i in range(1, nbins + 1):
        low  = h_data.GetXaxis().GetBinLowEdge(i)
        high = h_data.GetXaxis().GetBinUpEdge(i)

        d = h_data.GetBinContent(i)
        m = h_mc.GetBinContent(i)

        if m > 0:
            w = d / m
        else:
            w = 0.0

        weights[(low, high)] = w

    return weights

def compute_ratio_weights_pertype(h_data, h_mc,h_type):
    """
    Return {(low, high): weight} dictionary from Data/MC histogram ratio.
    """
    weights = {}
    nbins = h_data.GetNbinsX()

    for i in range(1, nbins + 1):
        low  = h_data.GetXaxis().GetBinLowEdge(i)
        high = h_data.GetXaxis().GetBinUpEdge(i)

        d = h_data.GetBinContent(i)
        mc = h_mc.GetBinContent(i)
        sample = h_type.GetBinContent(i)

        if sample > 0:
            w = (d - (mc-sample))/sample
        else:
            w = 0.0

        weights[(low, high)] = w

    return weights

def compute_ratio_weights_2d(th2_data, th2_mc):
    """
     NEED TO CHANGE THIS
    """
    weights = {}
    nbinsx = th2_data.GetNbinsX()
    nbinsy = th2_data.GetNbinsX()

    for i in range(1, nbinsx + 1): 
        for j in range(nbinsy):

            low  = th2_data.GetXaxis().GetBinLowEdge(i)
            high = th2_data.GetXaxis().GetBinUpEdge(i)

            d = th2_data.GetBinContent(i)
            m = th2_mc.GetBinContent(i)

            if m > 0:
                w = d / m
            else:
                w = 0.0

            weights[(low, high)] = w

    return weights

def main(year):
    df_bkg_all, df_bkg_objsel = get_bkg(year)
    df_data_all, df_data_objsel = get_data(year)

    df_dict = {
        'basic': {'bkg': df_bkg_all,   'data': df_data_all},
        'objsel': {'bkg': df_bkg_objsel, 'data': df_data_objsel},
    }

    ROOT.gStyle.SetOptStat(0)

    ratio_hists = {}

    for key, dfs in df_dict.items():
        # --- define binning ---
        equal_number_binedges = get_bincut(dfs['bkg'], lower_cut=500)
        binning = [50 * i for i in range(10)]  # 0–450
        binning += equal_number_binedges
        binning.append(default_binning_max)

        # --- build histograms ---
        h_bkg = build_hist(
            dfs['bkg'],
            name=f"h_bkg_{key}",
            binning=binning,
            var="Met_pt",
            weight_col="weight",
        )
        h_data = build_hist(
            dfs['data'],
            name=f"h_data_{key}",
            binning=binning,
            var="Met_pt",
            weight_col="weight",
        )
        df_QCD = filter_sample_type(dfs['bkg'],'QCD')

        h_QCD = build_hist(
            df_QCD,
            name=f"h_bkg_{key}",
            binning=binning,
            var="Met_pt",
            weight_col="weight",
        )

        # --- compute Data/MC weights ---
        weight_dict = compute_ratio_weights(h_data, h_bkg)
        weight_dict_QCD = compute_ratio_weights_pertype(h_data, h_bkg,h_QCD)

        # --- save weights ---
        import json, os
        outdict = {'binning':binning,
                   'weighting':list(weight_dict.values()),
                   'QCD_only_weighting':list(weight_dict_QCD.values())}
        os.makedirs("MC_reweighting", exist_ok=True)
        with open(f"MC_reweighting/reweighting_weight_{year}_{key}.json", "w") as f:
            json.dump(outdict, f, indent=2)

        # --- define reweighting column ---
        df_bkg_out = define_reweighting_col(dfs['bkg'], weight_dict,tag = f'{year}_{key}')
        df_bkg_out = define_reweighting_col_per_type(df_bkg_out, weight_dict_QCD,tag = f'{year}_{key}')
        save_df(
            df_bkg_out,
            "/data/userdata/pyli/projects/VVHjj/outputs/reweighted_event/",
            file_name=f"{year}_bkg_reweighted_{key}",
        )

        # --- ratio histogram for plotting ---
        h_ratio = h_data.Clone(f"h_ratio_{key}")
        h_ratio.Divide(h_bkg)
        h_ratio.SetLineWidth(2)
        ratio_hists[key] = h_ratio

    # --- draw all ratios on same plot ---
    c = ROOT.TCanvas("c", "", 800, 600)
    legend = ROOT.TLegend(0.6, 0.7, 0.88, 0.88)

    first = True
    colors = {
        'basic': ROOT.kBlack,
        'objsel': ROOT.kRed,
    }

    for key, h in ratio_hists.items():
        h.SetLineColor(colors[key])
        h.SetTitle("Data / MC;MET [GeV];Ratio")
        h.GetXaxis().SetRangeUser(plotting_range[1], plotting_range[2])

        if first:
            h.Draw("E")
            first = False
        else:
            h.Draw("E SAME")

        legend.AddEntry(h, key, "l")

    legend.Draw()
    c.SaveAs(f"MC_reweighting/plots/dataMC_ratio_{year}.png")





if __name__=="__main__":
    for year in ['2017','2018']:
        main(year)