import ROOT
import json
import os,sys
from array import array

from utils.rdf_handling import apply_filters, read_root, get_count, get_weight
from configs.rdf_project_name import get_project_filter
from configs.paths import ntuple_file
from configs.rdf_sample_names import years
from utils.rdf_hists import wrap_overflow2d
from utils.common_utils import save_dict_to_json,create_folder

ROOT.TH1.SetDefaultSumw2(True)

# ===================
# CONFIG REGION
# ===================

input_json_x = 'MC_reweighting/datamc_reweight_coarse/Met_pt/datamc_reweighting_Met_pt.json'
input_json_y = 'MC_reweighting/datamc_reweight_coarse/Met_significance/datamc_reweighting_Met_significance.json'

NX_REG = 3
NY_REG = 3

UNCERTAINTY_LIMIT = 0.3
OUTDIR = 'MC_reweighting/datamc_reweight_3/Met2D/'
output_root_file = OUTDIR+'weighting_plots.root'
os.makedirs(OUTDIR, exist_ok=True)

SELECTION = 'has_vbs'
selections = {
    'objsel': get_project_filter('MET_objsel'),
    'has_vbs': get_project_filter('MET_basicsel')
}

# ===================
# Helpers
# ===================

def load_var_setting(json_file):
    with open(json_file) as f:
        d = json.load(f)
    return {
        'varname': d['varname'],
        'binning': d['binning']
    }

var_setting = {
    'x': load_var_setting(input_json_x),
    'y': load_var_setting(input_json_y)
}

list_of_bkg_files = [ntuple_file[(y, 'bkg')] for y in years]
list_of_data_files = [ntuple_file[(y, 'data')] for y in years]


def get_bkg():
    df = read_root(list_of_bkg_files)
    return apply_filters(df, selections[SELECTION])


def get_data():
    df = read_root(list_of_data_files)
    return apply_filters(df, selections[SELECTION])


# ===================
# Core logic
# ===================

def create_region_dict(xbins, ybins, nx_reg, ny_reg):
    """
    Split x/y binning into rectangular regions
    """
    regions = {}

    x_edges = xbins[:-1]
    y_edges = ybins[:-1]

    x_chunks = [
        x_edges[int(i*len(x_edges)/nx_reg):int((i+1)*len(x_edges)/nx_reg)+1]
        for i in range(nx_reg)
    ]
    y_chunks = [
        y_edges[int(i*len(y_edges)/ny_reg):int((i+1)*len(y_edges)/ny_reg)+1]
        for i in range(ny_reg)
    ]

    for ix, xb in enumerate(x_chunks):
        for iy, yb in enumerate(y_chunks):
            name = f"x{xb[0]}_{xb[-1]}-y{yb[0]}_{yb[-1]}"
            name = name.replace('.','p')
            regions[name] = {
                'xbinning': xb,
                'ybinning': yb,
                'hbkg': None,
                'hdata': None
            }

    return regions


def remove_overflow(hist2d, xbins, ybins):
    """
    Zero bins outside region 
    """
    for ix in range(1, hist2d.GetNbinsX()+1):
        x = hist2d.GetXaxis().GetBinCenter(ix)
        if x < xbins[0] or x >= xbins[-1]:
            for iy in range(1, hist2d.GetNbinsY()+1):
                hist2d.SetBinContent(ix, iy, 0.0)
                hist2d.SetBinError(ix, iy, 0.0)

    for iy in range(1, hist2d.GetNbinsY()+1):
        y = hist2d.GetYaxis().GetBinCenter(iy)
        if y < ybins[0] or y >= ybins[-1]:
            for ix in range(1, hist2d.GetNbinsX()+1):
                hist2d.SetBinContent(ix, iy, 0.0)
                hist2d.SetBinError(ix, iy, 0.0)


def rebin_2d(hist2d, ybins_org, unc_limit):
    """
    Adaptive merging along Y only
    """
    new_edges = [ybins_org[0]]
    acc_content = 0.0
    acc_error2 = 0.0

    for iy in range(1, hist2d.GetNbinsY()+1):
        row_bad = False
        for ix in range(1, hist2d.GetNbinsX()+1):
            c = hist2d.GetBinContent(ix, iy)
            e = hist2d.GetBinError(ix, iy)
            if c > 0 and e/c > unc_limit:
                row_bad = True
                break

        if row_bad and len(new_edges) > 1:
            continue
        else:
            new_edges.append(hist2d.GetYaxis().GetBinUpEdge(iy))

    if new_edges[-1] != ybins_org[-1]:
        new_edges.append(ybins_org[-1])

    return new_edges


def save_plot(hist, fname,title=None, xlabel=var_setting['x']['varname'], ylabel=var_setting['y']['varname'],log_x=False,draw_option='HIST'):
    c = ROOT.TCanvas()
    hist.SetMarkerStyle(20)
    hist.SetLineWidth(2)
    if title is not None:
        hist.SetTitle(title)
    hist.GetXaxis().SetTitle(xlabel)
    hist.GetYaxis().SetTitle(ylabel)
    hist.Draw(draw_option)
    if log_x:
        c.SetLogx()
    c.SaveAs(fname)
    del c

def rebin_th2_variable_y(hin, new_ybins, name):
    """
    Rebin TH2D along Y with variable bin edges.
    X binning is preserved.
    """
    xaxis = hin.GetXaxis()
    yaxis = hin.GetYaxis()

    xbins = [xaxis.GetBinLowEdge(i) for i in range(1, xaxis.GetNbins()+2)]

    hout = ROOT.TH2D(
        name, "",
        len(xbins)-1, array('d', xbins),
        len(new_ybins)-1, array('d', new_ybins)
    )
    hout.Sumw2()

    for ix in range(1, hin.GetNbinsX()+1):
        x = xaxis.GetBinCenter(ix)
        for iy in range(1, hin.GetNbinsY()+1):
            y = yaxis.GetBinCenter(iy)
            c = hin.GetBinContent(ix, iy)
            e = hin.GetBinError(ix, iy)
            if c == 0:
                continue
            bx = hout.GetXaxis().FindBin(x)
            by = hout.GetYaxis().FindBin(y)
            old_c = hout.GetBinContent(bx, by)
            old_e2 = hout.GetBinError(bx, by)**2
            hout.SetBinContent(bx, by, old_c + c)
            hout.SetBinError(bx, by, (old_e2 + e*e)**0.5)

    return hout

def build_reweight_lookup(output_dict):
    """
    Convert region-based 2D reweighting output into a flat lookup table.

    Returns
    -------
    dict with structure:
    {
        'xvar': str,
        'yvar': str,
        'reweighting_table': {
            'ix-iy': {
                'x_low','x_up','y_low','y_up'
                'weight': float,
                'uncertainty': float
            }
        }
    }
    """

    xvar = output_dict["x_var_name"]
    yvar = output_dict["y_var_name"]

    table = {}

    for rname, reg in output_dict["regions"].items():
        xbins = reg["region_xbinning"]
        ybins = reg["region_ybinning"]
        corr = reg["correction"]
        unc = reg["corr_uncertainty"]

        nx = len(xbins) - 1
        ny = len(ybins) - 1

        for ix in range(nx):
            x_low = xbins[ix]
            x_up  = xbins[ix + 1]

            for iy in range(ny):
                y_low = ybins[iy]
                y_up  = ybins[iy + 1]

                w = corr[ix][iy]
                u = unc[ix][iy]

                table[f'{ix}-{iy}'] = {
                    'x_low': x_low,
                    'x_up': x_up,
                    'y_low': y_low,
                    'y_up': y_up,
                    "weight": w,
                    "uncertainty": u
                }

    return {
        "xvar": xvar,
        "yvar": yvar,
        "reweighting_table": table
    }


# ===================
# Main
# ===================

def main():
    df_bkg = get_bkg()
    df_data = get_data()

    xvar = var_setting['x']['varname']
    yvar = var_setting['y']['varname']
    xbins_org = var_setting['x']['binning']
    ybins_org = var_setting['y']['binning']

    region_dict = create_region_dict(xbins_org, ybins_org, NX_REG, NY_REG)

    output_json = {
        'x_var_name': xvar,
        'x_var_original_binning': xbins_org,
        'y_var_name': yvar,
        'y_var_original_binning': ybins_org,
        'regions': {}
    }
    tfile_out = ROOT.TFile(output_root_file, "RECREATE")
    # overall binning (full range)
    xbins_full = array('d', var_setting['x']['binning'][:-1])
    ybins_full = array('d', var_setting['y']['binning'][:-1])

    h_bkg_full_model = ROOT.RDF.TH2DModel("h_bkg_full", "h_bkg_full",len(xbins_full)-1, xbins_full,len(ybins_full)-1, ybins_full)
    h_data_full_model = ROOT.RDF.TH2DModel("h_data_full", "h_data_full",len(xbins_full)-1, xbins_full,len(ybins_full)-1, ybins_full)

    h_bkg_full = df_bkg.Histo2D(h_bkg_full_model,xvar, yvar, "weight").GetValue()
    h_data_full = df_data.Histo2D(h_data_full_model,xvar, yvar, "weight").GetValue()

    h_bkg_full = wrap_overflow2d(h_bkg_full)
    h_data_full = wrap_overflow2d(h_data_full)

    save_plot( h_bkg_full,f'{OUTDIR}/bkg_full.png')
    save_plot( h_data_full,f'{OUTDIR}/data_full.png')
    h_bkg_full.Write('full_bkg')
    h_data_full.Write('full_data')
    
    
    hratio_full = h_data_full.Clone("ratio")
    hratio_full.Divide(h_bkg_full)

    save_plot( hratio_full,f'{OUTDIR}/dataMC_full.png')
    hratio_full.Write('ratio_full')
    
    # clone full ratio hist, but empty it
    hratio_stitched = hratio_full.Clone("ratio_stitched")
    hratio_stitched.Reset("ICES")  # I=integral, C=contents, E=errors, S=stats

    for rname, reg in region_dict.items():
        
        # fill region by copying bins from full hist
        xbins = reg['xbinning']
        ybins = reg['ybinning']

        hbkg = ROOT.TH2D(f"hbkg_{rname}", "", len(xbins)-1, array('d', xbins), len(ybins)-1, array('d', ybins))
        hdata = ROOT.TH2D(f"hdata_{rname}", "", len(xbins)-1, array('d', xbins), len(ybins)-1, array('d', ybins))

        for ix in range(1, hbkg.GetNbinsX()+1):
            xlow = hbkg.GetXaxis().GetBinLowEdge(ix)
            xup  = hbkg.GetXaxis().GetBinUpEdge(ix)
            for iy in range(1, hbkg.GetNbinsY()+1):
                ylow = hbkg.GetYaxis().GetBinLowEdge(iy)
                yup  = hbkg.GetYaxis().GetBinUpEdge(iy)

                # find corresponding bin in full hist
                full_ix = h_bkg_full.GetXaxis().FindBin(0.5*(xlow+xup))
                full_iy = h_bkg_full.GetYaxis().FindBin(0.5*(ylow+yup))

                # copy content and error
                c_bkg = h_bkg_full.GetBinContent(full_ix, full_iy)
                e_bkg = h_bkg_full.GetBinError(full_ix, full_iy)
                hbkg.SetBinContent(ix, iy, c_bkg)
                hbkg.SetBinError(ix, iy, e_bkg)

                c_data = h_data_full.GetBinContent(full_ix, full_iy)
                e_data = h_data_full.GetBinError(full_ix, full_iy)
                hdata.SetBinContent(ix, iy, c_data)
                hdata.SetBinError(ix, iy, e_data)

        print('xbins',type(xbins),len(xbins),'content',xbins)
        print('ybins',type(ybins),len(ybins),'content',ybins)
        print('hbkg',type(hbkg),hbkg)
        print('xvar',type(xvar),xvar)
        print('yvar',type(yvar),yvar)

        remove_overflow(hbkg, xbins, ybins)
        remove_overflow(hdata, xbins, ybins)

        new_ybins = rebin_2d(hbkg, ybins, UNCERTAINTY_LIMIT)
        print(rname,new_ybins)
        hbkg_reb = rebin_th2_variable_y(hbkg, new_ybins, f"hbkg_reb_{rname}")
        hdata_reb = rebin_th2_variable_y(hdata, new_ybins, f"hdata_reb_{rname}")
        hratio = hdata_reb.Clone("ratio")
        hratio.Divide(hbkg_reb)

        hbkg_reb.Write(f'bkg_{rname}.png')
        hdata_reb.Write(f'data_{rname}.png')
        hratio.Write(f'ratio_{rname}.png')
        save_plot(hbkg_reb,f'{OUTDIR}/bkg_{rname}.png')
        save_plot(hdata_reb,f'{OUTDIR}/data_{rname}.png')
        save_plot(hratio,f'{OUTDIR}/datamc_{rname}.png')

        # fill stitched histogram from this region
        for ix in range(1, hratio.GetNbinsX() + 1):
            xlow = hratio.GetXaxis().GetBinLowEdge(ix)
            xup  = hratio.GetXaxis().GetBinUpEdge(ix)
            xcenter = 0.5 * (xlow + xup)

            full_ix = hratio_stitched.GetXaxis().FindBin(xcenter)

            for iy in range(1, hratio.GetNbinsY() + 1):
                ylow = hratio.GetYaxis().GetBinLowEdge(iy)
                yup  = hratio.GetYaxis().GetBinUpEdge(iy)
                ycenter = 0.5 * (ylow + yup)

                full_iy = hratio_stitched.GetYaxis().FindBin(ycenter)

                val = hratio.GetBinContent(ix, iy)
                err = hratio.GetBinError(ix, iy)

                hratio_stitched.SetBinContent(full_ix, full_iy, val)
                hratio_stitched.SetBinError(full_ix, full_iy, err)
    
        corr = []
        corr_unc = []
        for ix in range(1, hratio.GetNbinsX()+1):
            row = []
            rowe = []
            for iy in range(1, hratio.GetNbinsY()+1):
                row.append(hratio.GetBinContent(ix, iy))
                rowe.append(hratio.GetBinError(ix, iy))
            corr.append(row)
            corr_unc.append(rowe)

        output_json['regions'][rname] = {
            'region_xbinning': xbins,
            'region_ybinning': new_ybins,
            'correction': corr,
            'corr_uncertainty': corr_unc
        }


    out_json_name = f"{OUTDIR}/datamc_reweight_{xvar}_{yvar}.json"
    save_dict_to_json(output_json, out_json_name)
    out_table_name = f"{OUTDIR}/reweight_table_{xvar}_{yvar}.json"
    out_table = build_reweight_lookup(output_json)
    save_dict_to_json(out_table, out_table_name)

    hratio_stitched.Write('rebin_ratio')
    save_plot(hratio_stitched,f'{OUTDIR}/ratio_rebinned_{rname}.png')

    tfile_out.Close()

if __name__ == "__main__":
    main()
