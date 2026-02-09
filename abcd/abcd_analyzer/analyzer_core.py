# abcd/abcd_analyzer/analyzer.py


from __future__ import annotations

import logging
from typing import Dict

import ROOT

from abcd.abcd_analyzer.abcd_df_handling import load_dataframe
from abcd.abcd_analyzer.abcd_histogramming import create_TH2D, safe_SetBinContent2D
from abcd.abcd_analyzer.abcd_input_packer import ABCDInput
from abcd.abcd_analyzer.abcd_maths import fitting_ABCD, get_ABCD, get_cutmap, rebin_ABCD
from utils.rdf_hists import book2D, wrap_overflow2d
from abcd.abcd_analyzer.abcd_histogramming import book_histo1d, book_histo2d

logger = logging.getLogger(__name__)


class ABCDAnalyzer:
    """
    Core ABCD analyzer.
    From ABCDInput make histograms and get info. Does not auto save anything.
    Limit is calculated with another function
    """

    def __init__(self, abcd_input: ABCDInput):
        self.abcd_input = abcd_input

        # histogram store
        self.hists: Dict[str, ROOT.TH1] = {}
        self.hists_count: Dict[str, ROOT.TH1] = {} #hist by count

        # store df for easy access and reuse process
        self.dfs = {
            'sig' : load_dataframe(abcd_input.sig_files) if abcd_input.has_sig else None,
            'bkg' : load_dataframe(abcd_input.bkg_files) if abcd_input.has_bkg else None,
            'data' : load_dataframe(abcd_input.data_files) if abcd_input.has_data else None,
        }

        # try base histograms immediately
        self._build_base_hists()


    # --------------------------------------------------
    # histo buildings
    # --------------------------------------------------
    def _build_base_hists(self):
        """
        Build all base histograms needed for ABCD.
        """
        if self.abcd_input.has_sig:
            self.hists['sig2d'] = self.book2d_bycat()
        
        
        if self.abcd_input.has_bkg:
            #make_bkg
            pass
        
        if self.abcd_input.has_data:
            #make_data
            pass

    def _build_2d_per_sample(self,sample_cat,sample_list):
        """return histogram dict {[sample_type]: hist2d(var1,var2) for sample in sample_list}"""
        pass

    def _build_2d_correlation(self):
        """return histograms dict {[var2]:hist2d(var,var2) for var2 in varlist}"""

    def _build_ABCD_map(self):
        """return ABCD integral and error map for sig, bkg and data if available"""

    def _do_pred_ABCD(self):
        """return ABCD pred, pred_err and total_err (sqrt(pred_err**2+D_err**2) )"""

    def _do_significance(self):
        """return significance map"""

    def _do_closure(self):
        """return pred_diff:(pred-bkg), rel_pred_diff:(pred-bkg)/abs(bkg), rel_closure: (pred-bkg)/total_err"""

    # --------------------------------------------------
    # histo access
    # --------------------------------------------------
    def get_hist(self, name: str):
        """
        Retrieve a histogram by name.
        """
        if name not in self._hists:
            raise KeyError(f"Histogram '{name}' not found")
        return self._hists[name]

    def all_hists(self) -> Dict[str, ROOT.TH1]:
        """
        Return dictionary of all histograms.
        """
        return self._hists


    # --------------------------------------------------
    # get numbers
    # --------------------------------------------------
    def sig_total(self) -> float:
        """
        Total signal yield.
        """
        h = self.get_hist("sig_2d")
        return h.Integral()

    def bkg_total(self) -> float:
        """
        Total background yield.
        """
        h = self.get_hist("bkg_2d")
        return h.Integral()

    @staticmethod
    def to_nparr(hist):
        """convert root hist to np array"""
        pass

    # --------------------------------------------------
    # helpers
    # --------------------------------------------------
    def book2d_bycat(self, name: str, df_name: str, *, weighted: bool = True):
        """
        shortcut. df_name e.g. sig, bkg etc. use default 2d binning 
        """

        if df_name not in self.dfs.keys():
            logger.error(f'key {df_name} not defined in dfs. list of keys: {self.dfs.key()}')
            return None

        return book_histo2d(
            name=name,
            df=self.dfs[df_name],
            varx=self.var1,
            vary=self.var2,
            nx=self.nbin1,
            xedges=self.edges1,
            ny=self.nbin2,
            yedges=self.edges2,
            weight=self.weight_col if weighted else None,
        )