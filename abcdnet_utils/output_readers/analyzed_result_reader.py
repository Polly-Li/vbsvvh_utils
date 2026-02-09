# abcdnet_utils/output_readers/training_result.py
# for working with analyzer output root file
import os
import re
import math
from typing import Dict, List, Tuple, Optional, Any, Literal

import numpy as np
import pandas as pd

import ROOT

# ---------------------------
# Helpers
# ---------------------------


# ---------------------------
# TrainingResult
# ---------------------------
class AnalyzerResult:
    """
    output from ABCD output analyzer
    """

    def __init__(self, path: str, training_name: Optional[str] = None, epoch: Optional[int] = None):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.file = ROOT.TFile.Open(path)
        if not self.file or self.file.IsZombie():
            raise OSError(f"Cannot open ROOT file: {path}")

        # infer training_name and epoch if not provided
        if training_name is None or epoch is None:
            guessed_name, guessed_ep = self._guess_name_epoch_from_path(path)
            if training_name is None:
                training_name = guessed_name
            if epoch is None:
                epoch = guessed_ep

        self.training_name = training_name
        self.epoch = epoch
        self.var1 = f'ep{epoch}_score1'
        self.var2 = f'ep{epoch}_score2'

    # alternate init from ML project and name
    @staticmethod
    def _guess_name_epoch_from_path(path: str) -> Tuple[Optional[str], Optional[int]]:
        _FILENAME_RE = re.compile(r"result_ (?P<name>.*?) _ep(?P<ep>\d+)\.root".replace(" ", ""))
        """Try to infer training name and epoch from a filename like:
        .../result_<training_name>_ep<n>.root
        Returns (training_name, epoch) or (None, None) if not found.
        """
        base = os.path.basename(path)
        m = _FILENAME_RE.match(base)
        if not m:
            return None, None
        name = m.group("name")
        ep = int(m.group("ep"))
        return name, ep
    
    def Get(self, obj_name: str):
        """Return the object from the ROOT file, or None with a printed warning."""
        obj = self.file.Get(obj_name)
        if not obj:
            print(f"[Warning] Object '{obj_name}' not found in {self.path}")
            return None
        return obj
    
# general file handling

    def Is_exist(self, obj_name: str):
        """check if a thing exist in the root file"""
        obj = self.file.Get(obj_name)
        return False if not obj else True
    
    def Get_list_of_var(self):
        """return list of var in folder {abcdnet_var1}_{var}"""
        subdir = self.Get(f"{self.var1}_sig_correlation")
        keys = [key.GetName() for key in subdir.GetListOfKeys()]
        var_list = []
        for key in keys:
            pattern = fr"{self.var1}-(.*?)_sig_count"
            var = re.search(pattern, key)
            if var:
                var_list.append(var)
        return var_list
    
# getting plots from the file; should be updated if analyzer has changes

    def get_ROC1(self, path: str = "ROC/ROC1"):
        return self.Get(path)

    def get_ROC2(self, path: str = "ROC/ROC2"):
        return self.Get(path)

    def get_dist(self, sample_type: Literal['sig','bkg','data'], weight: Literal['count','yield'] = 'weight', sample_name: Optional[str] = None):
        """ get the 2d dist. sample_name None = get hsig/bkg_2d, provided sample_name gives individual sample (e.g. QCD)"""

        if sample_type=='data':
            path = f'dist2D/hdata'
        elif sample_name is None:
            if weight=='count':
                path = f'dist2D/h{sample_type}_count'
            else:
                has_yield = self.Is_exist(f'dist2D/h{sample_type}_yield')
                has_weight = self.Is_exist(f'dist2D/h{sample_type}_weight')
                if has_yield and not has_weight:
                    return self.Get(f'dist2D/h{sample_type}_yield')
                elif not has_yield and has_weight:
                    return self.Get(f'dist2D/h{sample_type}_weight')
                elif has_weight and has_yield:
                    print('in get dist, why having both weight and yield hist2d? path:',f'dist2D/h{sample_type}_{weight}')
                    return self.Get(f'dist2D/h{sample_type}_weight')
                else:
                    print('cannot find yield/weight th2d, path=',f'dist2D/h{sample_type}_{weight}')
        else:
            path = f'per_sample_type/{sample_name}_{weight}'
        return self.Get(path)

    def get_score_var_dist(self, var, abcdnet_var, sample_type: Literal['sig','bkg','data'], weight: Literal['count','yield'] = 'weight'):
        path = f'{abcdnet_var}_{sample_type}_correlation/{abcdnet_var}-{var}_{sample_type}_{weight}'
        return self.Get(path)

    def get_loss(self):
        loss_curve_dict = {
            key: self.Get(f'loss/{key}') for key in ['train_loss','train_bce','train_disco','test_loss','test_bce','test_disco']
        }
        return loss_curve_dict

    # scores th1

    def get_prof(self, sample_type: Literal['sig','bkg','data'],weight: Literal['count','yield'] = 'weight'):
        """ retrieve profx, profy hist in the root file. """
        if sample_type =='data':
            profX = self.Get(f'prof/data_profX')
            profY = self.Get(f'prof/data_profY')
        else:
            if weight == 'weight':
                has_yield = self.Is_exist(f'prof/{sample_type}_yield_profX')
                has_weight = self.Is_exist(f'prof/{sample_type}_weight_profX')
                if has_yield and not has_weight:
                    profX = self.Get(f'prof/{sample_type}_yield_profX')
                    profY = self.Get(f'prof/{sample_type}_yield_profY')
                elif  not has_yield and has_weight:
                    profX = self.Get(f'prof/{sample_type}_weight_profX')
                    profY = self.Get(f'prof/{sample_type}_weight_profY')
                
            elif weight == 'count':
                profX = self.Get(f'prof/{sample_type}_count_profX')
                profY = self.Get(f'prof/{sample_type}_count_profY')
            else:
                print('in get prof: weight name is neither count nor weight? weight name=',weight)
                profX = self.Get(f'prof/{sample_type}_{weight}_profX')
                profY = self.Get(f'prof/{sample_type}_{weight}_profY')
        return profX, profY

    def get_sig_ABCD(self):
        return {
            'A': self.Get(f'sig/sig_value_A'),
            'B': self.Get(f'sig/sig_value_B'),
            'C': self.Get(f'sig/sig_value_C'),
            'D': self.Get(f'sig/sig_value_D'),
            'errD': self.Get(f'sig/sig_err_D'),
        }
    
    def get_bkg_ABCD(self):
        return {
            'A': self.Get(f'bkg/bkg_value_A'),
            'B': self.Get(f'bkg/bkg_value_B'),
            'C': self.Get(f'bkg/bkg_value_C'),
            'D': self.Get(f'bkg/bkg_value_D'),
            'pred': self.Get(f'bkg/bkg_pred'),
            'total_uncertainty': self.Get(f'bkg/bkg_total_err'),
        }

# hist handling
    # -- Compute AUC from TGraph (trapezoidal area)
    @staticmethod
    def compute_auc(graph: Optional[ROOT.TGraph]) -> float:
        if graph is None:
            return float("nan")
        try:
            n = graph.GetN()
        except Exception:
            return float("nan")
        if n == 0:
            return float("nan")
        x = np.array([graph.GetPointX(i) for i in range(n)], dtype=float)
        y = np.array([graph.GetPointY(i) for i in range(n)], dtype=float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        return float(np.trapz(y, x))
    
    @staticmethod
    def calculate_th1_mean(hist):
        """
        Compute the average (mean) value of a TH1 or TProfile.
        """
        if hist is None:
            raise ValueError("Histogram is None")
        return hist.GetMean()
    
    # -- Correlation extraction: supports TH2, TProfile, TGraph
    @staticmethod
    def _correlation_from_TH2(th2: ROOT.TH2) -> float:
        # ROOT TH2 has GetCorrelationFactor
        try:
            return float(th2.GetCorrelationFactor())
        except Exception:
            return float("nan")

    @staticmethod
    def _correlation_from_TGraph(graph: ROOT.TGraph) -> float:
        n = graph.GetN()
        x = np.array([graph.GetPointX(i) for i in range(n)], dtype=float)
        y = np.array([graph.GetPointY(i) for i in range(n)], dtype=float)
        if x.size < 2:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    def get_correlation(self, path: str = "dist2D/hbkg_weight") -> float:
        """Try to return a correlation measure for the object at `path` in the file."""
        obj = self.Get(path)
        if obj is None:
            return float("nan")
        # TH2
        if isinstance(obj, ROOT.TH2):
            return self._correlation_from_TH2(obj)
        # TProfile: compute correlation of bin centers with bin contents
        if isinstance(obj, ROOT.TProfile):
            nbins = obj.GetNbinsX()
            xs, ys = [], []
            for i in range(1, nbins + 1):
                cnt = obj.GetBinContent(i)
                if math.isnan(cnt):
                    continue
                xs.append(obj.GetBinCenter(i))
                ys.append(cnt)
            if len(xs) < 2:
                return float("nan")
            return float(np.corrcoef(xs, ys)[0, 1])
        # TGraph
        if isinstance(obj, ROOT.TGraph):
            return self._correlation_from_TGraph(obj)
        # Unknown type
        print(f"[Warning] Unsupported object type for correlation: {type(obj)}")
        return float("nan")

    def list_correlation(self, objs: Dict[str, Any], descending: bool = True) -> List[Tuple[str, float]]:
        """Given dict {key: TObject_or_path}, return sorted list [(key, correlation)].

        `objs` may contain either:
         - already loaded ROOT objects, or
         - strings representing object paths in the ROOT file (in which case we attempt to Get them).
        """
        results = []
        for key, val in objs.items():
            if isinstance(val, str):
                obj = self.Get(val)
            else:
                obj = val
            corr = float("nan")
            if obj is None:
                corr = float("nan")
            else:
                try:
                    if isinstance(obj, ROOT.TH2):
                        corr = self._correlation_from_TH2(obj)
                    elif isinstance(obj, ROOT.TProfile):
                        # correlation of bin centers vs contents
                        nbins = obj.GetNbinsX()
                        xs, ys = [], []
                        for i in range(1, nbins + 1):
                            ys.append(obj.GetBinContent(i))
                            xs.append(obj.GetBinCenter(i))
                        if len(xs) >= 2:
                            corr = float(np.corrcoef(xs, ys)[0, 1])
                        else:
                            corr = float("nan")
                    elif isinstance(obj, ROOT.TGraph):
                        corr = self._correlation_from_TGraph(obj)
                    else:
                        corr = float("nan")
                except Exception as e:
                    print(f"[Warning] Cannot compute correlation for {key}: {e}")
                    corr = float("nan")
            results.append((key, corr))

        # sort
        results_sorted = sorted(results, key=lambda kv: (math.isnan(kv[1]), kv[1]), reverse=descending)
        # Explanation: sort puts NaNs at the end (because math.isnan(kv[1]) => True sorts to end)
        return results_sorted

    # --- get max of TH2 
    def get_max_th2d(self, th2d) -> float:
        if isinstance(th2d,str):
            hist = self.Get(th2d)
        elif isinstance(th2d,ROOT.TH2):
            hist = th2d

        if not hist or not isinstance(hist, ROOT.TH2):
            return float("nan")
        max_val = float("-inf")
        max_x = 0
        max_y = 0
        for ix in range(1, hist.GetNbinsX() + 1):
            for iy in range(1, hist.GetNbinsY() + 1):
                val = hist.GetBinContent(ix, iy)
                if val > max_val:
                    max_val = val
                    max_x = ix
                    max_y = iy

        max_val = max_val if max_val != float("-inf") else float("nan")
        return float(max_val),max_x,max_y
    
    @staticmethod 
    def get_value(th2d,xbin,ybin):
        return th2d.GetBinContent(xbin,ybin)

    @staticmethod
    def calculate_binindex2D(th2d, x_cut, y_cut):
        """
        From a TH2D, get its axes and deduce the ROOT bin number for x_cut / y_cut.
        ROOT bin index is 1..nbins (0 and nbins+1 are under/overflows).
        Return:
            (binx, biny) where the cut lies in [bin_low, bin_up).
        """
        if not th2d:
            return None, None

        # Get axis objects
        xaxis = th2d.GetXaxis()
        yaxis = th2d.GetYaxis()

        # ROOT provides a built-in method for this logic:
        # FindBin(x) returns the bin index such that the value is in that bin range.
        binx = xaxis.FindBin(x_cut)
        biny = yaxis.FindBin(y_cut)

        # But we must ensure we do NOT return overflow/underflow bins.
        # If x_cut < first bin -> return bin 1
        # If x_cut >= last bin up edge -> return last bin
        if binx < 1:
            binx = 1
        elif binx > xaxis.GetNbins():
            binx = xaxis.GetNbins()

        if biny < 1:
            biny = 1
        elif biny > yaxis.GetNbins():
            biny = yaxis.GetNbins()

        return binx, biny
    
    @staticmethod
    def rebin_histogram(obj, nbins_target: int):
        """
        Rebin a TH1 or TProfile to `nbins_target` bins.
        Returns a *new cloned object* (does not modify original).
        """

        if not isinstance(obj, (ROOT.TH1, ROOT.TProfile)):
            print(f"[rebin] Unsupported type: {type(obj)}")
            return None

        nbins_old = obj.GetNbinsX()
        if nbins_target >= nbins_old or nbins_target <= 1:
            # No rebinning needed
            return obj.Clone()

        # Compute rebin factor
        if nbins_old % nbins_target != 0:
            print(f"[rebin] Warning: target {nbins_target} not dividing {nbins_old}. "
                f"Will rebin to nearest factor.")
        factor = max(1, nbins_old // nbins_target)

        rebinned = obj.Rebin(factor)
        # ROOT returns a new TH1*, but TProfile->Rebin returns TH1D → promote name
        rebinned.SetName(obj.GetName() + f"_rebin{factor}")
        return rebinned

    @staticmethod
    def cut_th2d(h2, new_x_min=None, new_x_max=None, new_y_min=None, new_y_max=None):
        """
        Shrink a TH2D histogram range. Binning is scaled proportionally.
        If a new boundary is None, the original value is used.
        """

        # Original ranges
        xaxis = h2.GetXaxis()
        yaxis = h2.GetYaxis()

        old_x_min = xaxis.GetXmin()
        old_x_max = xaxis.GetXmax()
        old_y_min = yaxis.GetXmin()
        old_y_max = yaxis.GetXmax()

        # New ranges (fallback to old)
        x_min = old_x_min if new_x_min is None else new_x_min
        x_max = old_x_max if new_x_max is None else new_x_max
        y_min = old_y_min if new_y_min is None else new_y_min
        y_max = old_y_max if new_y_max is None else new_y_max

        # Original bin counts
        old_nx = h2.GetNbinsX()
        old_ny = h2.GetNbinsY()

        # Scale bin counts proportionally:
        # new_bins = old_bins × (new_range / old_range)
        def scaled_bins(old_bins, old_low, old_high, new_low, new_high):
            old_range = old_high - old_low
            new_range = new_high - new_low
            # rounding ensures bins stay integers
            return max(1, int(round(old_bins * new_range / old_range)))

        new_nx = scaled_bins(old_nx, old_x_min, old_x_max, x_min, x_max)
        new_ny = scaled_bins(old_ny, old_y_min, old_y_max, y_min, y_max)

        # Create new histogram
        name = h2.GetName() + "_cut"
        title = h2.GetTitle() + " (cut)"

        hnew = ROOT.TH2D(name, title,
                         new_nx, x_min, x_max,
                         new_ny, y_min, y_max)

        hnew.Sumw2()  # keep errors

        # Fill new histogram by copying bin contents where overlaps
        for ix in range(1, old_nx + 1):
            x_center = xaxis.GetBinCenter(ix)
            if x_center < x_min or x_center >= x_max:
                continue

            for iy in range(1, old_ny + 1):
                y_center = yaxis.GetBinCenter(iy)
                if y_center < y_min or y_center >= y_max:
                    continue

                content = h2.GetBinContent(ix, iy)
                error = h2.GetBinError(ix, iy)

                new_ix = hnew.GetXaxis().FindBin(x_center)
                new_iy = hnew.GetYaxis().FindBin(y_center)

                # Add content and error
                hnew.SetBinContent(new_ix, new_iy, content)
                hnew.SetBinError(new_ix, new_iy, error)

        return hnew
    
    @classmethod
    def fit_linear(cls,th1):
        """
        Fit a TProfile to a linear function f(x) = a*x + b.
        Returns (fit=slope=a, fit_mean=b, fit_mean-actual_mean).
        """
        if not th1:
            raise ValueError("input th1 missing")

        # Create a linear function in the x-range
        xmin = th1.GetXaxis().GetXmin()
        xmax = th1.GetXaxis().GetXmax()
        fline = ROOT.TF1("fline", "[0]*x + [1]", xmin, xmax)

        # Fit quietly: "Q" == quiet, "0" == no draw
        fit_result = th1.Fit(fline, "Q0S")  # 'S' gives a TFitResult
        mean = cls.calculate_th1_mean(th1)

        a = fline.GetParameter(0)
        b = fline.GetParameter(1)
        return a, b, b-mean
    
    @staticmethod
    def fit_linear_rms(profile, a, b):
        """
        Compute RMS of residuals relative to fitted line.
        """
        n = profile.GetNbinsX()
        residuals = []

        for i in range(1, n+1):
            y = profile.GetBinContent(i)
            x = profile.GetBinCenter(i)
            yfit = a * x + b
            if profile.GetBinEntries(i) > 0:  # avoid empty bins
                residuals.append(y - yfit)

        if not residuals:
            return 0.0

        # RMS = sqrt(mean(residual^2))
        import math
        mean_sq = sum(r*r for r in residuals) / len(residuals)
        return math.sqrt(mean_sq)

    @classmethod
    def fit_flat(cls, profile):
        """
        Fit TProfile to a constant function: y = y0.
        Returns (y0_fit, actual_mean, y0_fit - actual_mean).
        """
        if not profile:
            raise ValueError("input profile missing")

        xmin = profile.GetXaxis().GetXmin()
        xmax = profile.GetXaxis().GetXmax()

        # Flat line: parameter [0]
        fconst = ROOT.TF1("fconst", "[0]", xmin, xmax)

        # Quiet fit (no draw)
        fit_result = profile.Fit(fconst, "Q0S")

        y0 = fconst.GetParameter(0)
        mean = cls.calculate_th1_mean(profile)

        return y0, mean, y0 - mean

    @staticmethod
    def fit_flat_rms(profile, y0):
        """
        Compute RMS of (y_i - y0) across profile bins.
        """
        residuals = []

        for i in range(1, profile.GetNbinsX() + 1):
            if profile.GetBinEntries(i) > 0:
                y = profile.GetBinContent(i)
                residuals.append(y - y0)

        if not residuals:
            return 0.0

        mean_sq = sum(r*r for r in residuals) / len(residuals)
        return math.sqrt(mean_sq)


#quantifiers from training result
    # --- get minimum positive in a TH2 
    def get_min_positive_limit(self, th2d: str = "limit") -> float:
        hist = self.Get(th2d)
        if not hist or not isinstance(hist, ROOT.TH2):
            return float("nan")
        min_val = None
        for ix in range(1, hist.GetNbinsX() + 1):
            for iy in range(1, hist.GetNbinsY() + 1):
                val = hist.GetBinContent(ix, iy)
                if val > 0 and (min_val is None or val < min_val):
                    min_val = val
        return float(min_val) if min_val is not None else float("nan")

    def get_bkg_dpred(self, x_cut=0.5, y_cut=0.5):
        """
        Determine the diff_pred and whether prediction is negative.
        Uses:
        - bkg_closure_diff       : TH2D with diff = pred - true? (assumed)
        - bkg/bkg_pred           : predicted bkg TH2D
        - bkg/bkg_value_D        : true background value
        """

        # Retrieve histograms
        hdiff = self.Get("bkg_closure_diff")
        hpred = self.Get("bkg/bkg_pred")
        htrue = self.Get("bkg/bkg_value_D")

        if not (hpred and htrue):
            return None

        # Get ROOT bin indices
        binx, biny = self.calculate_binindex2D(hdiff, x_cut, y_cut)
        if binx is None:
            return None

        # Read values
        #diff_pred = hdiff.GetBinContent(binx, biny)
        pred_val  = hpred.GetBinContent(binx, biny)
        true_val  = htrue.GetBinContent(binx, biny)
        diff_pred = pred_val-true_val

        # is_negative = True when pred < true
        # is_negative = (pred_val < true_val)

        return diff_pred

    def p_chi2_uncorr(self, profile_obj: Any,
                    rebin_to: int = None,
                    x_min: float = None,
                    x_max: float = None):
        """
        Flatness test using ROOT's TH1::Chi2Test.
        Procedure:
        1. Rebin TProfile/TH1 (optional)
        2. Apply x-range cut
        3. Build a flat TH1D with mean content
        4. Use ROOT's Chi2Test to compute p-value
        Returns:
            pval, mean, h_residual, h_used, h_flat
        """
        # --- Resolve object ---
        if profile_obj is None:
            print("[chi2] null object:", profile_obj)
            return float("nan"), None, None, None, None

        profile = self.Get(profile_obj) if isinstance(profile_obj, str) else profile_obj

        if not isinstance(profile, (ROOT.TH1, ROOT.TProfile)):
            print(f"[chi2] unsupported object type: {type(profile)}")
            return float("nan"), None, None, None, None

        # --- Rebin if requested ---
        if rebin_to is not None:
            prof = AnalyzerResult.rebin_histogram(profile, rebin_to)
            if prof is None:
                return float("nan"), None, None, None, None
        else:
            prof = profile.Clone()

        # --- Extract bins in range ---
        xs, ys, errs = [], [], []
        for i in range(1, prof.GetNbinsX() + 1):
            xc = prof.GetBinCenter(i)
            if (x_min is not None and xc < x_min): continue
            if (x_max is not None and xc > x_max): continue

            y = prof.GetBinContent(i)
            e = prof.GetBinError(i)
            if e <= 0 or math.isnan(e): e = 1.0

            xs.append(float(xc))
            ys.append(float(y))
            errs.append(float(e))

        xs = np.array(xs)
        ys = np.array(ys)
        errs = np.array(errs)

        # Need enough bins
        n = ys.size
        if n < 2:
            print("[chi2] Not enough bins after cuts for chi2:", profile_obj)
            return float("nan"), None, None, prof, None

        # --- Mean used for flat template ---
        mean = float(np.mean(ys))

        # --- Build h_used (TH1) ---
        h_used = ROOT.TH1D(f"hused_{profile.GetName()}", "Used;x;y", n, 0, n)
        for i in range(n):
            h_used.SetBinContent(i+1, ys[i])
            h_used.SetBinError(i+1, errs[i])

        # --- Build flat template histogram ---
        h_flat = ROOT.TH1D(f"hflat_{profile.GetName()}", "Flat;x;y", n, 0, n)
        for i in range(n):
            h_flat.SetBinContent(i+1, mean)
            h_flat.SetBinError(i+1, errs[i])  # match uncertainties

        # --- ROOT's Chi2Test ---
        # Option "CHI2" returns the p-value directly
        pval = h_used.Chi2Test(h_flat, "P")

        # --- Residual histogram (y-mean)/err ---
        h_res = ROOT.TH1D(f"hres_{profile.GetName()}", "Residuals;bin;(y-mean)/err", n, 0, n)
        for i in range(n):
            h_res.SetBinContent(i+1, (ys[i] - mean) / errs[i])

        return pval, mean, h_res, h_used

    def p_chi2_flatness_test(self, profile_obj: Any,
                    rebin_to: int = None,
                    x_min: float = None,
                    x_max: float = None):
        """
        calculate flatness from chi2 test (p of chi2 to a flatline)
        Returns:
            pval, mean, h_residual, h_used
        """
        # --- Resolve object ---
        if profile_obj is None:
            print("[chi2] null object:", profile_obj)
            return float("nan"), None, None, None

        profile = self.Get(profile_obj) if isinstance(profile_obj, str) else profile_obj

        if not isinstance(profile, (ROOT.TH1, ROOT.TProfile)):
            print(f"[chi2] unsupported object type: {type(profile)}")
            return float("nan"), None, None, None

        # --- Optional rebin ---
        if rebin_to is not None:
            prof = AnalyzerResult.rebin_histogram(profile, rebin_to)
            if prof is None:
                return float("nan"), None, None, None
        else:
            prof = profile.Clone()

        # --- Extract bins within range ---
        xs, ys, errs = [], [], []
        for i in range(1, prof.GetNbinsX() + 1):
            xc = prof.GetBinCenter(i)
            if (x_min is not None and xc < x_min): continue
            if (x_max is not None and xc > x_max): continue

            y = prof.GetBinContent(i)
            e = prof.GetBinError(i)
            if e <= 0 or math.isnan(e): e = 1.0

            xs.append(float(xc))
            ys.append(float(y))
            errs.append(float(e))

        xs = np.array(xs)
        ys = np.array(ys)
        errs = np.array(errs)

        # --- Ensure enough bins ---
        n = ys.size
        if n < 2:
            print("[chi2] not enough bins for chi2:", profile_obj)
            return float("nan"), None, None, prof

        # --- Compute chi2 ---
        mean = float(np.mean(ys))
        chi2 = float(np.sum(((ys - mean)**2) / (errs**2)))
        dof = n - 1

        # --- ROOT-only p-value ---
        try:
            pval = float(ROOT.Math.chisquared_cdf_c(chi2, dof))
        except AttributeError:
            pval = 1.0 - float(ROOT.Math.chisquared_cdf(chi2, dof))

        # --- Build residual histogram ---
        h_res = ROOT.TH1D(f"hres_{profile.GetName()}", "Residuals;bin;(y-mean)/err", n, 0, n)
        for i in range(n):
            h_res.SetBinContent(i+1, (ys[i] - mean) / errs[i])

        # --- Build rebinned/filtered used histogram ---
        h_used = ROOT.TH1D(f"hused_{profile.GetName()}", "Used bins;x;y", n, 0, n)
        for i in range(n):
            h_used.SetBinContent(i+1, ys[i])
            h_used.SetBinError(i+1, errs[i])

        return pval, mean, h_res, h_used
    
    def punzi_significance(self, punzi_variable=2):
        """
        Computes per-bin Punzi significance for TH2 histograms:
            S / (p + sqrt(B))

        This works for TH2D, looping over both X and Y bins.
        """

        hsig = self.Get('sig/sig_value_D')
        hbkg = self.Get('bkg/bkg_pred')

        if not hsig or not hbkg:
            raise RuntimeError("Error: Could not retrieve signal or background histogram.")

        # Clone hsig to inherit binning and axis ranges
        h_punzi = hsig.Clone("h_punzi")
        h_punzi.Reset("ICES")  # clear contents, errors, sumw2

        nx = hsig.GetNbinsX()
        ny = hsig.GetNbinsY()

        for ix in range(1, nx + 1):
            for iy in range(1, ny + 1):

                S = hsig.GetBinContent(ix, iy)
                B = hbkg.GetBinContent(ix, iy)

                if B < 0 or B != B:  # negative or NaN
                    B = 0

                if punzi_variable is not None:
                    denom = punzi_variable + (B ** 0.5)
                else:
                    denom = (S + B) ** 0.5

                if B > 0:
                    punzi = S / denom
                else:
                    punzi = 0

                h_punzi.SetBinContent(ix, iy, punzi)

        return h_punzi

    def get_max_punzi(self, punzi_variable = 2):
        h_punzi = self.punzi_significance(punzi_variable)
        return self.get_max_th2d(h_punzi), h_punzi
    
    def data_blinded_profile(self, new_x_max = 0.5, new_y_max=0.5):
        h_data = self.get_dist(sample_type='data')
        if h_data:
            hx_cut = self.cut_th2d(h_data, new_x_max=new_x_max) #x from 0 to 0.5, y from 0 to 1 (left half)
            hy_cut = self.cut_th2d(h_data, new_y_max=new_y_max) #x from 0 to 1, y from 0 to 0.5 (lower half)
            profxx = hx_cut.ProfileX(f"data_profxx")
            profxy = hx_cut.ProfileY(f"data_profxy")
            profyx = hy_cut.ProfileX(f"data_profyx")
            profyy = hy_cut.ProfileY(f"data_profyy")
        else:
            profxx=None
            profxy=None
            profyx=None
            profyy=None
        
        return {'profxx':profxx,'profxy':profxy,'profyx':profyx,'profyy':profyy}

    def calculate_data_correlation(self, new_x_max = 0.5, new_y_max=0.5):
        ''' cut the data into 2 half plots, return correlation of each subregion'''
        h_data = self.get_dist(sample_type='data')
        try:
            hx_cut = self.cut_th2d(h_data, new_x_max=new_x_max) #x from 0 to 0.5, y from 0 to 1 (left half)
            hy_cut = self.cut_th2d(h_data, new_y_max=new_y_max) #x from 0 to 1, y from 0 to 0.5 (lower half)

            return self._correlation_from_TH2(hx_cut) ,self._correlation_from_TH2(hy_cut)
        except Exception as e:
            print(f'in data correlation: cannot get hdata?')
            print(e)
            return None,None

    def data_blinded_chi2(self, input_data_prof_dict=None,rebin_to = 5):
        '''input is a dict with data_profxx,xy, yx and yy if specify. else auto get from rootfile hdata'''
        if input_data_prof_dict is None:
            data_prof_dict = self.data_blinded_profile()
        else:
            data_prof_dict = input_data_prof_dict
        data_prof_chi2 = {}
        data_prof_used = {}
        for key,prof in data_prof_dict.items():
            if prof is not None:
                pval, mean, h_res, h_used = self.p_chi2_uncorr(prof, rebin_to=rebin_to)
                data_prof_chi2[key] = pval
                data_prof_used[key] = h_used
            else:
                data_prof_chi2[key] = np.nan
        return data_prof_chi2, data_prof_dict, data_prof_used

    def bkg_profile_fit_linear(self):
        """ return ax+b fit result, mean diff, and rms of x and y profile of bkg"""
        profx, profy = self.get_prof('bkg')
        fit_slopex,fit_meanx,mean_diffx = self.fit_linear(profx)
        fit_slopey,fit_meany,mean_diffy = self.fit_linear(profy)
        lin_fit_rmsx = self.fit_linear_rms(profx,fit_slopex,fit_meanx)
        lin_fit_rmsy = self.fit_linear_rms(profx,fit_slopey,fit_meany)
        return fit_slopex,fit_meanx,mean_diffx,lin_fit_rmsx,fit_slopey,fit_meany,mean_diffy,lin_fit_rmsy,
    
    def data_profile_fit_linear(self, new_x_max = 0.5, new_y_max=0.5):
        """ return a dict {profxx,profxy,profyx,profyy} containing ax+b fit result, actual mean, and rms of x and y profile of data"""
        prof_dict = self.data_blinded_profile(new_x_max=new_x_max, new_y_max=new_y_max)
        result_dict = {}
        for key,prof in prof_dict.items():
            fit_slope,fit_mean,actual_mean = self.fit_linear(prof)
            lin_fit_rms = self.fit_linear_rms(prof,fit_slope,fit_mean)
            result_dict[key] = [fit_slope,fit_mean,actual_mean,lin_fit_rms]
        return result_dict

    def bkg_profile_fit_flat(self):
        profx, profy = self.get_prof('bkg')

        y0x, meanx, diffx = self.fit_flat(profx)
        rmsx = self.fit_flat_rms(profx, y0x)

        y0y, meany, diffy = self.fit_flat(profy)
        rmsy = self.fit_flat_rms(profy, y0y)

        return y0x, meanx, diffx, rmsx, y0y, meany, diffy, rmsy

    def data_profile_fit_flat(self, new_x_max=0.5, new_y_max=0.5):
        prof_dict = self.data_blinded_profile(new_x_max=new_x_max, new_y_max=new_y_max)
        result_dict = {}

        for key, prof in prof_dict.items():
            y0, mean, diff = self.fit_flat(prof)
            rms = self.fit_flat_rms(prof, y0)
            result_dict[key] = [y0, mean, diff, rms]

        return result_dict

#post-processing: drawing, printing etc.
    @staticmethod
    def draw_hist(hist, file_name, draw_opt = 'HIST'):
        #draw the hist and save output
        
        output_dir = os.path.dirname(file_name)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Directory '{output_dir}' created.")

        ROOT.gROOT.SetBatch(True)
        ROOT.gStyle.SetOptStat(0)
        c = ROOT.TCanvas("c", "c", 600, 600)
        hist.Draw(draw_opt)
        c.Update()
        c.Print(file_name)
        # Clean up
        c.Close()
