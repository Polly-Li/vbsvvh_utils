import os
import re
import math
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from abcdnet_utils.helpers.analyzed_result_reader import AnalyzerResult

# ---------------------------
# TrainingRun (collection of epochs)
# ---------------------------
class EpochResult:
    """Manage many AnalyzerResult objects, one per epoch.

    Expect epoch files stored under:
      output/ABCDnet/<training_name>/result_<training_name>_ep<n>.root
    """

    def __init__(self, root_file_paths: List[str], training_name: Optional[str] = None):
        """root_file_paths: list of file paths (unordered). We parse epoch from filename if possible.
        training_name can be provided to filter files that belong to the same training.
        """
        # sort and build mapping ep -> AnalyzerResult
        self._files = sorted(root_file_paths)
        self.training_name = training_name
        self.epochs: Dict[str, AnalyzerResult] = {}  # keys like 'ep1', 'ep2' ...
        self._load_results()

    def _load_results(self):
        for p in self._files:
            try:
                tr = AnalyzerResult(p)
            except Exception as e:
                print(f"[Warning] Skipping file {p}: {e}")
                continue
            # If training_name specified and doesn't match, skip
            if self.training_name and tr.training_name and (self.training_name != tr.training_name):
                continue
            # build key
            key = f"ep{tr.epoch}" if tr.epoch is not None else tr.name
            # ensure unique key if collision
            if key in self.epochs:
                # append index suffix
                idx = 1
                newkey = f"{key}_{idx}"
                while newkey in self.epochs:
                    idx += 1
                    newkey = f"{key}_{idx}"
                key = newkey
            self.epochs[key] = tr

    def epoch_keys(self) -> List[str]:
        return list(self.epochs.keys())

    def get_epochs_sorted(self) -> List[str]:
        """Return epoch keys sorted numerically if possible (epN)."""
        def _sort_key(k):
            m = re.match(r"ep(\d+)(?:_.*)?", k)
            if m:
                return int(m.group(1))
            return float("inf")
        return sorted(self.epochs.keys(), key=_sort_key)

    # --- ROC AUC per epoch
    def list_auc_per_epoch(self, roc1_path: str = "ROC/ROC1", roc2_path: str = "ROC/ROC2",
                           epoch_subset: Optional[List[str]] = None) -> pd.DataFrame:
        """Return a DataFrame with columns: ['epoch_key', 'auc_ROC1', 'auc_ROC2'].
        epoch_subset can be a list of keys (e.g., ['ep1','ep5']) or None for all epochs.
        """
        keys = epoch_subset if epoch_subset is not None else self.get_epochs_sorted()
        rows = []
        for k in keys:
            tr = self.epochs.get(k)
            if tr is None:
                rows.append({"epoch_key": k, "auc_ROC1": np.nan, "auc_ROC2": np.nan})
                continue
            g1 = tr.Get(roc1_path)
            g2 = tr.Get(roc2_path)
            auc1 = AnalyzerResult.compute_auc(g1) if g1 is not None else float("nan")
            auc2 = AnalyzerResult.compute_auc(g2) if g2 is not None else float("nan")
            rows.append({"epoch_key": k, "auc_ROC1": auc1, "auc_ROC2": auc2})
        df = pd.DataFrame(rows)
        return df

    # --- max significance per epoch (user provided a th2 path, default 'main/significance')
    def list_max_significance_per_epoch(self, significance_th2_path: str = "main/significance",
                                        epoch_subset: Optional[List[str]] = None) -> pd.DataFrame:
        keys = epoch_subset if epoch_subset is not None else self.get_epochs_sorted()
        rows = []
        for k in keys:
            tr = self.epochs.get(k)
            if tr is None:
                rows.append({"epoch_key": k, "max_significance": np.nan})
                continue
            maxv = tr.get_max_th2d(significance_th2_path)
            rows.append({"epoch_key": k, "max_significance": maxv})
        return pd.DataFrame(rows)

    # --- list of p-values for many TProfile paths (returns DataFrame)
    def list_pchi2_for_profiles(self, profile_paths: List[str], epoch_subset: Optional[List[str]] = None) -> pd.DataFrame:
        """Compute p_chi2_uncorr for each profile path at each epoch.

        Returns a DataFrame indexed by epoch_key with columns equal to the profile_paths provided.
        If the entire column is missing for all epochs, the column values will be the string 'not available'.
        """
        keys = epoch_subset if epoch_subset is not None else self.get_epochs_sorted()
        # hold rows as dict
        table = []
        for k in keys:
            tr = self.epochs.get(k)
            row = {"epoch_key": k}
            if tr is None:
                # put NaNs for now
                for p in profile_paths:
                    row[p] = np.nan
            else:
                for p in profile_paths:
                    try:
                        obj = tr.Get(p)
                        pval = tr.p_chi2_uncorr(obj) if obj is not None else float("nan")
                    except Exception as e:
                        print(f"[Warning] Error computing p_chi2 for {p} at {k}: {e}")
                        pval = float("nan")
                    row[p] = pval
            table.append(row)
        df = pd.DataFrame(table).set_index("epoch_key")

        # Replace columns entirely NaN with 'not available'
        for col in df.columns:
            col_vals = df[col].values
            all_nan = True
            for val in col_vals:
                if not (isinstance(val, float) and math.isnan(val)):
                    all_nan = False
                    break
            if all_nan:
                df[col] = "not available"
        return df

    # --- compile many metrics into a single 2D array / DataFrame and save as CSV
    def compile_metrics_and_save_csv(self, out_csv_path: str,
                                     roc1_path: str = "ROC/ROC1", roc2_path: str = "ROC/ROC2",
                                     significance_th2_path: str = "main/significance",
                                     profile_paths: Optional[List[str]] = None,
                                     epoch_subset: Optional[List[str]] = None):
        """Compile AUCs, max significance, and p_chi2 profile pvalues into a single CSV.

        Missing values remain NaN; columns that are entirely missing are replaced with 'not available'.
        """
        # AUCs
        df_auc = self.list_auc_per_epoch(roc1_path=roc1_path, roc2_path=roc2_path, epoch_subset=epoch_subset)
        # sig
        df_sig = self.list_max_significance_per_epoch(significance_th2_path, epoch_subset=epoch_subset)
        # pchi2
        df_pchi2 = self.list_pchi2_for_profiles(profile_paths or [], epoch_subset=epoch_subset)

        # merge them on epoch_key
        df = df_auc.set_index("epoch_key").join(df_sig.set_index("epoch_key"), how="outer")
        if not df_pchi2.empty:
            df = df.join(df_pchi2, how="outer")

        # Ensure output folder exists
        out_dir = os.path.dirname(out_csv_path)
        if out_dir:
            if common_utils and hasattr(common_utils, "create_folder"):
                common_utils.create_folder(out_dir)
            else:
                os.makedirs(out_dir, exist_ok=True)

        # Save using pandas (which will write NaNs). We keep the columns as-is.
        df.to_csv(out_csv_path, index=True)
        print(f"Saved metrics CSV to {out_csv_path}")
        return df

    # --- simple plot of multiple ROC curves on same matplotlib axes
    def plot_rocs(self, epoch_keys: Optional[List[str]] = None, roc_path: str = "ROC/ROC1", ax=None,
                  show_legend: bool = True, title: Optional[str] = None):
        """Plot multiple ROC graphs (matplotlib). Returns (fig, ax).

        epoch_keys can be list like ['ep1','ep3'] or None for all epochs.
        """
        import matplotlib.pyplot as plt

        keys = epoch_keys if epoch_keys is not None else self.get_epochs_sorted()
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))
        else:
            fig = ax.figure

        for k in keys:
            tr = self.epochs.get(k)
            if tr is None:
                continue
            g = tr.Get(roc_path)
            if g is None:
                continue
            n = g.GetN()
            xs = np.array([g.GetPointX(i) for i in range(n)])
            ys = np.array([g.GetPointY(i) for i in range(n)])
            ax.plot(xs, ys, label=f"{k} (ep={tr.epoch})")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        if title:
            ax.set_title(title)
        if show_legend:
            ax.legend(fontsize="small")
        ax.grid(True)
        return fig, ax