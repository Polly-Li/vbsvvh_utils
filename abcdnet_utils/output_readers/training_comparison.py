import os
import re
import math
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from abcdnet_utils.helpers.analyzed_result_reader import AnalyzerResult
from abcdnet_utils.helpers.result_epoch_reader import EpochResult

# ---------------------------
# TrainingComparison
# ---------------------------
class TrainingComparison:
    """Compare multiple TrainingRun objects."""

    def __init__(self, runs: Dict[str, AnalyzerResult]):
        """
        runs: dict name -> TrainingRun
        """
        self.runs = runs

    def aucs_at_epoch(self, epoch_key: str, roc1_path: str = "ROC/ROC1", roc2_path: str = "ROC/ROC2") -> Dict[str, Tuple[float, float]]:
        """Return dict {run_name: (auc1, auc2)} for given epoch_key (e.g. 'ep10')."""
        out = {}
        for name, run in self.runs.items():
            tr = run.epochs.get(epoch_key)
            if tr is None:
                out[name] = (float("nan"), float("nan"))
            else:
                g1 = tr.Get(roc1_path)
                g2 = tr.Get(roc2_path)
                out[name] = (EpochResult.compute_auc(g1) if g1 else float("nan"),
                             EpochResult.compute_auc(g2) if g2 else float("nan"))
        return out

    def compare_auc_over_epochs(self, epoch_keys: Optional[List[str]] = None, roc1_path: str = "ROC/ROC1"):
        """Return a DataFrame with rows=epoch_keys and columns=run_name (AUC values for ROC1)."""
        # collect epoch set
        if epoch_keys is None:
            epoch_keys = set()
            for run in self.runs.values():
                epoch_keys.update(run.get_epochs_sorted())
            epoch_keys = sorted(list(epoch_keys), key=lambda k: (int(re.match(r"ep(\d+)", k).group(1)) if re.match(r"ep(\d+)", k) else float("inf")))
        rows = []
        for k in epoch_keys:
            row = {"epoch_key": k}
            for name, run in self.runs.items():
                val = float("nan")
                tr = run.epochs.get(k)
                if tr:
                    g = tr.Get(roc1_path)
                    if g:
                        val = EpochResult.compute_auc(g)
                row[name] = val
            rows.append(row)
        df = pd.DataFrame(rows).set_index("epoch_key")
        return df

    # simple plotting helper for AUC over epochs across runs
    def plot_auc_comparison(self, epoch_keys: Optional[List[str]] = None, roc_path: str = "ROC/ROC1", ax=None):
        import matplotlib.pyplot as plt
        df = self.compare_auc_over_epochs(epoch_keys=epoch_keys, roc1_path=roc_path)
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        else:
            fig = ax.figure
        for col in df.columns:
            ax.plot(df.index, df[col], marker='o', label=col)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("AUC")
        ax.legend()
        ax.grid(True)
        return fig, ax
