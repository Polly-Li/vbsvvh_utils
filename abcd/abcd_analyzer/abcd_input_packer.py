# ABCD_input_packer.py
from __future__ import annotations  # defer type checking

import logging
import os
from array import array
from dataclasses import dataclass, field
from typing import Iterable, Optional, Tuple, Union, List

logger = logging.getLogger(__name__)

BinningDef = Union[
    Tuple[int, float, float],  # (nbin, min, max)
    Iterable[float],  # explicit bin edges
]

@dataclass
class ABCDInput:
    """
    Container for inputs to the ABCD analyzer.
    Provide at least one file list, var and weight column name.
    binning can be either (nbin, min, max) or array of bin edges.
    """

    # --------------------------------------------------
    # Input ROOT files
    # --------------------------------------------------
    sig_files: Optional[List[str]] = None
    bkg_files: Optional[List[str]] = None
    data_files: Optional[List[str]] = None

    # --------------------------------------------------
    # Variable column name
    # --------------------------------------------------
    var1: str = ""
    var2: str = ""

    # --------------------------------------------------
    # Binning definitions input
    # --------------------------------------------------
    binning1: BinningDef = field(default=None)
    binning2: BinningDef = field(default=None)

    # --------------------------------------------------
    # Weight column name
    # --------------------------------------------------
    weight_col: Optional[str] = "weight"

    # --------------------------------------------------
    # To be filled later (optimization results)
    # --------------------------------------------------
    var1_best_cut: Optional[float] = field(default=None, init=False)
    var2_best_cut: Optional[float] = field(default=None, init=False)

    # --------------------------------------------------
    # ROOT binning (internal, cached)
    # --------------------------------------------------
    nbin1: int = field(init=False)
    edges1: array = field(init=False, repr=False)

    nbin2: int = field(init=False)
    edges2: array = field(init=False, repr=False)

    # --------------------------------------------------
    # init stuff
    # --------------------------------------------------
    def __post_init__(self) -> None:
        self._validate_inputs()

        self.nbin1, self.edges1 = self._build_root_binning(self.binning1)
        self.nbin2, self.edges2 = self._build_root_binning(self.binning2)

        self.has_sig = bool(self.sig_files)
        self.has_bkg = bool(self.bkg_files)
        self.has_data = bool(self.data_files)

    # --------------------------------------------------
    # validation
    # --------------------------------------------------
    def _validate_inputs(self) -> None:
        if not self.var1 or not self.var2:
            raise ValueError("Both var1 and var2 must be specified")

        if self.binning1 is None or self.binning2 is None:
            raise ValueError("Both binning1 and binning2 must be provided")

        if not (self.sig_files or self.bkg_files or self.data_files):
            raise ValueError("No input files provided")

        for label, files in [
            ("sig_files", self.sig_files),
            ("bkg_files", self.bkg_files),
            ("data_files", self.data_files),
        ]:
            if files is None:
                continue
            if not isinstance(files, (list, tuple)):
                raise TypeError(f"{label} must be a list of file paths")
            for f in files:
                if not os.path.exists(f):
                    raise FileNotFoundError(f"File not found: {f}")
        if self.sig_files is None and self.bkg_files is None and self.data_files is None:
            raise ValueError("No files input?")

    def _build_root_binning(self, binning: BinningDef) -> Tuple[int, array]:
        """
        Convert binning definition into ROOT-style (nbin, array('d')).
        """
        if isinstance(binning, tuple):
            if len(binning) != 3:
                raise ValueError("Uniform binning must be (nbin, min, max)")
            return self._uniform_binning(*binning)

        return self._edges_binning(binning)
    
    @staticmethod
    def _uniform_binning(nbin: int, xmin: float, xmax: float) -> Tuple[int, array]:
        if nbin <= 0:
            raise ValueError("nbin must be positive")
        if xmin >= xmax:
            raise ValueError("xmin must be < xmax")

        step = (xmax - xmin) / nbin
        edges = [xmin + i * step for i in range(nbin + 1)]
        return nbin, array("d", edges)

    @staticmethod
    def _edges_binning(
        edges: Iterable[float],
    ) -> Tuple[int, array]:
        edges = list(edges)

        if len(edges) < 2:
            raise ValueError("At least two bin edges are required")

        if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise ValueError("Bin edges must be strictly increasing")

        return len(edges) - 1, array("d", edges)

    # --------------------------------------------------
    # ROOT stuff
    # --------------------------------------------------
    def binning1_root(self) -> Tuple[int, array]:
        """Return (nbin, edges) for var1."""
        return self.nbin1, self.edges1

    def binning2_root(self) -> Tuple[int, array]:
        """Return (nbin, edges) for var2."""
        return self.nbin2, self.edges2

    def binning2d_root(self) -> Tuple:
        """
        Return full ROOT Histo2D binning tuple:
        (nbinx, xedges, nbiny, yedges)
        """
        return self.nbin1, self.edges1, self.nbin2, self.edges2
