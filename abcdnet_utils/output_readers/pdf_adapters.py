from tools.pdf_maker_utils.building_blocks import PlotBlock

class AnalyzerPDFAdapter:
    def __init__(self, analyzer):
        self.a = analyzer


    def _get(self, path):
        obj = self.a.Get(path)
        if obj is None:
            raise KeyError(f"Object not found in ROOT file: '{path}'")
        return obj
    
    @staticmethod
    def _is_th1(obj):
        return obj.InheritsFrom("TH1") and not obj.InheritsFrom("TH2")

    @staticmethod
    def _is_th2(obj):
        return obj.InheritsFrom("TH2")

    @staticmethod
    def _is_tgraph(obj):
        return obj.InheritsFrom("TGraph")



    # --------------------------------------------------
    # Public generic plot builder
    # --------------------------------------------------

    def to_plot_block(
        self,
        paths,
        *,
        xlabel=None,
        ylabel=None,
        title=None,
        same=False,
    ):
        """
        Convert ROOT object(s) into a PlotBlock.

        Parameters
        ----------
        paths : str or list[str]
            ROOT path(s), e.g. "loss/train_loss"
        same : bool
            If True, overlay multiple plots (ROOT 'same')
        """

        if isinstance(paths, str):
            paths = [paths]

        objs = [self._get(p) for p in paths]

        # ---- Single object case
        if len(objs) == 1:
            obj = objs[0]
            return self._single_object_to_block(
                obj,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title or paths[0],
            )

        # ---- Multiple object case (overlay)
        if not same:
            raise ValueError(
                "Multiple paths provided but same=False. "
                "Did you mean to overlay?"
            )

        return self._overlay_to_block(
            objs,
            labels=paths,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
        )

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _single_object_to_block(self, obj, **kwargs):
        if self._is_th2(obj):
            return PlotBlock.from_th2(obj, **kwargs)

        if self._is_th1(obj):
            return PlotBlock.from_th1(obj, **kwargs)

        if self._is_tgraph(obj):
            return PlotBlock.from_tgraph(obj, **kwargs)

        raise TypeError(
            f"Unsupported ROOT object type: {obj.ClassName()}"
        )

    def _overlay_to_block(self, objs, labels=None, **kwargs):
        """
        Overlay multiple objects of the same ROOT type.
        """

        first = objs[0]

        # ---- Ensure same type
        for o in objs[1:]:
            if o.ClassName() != first.ClassName():
                raise TypeError(
                    "Cannot overlay different ROOT types: "
                    f"{first.ClassName()} vs {o.ClassName()}"
                )

        if self._is_th1(first):
            return PlotBlock.from_th1_list(
                objs,
                labels=labels,
                #**kwargs
            )

        if self._is_tgraph(first):
            return PlotBlock.from_tgraph_list(
                objs,
                labels=labels,
                **kwargs
            )

        raise TypeError(
            f"Overlay not supported for type {first.ClassName()}"
        )

    def loss_curves(self):
        blocks = []
        loss_dict = self.a.get_loss()

        for name, hist in loss_dict.items():
            if hist:
                blocks.append(
                    PlotBlock.from_th1(
                        hist,
                        xlabel="epoch",
                        ylabel=name,
                        title=name
                    )
                )
        return blocks

    def roc_curves(self):
        blocks = []
        if self.a.get_ROC1():
            blocks.append(
                PlotBlock.from_tgraph(
                    self.a.get_ROC1(),
                    xlabel="FPR",
                    ylabel="TPR",
                    title="ROC1"
                )
            )
        if self.a.get_ROC2():
            blocks.append(
                PlotBlock.from_tgraph(
                    self.a.get_ROC2(),
                    xlabel="FPR",
                    ylabel="TPR",
                    title="ROC2"
                )
            )
        return blocks

    def significance_map(self):
        h = self.a.Get("common/significance")
        if h:
            return PlotBlock.from_th2(
                h,
                xlabel=self.a.var1,
                ylabel=self.a.var2,
                title="Significance"
            )
        return None

    def find_best_abcd_bin(self, override_bin=None):
        """
        Returns (ix, iy) of the ABCD bin with the lowest positive limit.
        """
        if override_bin is not None:
            return override_bin

        h = self.a.Get("limit")
        if h is None:
            raise RuntimeError("limit histogram not found")

        best = None
        best_bin = None

        for ix in range(1, h.GetNbinsX() + 1):
            for iy in range(1, h.GetNbinsY() + 1):
                v = h.GetBinContent(ix, iy)
                if v <= 0:
                    continue
                if best is None or v < best:
                    best = v
                    best_bin = (ix, iy)

        if best_bin is None:
            raise RuntimeError("No positive limit found")

        return best_bin
    
    def _get_bin_value(self, key, ix, iy):
        h = self.a.Get(key)
        if h is None:
            raise RuntimeError(f"Missing histogram: {key}")
        return h.GetBinContent(ix, iy)
    
    def get_abcd_barchart_data(self, region="sig", override_bin=None):
        """
        Returns (bins, values, errors)
        suitable for PlotBlock.create_barchart
        """
        ix, iy = self.find_best_abcd_bin(override_bin)

        base = f"{region}/{region}"

        values = [
            self._get_bin_value(f"{base}_value_A", ix, iy),
            self._get_bin_value(f"{base}_value_B", ix, iy),
            self._get_bin_value(f"{base}_value_C", ix, iy),
            self._get_bin_value(f"{base}_value_D", ix, iy),
            self._get_bin_value(f"{base}_pred", ix, iy),
        ]

        errors = [
            self._get_bin_value(f"{base}_err_A", ix, iy),
            self._get_bin_value(f"{base}_err_B", ix, iy),
            self._get_bin_value(f"{base}_err_C", ix, iy),
            self._get_bin_value(f"{base}_err_D", ix, iy),
            self._get_bin_value(f"{base}_total_err", ix, iy),
        ]

        bins = ["A", "B", "C", "D", "Pred"]

        return bins, values, errors