"""expect input json
{
  "varlist": ["Met_pt", "Jet_eta"],
  "weight_names": ["nominal", "qcd_only"],
  "conditions": {
    "nominal": "",
    "qcd_only": "sample_name == \"QCD\""
  },
  "reweighting_table": {
    "cell_0": {
      "lower_edges": [0.0, -2.4],
      "upper_edges": [50.0, 0.0],
      "weight": [1.02, 0.98],
      "uncertainty": [0.05, 0.07]
    },
    "cell_1": {
      "lower_edges": [50.0, -2.4],
      "upper_edges": [9999.0, 0.0],
      "weight": [1.10, 1.03],
      "uncertainty": [0.06, 0.08]
    }
  }
}
"""



import json
from typing import List, Dict

class ReweightingCodeBuilder:
    def __init__(self, json_file: str):
        with open(json_file, "r") as f:
            self.data = json.load(f)

        self.varlist: List[str] = self.data["varlist"]
        self.weight_names: List[str] = self.data["weight_names"]
        self.conditions: Dict[str, str] = self.data.get("conditions", {})
        self.cells: Dict[str, dict] = self.data["reweighting_table"]

        self._validate()

    def _validate(self):
        for cname, cell in self.cells.items():
            nvar = len(self.varlist)
            if not (
                len(cell["lower_edges"]) == 
                len(cell["upper_edges"]) == nvar
            ):
                raise ValueError(f"{cname}: dimension mismatch")

            if len(cell["weight"]) != len(self.weight_names):
                raise ValueError(f"{cname}: weight length mismatch")

    # --------------------------------------------------
    # helpers
    # --------------------------------------------------

    def _range_condition(self, cell: dict) -> str:
        """
        Build N-D range condition:
        (x>=a && x<b) && (y>=c && y<d) && ...
        """
        conds = []
        for v, lo, up in zip(
            self.varlist,
            cell["lower_edges"],
            cell["upper_edges"],
        ):
            conds.append(f"({v} >= {lo} && {v} < {up})")
        return " && ".join(conds)

    def _cell_weight(self, cell: dict, widx: int) -> float:
        return cell["weight"][widx]

    # --------------------------------------------------
    # public API
    # --------------------------------------------------

    def generate_cpp_function(
        self,
        weight_name: str,
        func_tag: int = 0,
        weight_col: str = "weight",
        sample_name_col: str = "name",
    ) -> str:
        """
        Generate a full C++ function for ONE weight.
        """

        if weight_name not in self.weight_names:
            raise KeyError(f"Unknown weight: {weight_name}")

        widx = self.weight_names.index(weight_name)
        condition = self.conditions.get(weight_name, "").strip()

        func_name = f"get_{weight_name}_{func_tag}"

        args = ", ".join(
            [f"const float &{v}" for v in self.varlist]
            + [f"const float &{weight_col}", "const std::string &name"]
        )

        cpp = [f"float {func_name}({args}) {{"]

        if condition:
            cpp.append(f"  if (!({condition})) return {weight_col};")

        for cell in self.cells.values():
            cond = self._range_condition(cell)
            w = self._cell_weight(cell, widx)
            cpp.append(
                f"  if ({cond}) return {w} * {weight_col};"
            )

        cpp.append(f"  return {weight_col};")
        cpp.append("}")

        return "\n".join(cpp)

    def generate_all_cpp(self, func_tag: int = 0) -> Dict[str, str]:
        """
        Return {weight_name: cpp_code}
        """
        out = {}
        for w in self.weight_names:
            out[w] = self.generate_cpp_function(w, func_tag)
        return out
