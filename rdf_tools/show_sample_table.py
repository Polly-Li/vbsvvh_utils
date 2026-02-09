import json
import os
import re
import csv

from tools.csv_to_table import csv_to_table
from utils.common_utils import print_dict_table,print_table

BASE_DIR = '/home/users/pyli/projects/vbsvvh_utils/output/sample_info/'
input_name = "sample_list.json"
input_json = os.path.join(BASE_DIR,input_name)
output_csv = os.path.join(BASE_DIR,"sample_list.csv")
output_pdf = os.path.join(BASE_DIR,"sample_list.pdf")

save_output = False

def strip_after_run(filename):
    """
    Drop anything after '_Run'
    """
    return re.split(r"_Run", filename, maxsplit=1)[0]


def check_file_same_across_year(sample_year_dict, process, sample_name):
    """
    Check whether stripped filenames are the same across years.
    Returns the chosen stripped name (from the first year).
    """
    stripped = {}
    for year, fname in sample_year_dict.items():
        stripped[year] = strip_after_run(os.path.basename(fname))

    unique_names = set(stripped.values())
    chosen = list(stripped.values())[0]

    if len(unique_names) > 1:
        print(
            f"[WARNING] Filename mismatch across years for "
            f"process={process}, sample_name={sample_name}:"
        )
        for y, n in stripped.items():
            print(f"  {y}: {n}")
        print(f"  -> using: {chosen}")

    return chosen


def sum_sumws_over_year(sumws_year_dict):
    """
    Sum sumws over all years
    """
    return sum(v for v in sumws_year_dict.values() if v is not None)


def main(
    input_json=input_json,
    output_name=output_pdf,
):

    with open(input_json) as f:
        data = json.load(f)

    filename_tree = data["filename"]
    sumws_tree = data["sumws"]

    rows = []

    # Loop structure:
    # category -> process(sample_type) -> sample_name -> year
    for category in filename_tree:
        if category=="bkg":
            for process in filename_tree[category]:
                for sample_name in filename_tree[category][process]:
                    file_years = filename_tree[category][process][sample_name]
                    sumws_years = sumws_tree[category][process][sample_name]

                    clean_name = check_file_same_across_year(
                        file_years, process, sample_name
                    )
                    total_sumws = sum_sumws_over_year(sumws_years)

                    rows.append({
                        "process": process,
                        "sample_name": clean_name,
                        "sumws": total_sumws,
                    })
        if category=="sig":
            for process in filename_tree[category]:
                for sample_name in filename_tree[category][process]:
                    file_years = filename_tree[category][process][sample_name]
                    sumws_years = sumws_tree[category][process][sample_name]

                    clean_name = check_file_same_across_year(
                        file_years, process, sample_name
                    )
                    total_sumws = sum_sumws_over_year(sumws_years)

                    rows.append({
                        "process": process,
                        "sample_name": clean_name,
                        "sumws": total_sumws,
                    })


    if save_output:
        # Write CSV
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["process", "sample_name", "sumws"]
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"Wrote CSV: {output_csv}")
    else:
        print("output is not saved.")
    sample_table = [[row["process"],row["sample_name"],row["sumws"]] for row in rows]
    print_table(sample_table,header=["process","sample name","sumws"])



    # # Produce PDF table
    # csv_to_table(
    #     csv_files=[output_csv],
    #     output_file=output_name,
    #     set_roundoff=False,
    #     order_col=None,
    #     needed_columns=["process", "sample_name", "sumws"],
    # )


if __name__ == "__main__":
    main()
