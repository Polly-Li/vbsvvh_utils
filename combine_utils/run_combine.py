#this is to get combine result so cmsenv is necessary
import subprocess
import tempfile
import os, uuid
from configs.paths import base_dir
from combine_utils.datacard_template import build_abcd_card, build_twobin_card

def run_combine(sig,bkg,uncertainty_bkg,obs=None,print_datacard=True):

    # --- Build datacard text ---
    card_text = build_twobin_card(
        sig=sig,
        bkg=bkg,
        uncertainty_bkg=uncertainty_bkg,
        observation=obs
    )

    # --- Create a unique temporary file ---
    # Using uuid ensures no collisions even with multiprocessing
    unique_id = uuid.uuid4().hex
    tmp_card_path = os.path.join(
        tempfile.gettempdir(),
        f"combine_datacard_{unique_id}.txt"
    )

    with open(tmp_card_path, "w") as f:
        f.write(card_text)

    # --- Optionally print the datacard ---
    if print_datacard:
        print("=== Datacard ===")
        print(card_text)
        print("================")

    # --- Run combine ---
    try:
        result = subprocess.run(
            ["combine", tmp_card_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True
        )
        output = result.stdout
    except subprocess.CalledProcessError:
        os.remove(tmp_card_path)
        print('debug info: limit failed at',sig,bkg,uncertainty_bkg,obs,print_datacard)
        return {"ll":-1,"l":-1,"m":-1,"u":-1,"uu":-1}

    # --- Clean up temp file ---
    os.remove(tmp_card_path)

    # --- Parse expected limits ---
    limits = {"ll":-1,"l":-1,"m":-1,"u":-1,"uu":-1}
    for line in output.splitlines():
        if "Expected  2.5%" in line:
            limits["ll"] = float(line.split("<")[-1].strip())
        elif "Expected 16.0%" in line:
            limits["l"] = float(line.split("<")[-1].strip())
        elif "Expected 50.0%" in line:
            limits["m"] = float(line.split("<")[-1].strip())
        elif "Expected 84.0%" in line:
            limits["u"] = float(line.split("<")[-1].strip())
        elif "Expected 97.5%" in line:
            limits["uu"] = float(line.split("<")[-1].strip())
            
    for line in output.splitlines():
        if "Observed Limit" in line and limits['m']==-1:
            limits["m"] = float(line.split("<")[-1].strip())
        
    print(output)
    print(limits)

    return limits


def run_combine_hybridnew(sig, bkg):
    template_path = f"{base_dir}/combine_utils/datacard_template.txt"

    # Read and modify datacard
    with open(template_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.startswith("rate"):
            new_lines.append(f"rate      {sig} {bkg}\n")
        elif line.startswith("observation"):
            new_lines.append(f"observation {sig+bkg}\n")
        else:
            new_lines.append(line)
    print(new_lines)

    # Write to a temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as tmp_card:
        tmp_card.writelines(new_lines)
        tmp_card_path = tmp_card.name

    # Run combine and capture output
    try:
        result = subprocess.run(
            ["combine", "-H", "AsymptoticLimits", "-M", "HybridNew", tmp_card_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True
        )
        output = result.stdout
        print(output)
    except subprocess.CalledProcessError:
        os.remove(tmp_card_path)
        raise RuntimeError("combine command failed")

    # Clean up temp file
    os.remove(tmp_card_path)

    # Parse expected limits
    limit = 0
    for line in output.splitlines():
        if "Limit:" in line:
            limit_str = line.split("<")[-1].strip().split()[0]  # gets '160.095'
            limit = float(limit_str)

    return limit 


def run_combine_abcd(sig, bkg, uncertainty_sig=None, uncertainty_bkg=None, observation=None,
                     ordering=['sig_region','B','C','D'],
                     print_datacard=True,isdata=False):
    """
    Build ABCD datacard using build_abcd_card(), write to a unique temp file,
    run combine, parse limits, and return dict of expected limits.
    """

    # --- Build datacard text ---
    card_text = build_abcd_card(
        sig=sig,
        bkg=bkg,
        uncertainty_sig=uncertainty_sig,
        uncertainty_bkg=uncertainty_bkg,
        observation=observation,
        ordering=ordering,
        isdata=isdata
    )

    # --- Create a unique temporary file ---
    # Using uuid ensures no collisions even with multiprocessing
    unique_id = uuid.uuid4().hex
    tmp_card_path = os.path.join(
        tempfile.gettempdir(),
        f"abcd_card_{unique_id}.txt"
    )

    with open(tmp_card_path, "w") as f:
        f.write(card_text)

    # --- Optionally print the datacard ---
    if print_datacard:
        print("=== Datacard ===")
        print(card_text)
        print("================")
    
    # --- Run combine ---
    try:
        result = subprocess.run(
            ["combine",'-t','-1', tmp_card_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True
        )
        output = result.stdout
    except subprocess.CalledProcessError:
        os.remove(tmp_card_path)
        raise RuntimeError("combine command failed")

    # --- Clean up temp file ---
    os.remove(tmp_card_path)

    # --- Parse expected limits ---
    limits = {}
    for line in output.splitlines():
        if "Expected  2.5%" in line:
            limits["ll"] = float(line.split("<")[-1].strip())
        elif "Expected 16.0%" in line:
            limits["l"] = float(line.split("<")[-1].strip())
        elif "Expected 50.0%" in line:
            limits["m"] = float(line.split("<")[-1].strip())
        elif "Expected 84.0%" in line:
            limits["u"] = float(line.split("<")[-1].strip())
        elif "Expected 97.5%" in line:
            limits["uu"] = float(line.split("<")[-1].strip())

    return limits

if __name__ == "__main__":
    result = run_combine(sig=1.0, bkg=0.5,obs=1)
    print(result)

