import numbers
import numpy as np

def build_twobin_card(sig, bkg, uncertainty_bkg, observation=None):
    """
    Returns a fully formatted ABCD datacard string.

    - Reorders sig/bkg/err_bkg according to `ordering`
    - Computes observations if not given
    """

    err_bkg = normalize_err(uncertainty_bkg,bkg)
    
    if observation is None:
        obs = sig+bkg
    else:
        obs = observation
    return twobin_template.format(sig=sig,bkg=bkg,obs=obs,err_bkg = err_bkg)


def reorder_array(arr, ordering):
    """
    Reorder a 4-element array according to a user-specified ordering.
    ordering example: ['D','C','B','sig_region']
    
    Always return an array in ABCD order.
    """
    # mapping from ordering keywords to ABCD indices
    ORDER_MAP = {
        'sig_region': 'A',
        'A': 'A',
        'B': 'B',
        'C': 'C',
        'D': 'D'
    }

    ABC_INDEX = ['A', 'B', 'C', 'D']

    # Convert user ordering into ABCD labels
    labeled_order = [ORDER_MAP[o] for o in ordering]

    # Create mapping input_index → letter
    # Example: ['D','C','B','A'] means:
    #   input[0] is D → goes to index 3
    #   input[1] is C → goes to index 2
    #   input[2] is B → goes to index 1
    #   input[3] is A → goes to index 0
    out = [0] * 4
    for i, region_letter in enumerate(labeled_order):
        target_index = ABC_INDEX.index(region_letter)
        out[target_index] = arr[i]

    return out  # always [A,B,C,D]


def calculate_sig_plus_bkg(sig, bkg):
    """
    Compute ABCD observations.

    Rules:
      obs[A] = predicted signal-region count = B * C / D + sig[A]
      obs[B] = sig[B] + bkg[B]
      obs[C] = sig[C] + bkg[C]
      obs[D] = sig[D] + bkg[D]

    Handles arbitrary ordering of the input sig/bkg arrays.
    """

    total = [sig[i]+bkg[i] for i in range(4)]
    # prediction for signal region
    pred_A = total[1]*total[2]/total[3] if total[3]!=0 else -1

    return [
        pred_A,
        total[1],
        total[2],
        total[3]
    ]

def normalize_err(uncertainty_bkg,bkg):
    #normalize sigma against bkg by nom_err = 1 + uncertainty / bkg
    result = []
    if isinstance(bkg, numbers.Number):
        if bkg <= 0:
            return -1
        else:
            return 1+uncertainty_bkg/bkg
    else:
        for i in range(4):
            if bkg[i]<=0:
                result.append(-1)
            else:
                result.append(1+uncertainty_bkg[i]/bkg[i])
        return result


def build_abcd_card(sig, bkg, uncertainty_sig= None,uncertainty_bkg=None, observation=None,
                    ordering=['sig_region', 'B', 'C', 'D'],isdata=False):
    """
    Returns a fully formatted ABCD datacard string.

    - Reorders sig/bkg/err_bkg according to `ordering`
    - Computes observations if not given
    """


    err_sig = normalize_err(uncertainty_sig,sig)
    err_bkg = normalize_err(uncertainty_bkg,bkg)

    if ordering != ['sig_region', 'B', 'C', 'D']:
        sig_ordered = reorder_array(sig, ordering)
        bkg_ordered = reorder_array(bkg, ordering)
        sig_err_ordered = reorder_array(err_sig, ordering)
        bkg_err_ordered = reorder_array(err_bkg, ordering)
    else:
        sig_ordered = sig
        bkg_ordered = bkg
        sig_err_ordered = err_sig
        bkg_err_ordered = err_bkg
    sigA, sigB, sigC, sigD = sig_ordered
    bkgA, bkgB, bkgC, bkgD = bkg_ordered
    errsigA, errsigB, errsigC, errsigD = sig_err_ordered 
    errbkgA, errbkgB, errbkgC, errbkgD = bkg_err_ordered 
    if errbkgA == -1:
        errbkgA = '-'

    if isdata:
        if observation is None:
            obsA, obsB, obsC, obsD = bkg_ordered
        else:
            obsA, obsB, obsC, obsD = reorder_array(observation, ordering)
    else:
        if observation is None:
            obsA, obsB, obsC, obsD = calculate_sig_plus_bkg(sig_ordered, bkg_ordered)
        else:
            obsA, obsB, obsC, obsD = reorder_array(observation, ordering)

    # Fill template
    return abcd_template.format(
        sigA=sigA, sigB=sigB, sigC=sigC, sigD=sigD,
        bkgA=bkgA, bkgB=bkgB, bkgC=bkgC, bkgD=bkgD,
        errsigA=errsigA, errsigB=errsigB, errsigC=errsigC, errsigD=errsigD,
        errbkgA=errbkgA, 
        bkgB_low=max(0,bkgB-errbkgB), bkgB_up=bkgB+errbkgB,
        bkgC_low=max(0,bkgC-errbkgC), bkgC_up=bkgC+errbkgC,
        bkgD_low=max(0,bkgD-errbkgD), bkgD_up=bkgD+errbkgD,
        obsA=obsA, obsB=obsB, obsC=obsC, obsD=obsD,
    )


# --- ABCD datacard ---
abcd_template = """imax 4 number of channels
jmax 1 number of backgrounds
kmax * number of nuisance parameters
--------------------------------------------------------------------------------------------------------------------------------
bin             A               B               C               D
observation     {obsA}          {obsB}          {obsC}          {obsD}
--------------------------------------------------------------------------------------------------------------------------------
bin             A               B               C               D               A               B               C               D
process         bkg             bkg             bkg             bkg             Sig             Sig             Sig             Sig
process         1               1               1               1               0               0               0               0 
rate            1               1               1               1               {sigA}          {sigB}          {sigC}          {sigD}
--------------------------------------------------------------------------------------------------------------------------------   
bkgA    lnN     {errbkgA}       -               -               -               -               -               -               -      
sigA    lnN     -               -               -               -               {errsigA}       -               -               -
sigB    lnN     -               -               -               -               -               {errsigB}       -               -
sigC    lnN     -               -               -               -               -               -               {errsigC}       -
sigD    lnN     -               -               -               -               -               -               -               {errsigD}
--------------------------------------------------------------------------------------------------------------------------------
A   rateParam   A   bkg (@0*@1/@2) B,C,D
B   rateParam   B   bkg {bkgB} [{bkgB_low},{bkgB_up}]
C   rateParam   C   bkg {bkgC} [{bkgC_low},{bkgC_up}]
D   rateParam   D   bkg {bkgD} [{bkgD_low},{bkgD_up}]
"""

twobin_template = """imax *  number of channels
jmax *  number of backgrounds
kmax *  number of nuisance parameters (sources of systematic uncertainties)
-------------------------------------------
bin bin1
observation {obs}
-------------------------------------------
bin       bin1  bin1
process   sig   bkg
process   0     1
rate      {sig}  {bkg}
-------------------------------------------
bkg_stat lnN - {err_bkg}
"""