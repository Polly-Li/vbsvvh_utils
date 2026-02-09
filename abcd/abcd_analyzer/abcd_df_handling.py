# abcd/abcd_analyzer/abcd_df_handling.py
import logging

from utils.rdf_handling import decode_sample_code, read_root

logger = logging.getLogger(__name__)


def load_dataframe(files, reweight=None, blind=None):
    df = read_root(files)
    df = decode_sample_code(df)

    if reweight is not None:
        df = df.Redefine("weight", reweight)

    if blind is not None:
        df = df.Filter(blind)

    return df
