# abcd/abcdnet_analyzer.py

import argparse
import logging
import sys

from abcd.abcdnet_reader import build_analyzer, read_config


def setup_logging(
    level=logging.INFO,
    log_file=None,
):
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file is not None:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=handlers,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ml-name", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    setup_logging(
        level=logging.INFO,
        log_file="abcd.log",
    )

    config = read_config(args.config)
    analyzer = build_analyzer(args.ml_name, config, args)

    analyzer.book_input_histograms()
    analyzer.run_abcd_scan()
    analyzer.compute_significance()
    analyzer.write(args.output)


if __name__ == "__main__":
    main()
