import argparse
import sys, os
import time, datetime, signal, traceback, faulthandler
from train_wrapper import TrainerWrapper
from fine_tune_wrapper import FineTuneWrapper


def main():
    # 1. Create a "base" parser to check for the fine_tune flag
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument('--fine_tune', action='store_true')
    
    # 2. Parse only the known args to see if --fine_tune was passed
    # This ignores other flags that aren't defined yet
    args, _ = base_parser.parse_known_args()

    # 3. Create the actual parser for the full configuration
    parser = argparse.ArgumentParser()
    
    # Re-add fine_tune so it shows up in the help menu and final args
    parser.add_argument('--fine_tune', action='store_true')
    if not args.fine_tune:
        TrainerWrapper.add_arguments(parser)
        trainer = TrainerWrapper(parser.parse_args())
    else:
        FineTuneWrapper.add_arguments(parser)
        trainer = FineTuneWrapper(parser.parse_args())
    trainer.train()


if __name__ == "__main__":
    main()
