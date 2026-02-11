import argparse
import sys, os
import time, datetime, signal, traceback, faulthandler
from train_wrapper import TrainerWrapper

def main():
    parser = argparse.ArgumentParser()
    TrainerWrapper.add_arguments(parser)
    trainer = TrainerWrapper(parser.parse_args())
    trainer.train()


if __name__ == "__main__":
    main()
