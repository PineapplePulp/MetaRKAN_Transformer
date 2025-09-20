import argparse
import sys
from train_wrapper import TrainerWrapper

def main():
    parser = argparse.ArgumentParser()
    TrainerWrapper.add_arguments(parser)
    trainer = TrainerWrapper(parser.parse_args(sys.argv[1:]))
    trainer.train()


main()
