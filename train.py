import argparse
import sys
import time, datetime, signal
from train_wrapper import TrainerWrapper

def print_summary(times):
    print("SUMMARY OF TIMES")

    # (label, start_key, end_key)
    spans = [
        ("script_start to before_model", "script_start", "before_model"),
        ("time to load model", "before_model", "after_model"),
        ("after_model to before_data", "after_model", "before_data"),
        ("time to load datasets", "before_data", "after_data"),
        ("after_data to before_trainer", "after_data", "before_trainer"),
        ("time to load trainer", "before_trainer", "after_trainer"),
        ("after_trainer to train_start", "after_trainer", "train_start"),
        ("time to train", "train_start", "train_finish"),
    ]

    keys = set(times.keys())

    for label, start, end in spans:
        if start in keys and end in keys:
            try:
                delta = times[end] - times[start]
            except Exception as e:
                print(f"{label}: ERROR ({e})")
            else:
                print(f"{label}: {delta}")
        else:
            missing = [k for k in (start, end) if k not in keys]
            print(f"{label}: skipped (missing {', '.join(missing)})")

    print("Key list:", list(times.keys()))

def setup_sigterm_handler(times):
    """Attach a SIGTERM handler that prints summary timing info."""

    def handle_sigterm(signum, frame):
        print("\nReceived SIGTERM — dumping timing info before exit.\n")
        print_summary(times)
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_sigterm)

def main():
    print("SCRIPT START:", datetime.datetime.now(), flush=True)
    times = {"script_start": time.time()}
    setup_sigterm_handler(times)
    parser = argparse.ArgumentParser()
    TrainerWrapper.add_arguments(parser)
    trainer = TrainerWrapper(parser.parse_args(sys.argv[1:]), times)
    try:
        trainer.train()
    finally:
        print_summary(times)

main()
