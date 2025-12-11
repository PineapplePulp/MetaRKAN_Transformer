import argparse
import sys, os
import time, datetime, signal, traceback, faulthandler
from train_wrapper import TrainerWrapper

def dump_traceback(label, sig, frame):
    print(f"\n=== Received {label} ({sig}): dumping main-thread traceback ===\n",
          file=sys.stderr)
    traceback.print_stack(frame, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()

# Handlers
def on_sigint(sig, frame):
    dump_traceback("SIGINT", sig, frame)
    # For interactive runs, I usually exit:
    sys.exit(1)

def on_sigterm(sig, frame):
    dump_traceback("SIGTERM", sig, frame)
    sys.exit(1)  # So SLURM sees job as finished

def on_usr1(sig, frame):
    dump_traceback("SIGUSR1", sig, frame)
    # Keep running so you can "peek" without killing the job

def on_usr2(sig, frame):
    global STOP_REQUESTED
    print("\n=== Received SIGUSR2: will request save+stop at next step ===\n",
          file=sys.stderr, flush=True)
    STOP_REQUESTED = True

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

def register_handlers():
    global STOP_REQUESTED
    signal.signal(signal.SIGINT,  on_sigint)
    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGUSR2, on_usr2)
    faulthandler.register(signal.SIGINT,  file=sys.stderr, chain=True)
    faulthandler.register(signal.SIGTERM, file=sys.stderr, chain=True)
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, chain=True)
    faulthandler.register(signal.SIGUSR2, file=sys.stderr, chain=True)
    
    print(f"[signals] handlers installed in pid={os.getpid()}",
          file=sys.stderr, flush=True)

def main():
    print("SCRIPT START:", datetime.datetime.now(), flush=True)
    times = {"script_start": time.time()}
    
    # Register handlers
    register_handlers()
    
    parser = argparse.ArgumentParser()
    TrainerWrapper.add_arguments(parser)
    trainer = TrainerWrapper(parser.parse_args(sys.argv[1:]), times)
    try:
        trainer.train()
    finally:
        print_summary(times)

if __name__ == "__main__":
    main()
