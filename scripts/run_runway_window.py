"""Run the pinned Runway evaluator until the next episode risks a Slurm timeout."""
import os
from pathlib import Path
import resource
import sys
import time


class WindowClosed(Exception):
    """The previous episode is on disk and the next one may exceed the limit."""


def run_window(runner, end_time, clock=time.time):
    """Keep Runway's episode order, policy, scoring and resume logic intact."""
    original = runner.run_episode
    completed = 0
    longest = 0.0
    started = time.monotonic()

    def timed_episode(*args, **kwargs):
        nonlocal completed, longest
        start = clock()
        remaining = end_time - start
        # Leave time to validate saved records and close the container.
        if remaining < 90 + max(60, 1.5 * longest):
            if not completed:
                raise RuntimeError("Too little time for the first episode after startup.")
            raise WindowClosed
        result = original(*args, **kwargs)
        duration = clock() - start
        longest = max(longest, duration)
        completed += 1
        if completed == 1:
            print(f"First episode took {duration:.1f} s. Elapsed time since evaluator "
                  f"startup is {time.monotonic() - started:.1f} s.", flush=True)
        return result

    runner.run_episode = timed_episode
    try:
        runner.main()
    except WindowClosed:
        print(f"Paused before the next episode. This allocation saved {completed} episodes.",
              flush=True)
        return False
    finally:
        runner.run_episode = original
        if sys.platform.startswith("linux"):
            peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(f"Evaluator peak host memory was {peak_kib / 2**20:.2f} GiB. "
                  f"The longest episode took {longest:.1f} s.", flush=True)
    return True


if __name__ == "__main__":
    # The batch script runs from the pinned Praxis checkout.
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import run_sim_eval

    deadline = int(os.environ["SLURM_JOB_END_TIME"])
    if not run_window(run_sim_eval, deadline):
        sys.exit(75)
