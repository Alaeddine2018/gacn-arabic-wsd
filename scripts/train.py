"""Run the training jobs. Start one process per GPU; they share the job list through claim files,
and a job whose result already exists is skipped, so a session can be resumed.

    python scripts/train.py --out out --gpu 0 &
    python scripts/train.py --out out --gpu 1

--only restricts the run to jobs whose name starts with one of the given prefixes, e.g.
--only gacn__arabert__grouped__,concat__arabert__grouped__
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from gacn.train import job_list, run_job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--budget_h", type=float, default=10.5, help="stop starting new jobs after this many hours")
    a = ap.parse_args()

    os.makedirs(f"{a.out}/jobs", exist_ok=True)
    os.makedirs(f"{a.out}/claims", exist_ok=True)
    device = torch.device(f"cuda:{a.gpu}")
    t0 = time.time()
    for job in job_list():
        if a.only and not any(job["name"].startswith(p) for p in a.only.split(",")):
            continue
        if os.path.exists(f"{a.out}/jobs/{job['name']}.json"):
            continue
        if time.time() - t0 > a.budget_h * 3600:
            print("time budget reached, stopping before", job["name"])
            break
        try:
            os.close(os.open(f"{a.out}/claims/{job['name']}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue            # the other GPU took it
        try:
            run_job(job, a.out, device)
        except Exception:
            traceback.print_exc()
            os.remove(f"{a.out}/claims/{job['name']}")


if __name__ == "__main__":
    main()
