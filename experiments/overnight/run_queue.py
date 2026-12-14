"""Overnight queue 2026-12-12 (approved plan). One job at a time; a failing step is logged and skipped; the laptop is kept
awake only while this process runs (SetThreadExecutionState); the last step writes experiments/overnight/REPORT.md.
Launch detached (repo root):  powershell Start-Process ... python experiments/overnight/run_queue.py
Progress: experiments/overnight/status.json and logs/<step>.log
"""
import ctypes, json, subprocess, sys, time, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "overnight"
GPU_PY = r"C:\Users\navra\anaconda3\envs\ginn_o_311_gpu\python.exe"
RN = "experiments/ginn_exact/run_night.py"
STEPS = [  # (name, command, timeout minutes)
    ("C0_2d_search2000", [GPU_PY, "experiments/pde2d_newton.py", "--search", "2000"], 60),
    ("G2_nz2", [GPU_PY, RN, "--tag", "G2_nz2", "--nz", "2"], 45),
    ("G2_nz3", [GPU_PY, RN, "--tag", "G2_nz3", "--nz", "3"], 45),
    ("G2_nz8", [GPU_PY, RN, "--tag", "G2_nz8", "--nz", "8"], 60),
    ("E2_full_m2_2", [GPU_PY, RN, "--tag", "E2_full_m2_2", "--zsample", "uniform:-2:2:0"], 45),
    ("E1_gap1", [GPU_PY, RN, "--tag", "E1_gap1", "--zsample", "uniform:-2:2:1"], 45),
    ("E3_gap3", [GPU_PY, RN, "--tag", "E3_gap3", "--zsample", "uniform:-4:4:3"], 45),
    ("Z1_zou_n100", [GPU_PY, "experiments/zou_exact/run_zou.py", "--n", "100", "--tag", "zou_n100"], 240),
    ("Z2_eval_zou", [GPU_PY, "experiments/zou_exact/eval_zou.py", "--tag", "zou_n100"], 60),
    ("Z2_eval_zou_it1000", [GPU_PY, "experiments/zou_exact/eval_zou.py", "--tag", "zou_n100_it1000"], 30),
    ("W0_3", [GPU_PY, RN, "--tag", "W0_3", "--w0", "3.0"], 45),
    ("REPORT", [GPU_PY, "experiments/overnight/make_report.py"], 20),
]


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    status = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=[])
    only = sys.argv[1:]  # optional: run only the named steps
    for name, cmd, tmin in STEPS:
        if only and name not in only:
            continue
        t0 = time.time()
        rec = dict(step=name, start=time.strftime("%H:%M:%S"))
        status["current"] = name
        json.dump(status, open(OUT / "status.json", "w"), indent=1)
        with open(OUT / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=tmin * 60)
                rec["exit"] = p.returncode
            except subprocess.TimeoutExpired:
                rec["exit"] = "timeout"
            except Exception as e:
                rec["exit"] = repr(e)[:200]
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        status["steps"].append(rec)
        json.dump(status, open(OUT / "status.json", "w"), indent=1)
    status["current"] = None
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(status, open(OUT / "status.json", "w"), indent=1)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


if __name__ == "__main__":
    main()
