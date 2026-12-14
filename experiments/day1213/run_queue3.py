"""Queue 3 (2026-12-14 01:0x): queue2 minus done P seeds; off16 rerun with --precompute (plain version spilled GPU memory, ~65x slow, killed at 15k its). Was: Trimmed day queue 2026-12-13 (user: trim nz2/nz8 to seeds 1-2). Waits for P_seed2 of the first queue. Was: Day queue 2026-12-13 (approved): paper-schedule seeds 1-4, clean amplitude test (Zou hardbc_off16), latent-dim seeds
(nz 2, 8: seeds 1-4; nz 3: seeds 2-4). One GPU job at a time; failing steps logged and skipped; status.json per step."""
import ctypes, json, subprocess, sys, time, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "day1213"
GPU_PY = r"C:\Users\navra\anaconda3\envs\ginn_o_311_gpu\python.exe"
RN = "experiments/ginn_exact/run_night.py"
WAIT_PID = 34724  # P_seed2, started by the first queue (orphaned on purpose when the queue was trimmed)
STEPS = []
STEPS += [("Z_hardbc_off16c", [GPU_PY, "experiments/zou_exact/run_zou.py", "--n", "100", "--variant", "hardbc_off16", "--precompute", "--tag", "zou_n100_hardbc_off16c"], 180),
          ("Z_hardbc_off16c_eval", [GPU_PY, "experiments/zou_exact/eval_zou.py", "--tag", "zou_n100_hardbc_off16c"], 45)]
for nz, seeds in ((3, (2, 3, 4)), (2, (1, 2)), (8, (1, 2))):
    STEPS += [(f"G2_nz{nz}_seed{s}", [GPU_PY, RN, "--tag", f"G2_nz{nz}_seed{s}", "--nz", str(nz), "--seed", str(s)], 45) for s in seeds]

def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass
    while False:  # wait removed: P_seed2 had finished; the tasklist check crashed (stdout None)
        time.sleep(30)
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    status = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=[])
    for name, cmd, tmin in STEPS:
        t0 = time.time()
        rec = dict(step=name, start=time.strftime("%H:%M:%S"))
        status["current"] = name
        json.dump(status, open(OUT / "status3.json", "w"), indent=1)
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
        json.dump(status, open(OUT / "status3.json", "w"), indent=1)
    status["current"] = None
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(status, open(OUT / "status3.json", "w"), indent=1)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


if __name__ == "__main__":
    main()
