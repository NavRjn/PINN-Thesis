"""Night queue 2026-12-13 (approved plan, panel-reviewed: literature/rewrite-2026-12-12/PANEL_NIGHT.md).
GPU, one job at a time: GA (notebook A, lr 1e-2 + its own commented-out Adam restart at 1e-3 at i=1000, 10 seeds x 2000 its),
then the Zou ablation (hardbc, hardbc16, resample; 100 nets each, 30k its) with eval. CPU in parallel: GB (fine-z relaxation of E2).
A failing step is logged and skipped; done marker per step in status.json. Keeps the laptop awake until KEEP_AWAKE_UNTIL
so the morning analysis can run. Last step writes experiments/night1213/RESULTS.md.
"""
import ctypes, json, subprocess, sys, time, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "night1213"
GPU_PY = r"C:\Users\navra\anaconda3\envs\ginn_o_311_gpu\python.exe"
RN = "experiments/ginn_exact/run_night.py"
KEEP_AWAKE_UNTIL = "08:30"
STEPS = [(f"GA_lrdrop_s{s}", [GPU_PY, RN, "--tag", f"GA_lrdrop_s{s}", "--lr", "1e-2", "--iters", "2000", "--lr_drop",
                              "--seed", str(s)], 15) for s in range(10)]
for v in ("hardbc", "hardbc16", "resample"):
    STEPS += [(f"Z_{v}", [GPU_PY, "experiments/zou_exact/run_zou.py", "--n", "100", "--variant", v, "--tag", f"zou_n100_{v}"], 180),
              (f"Z_{v}_eval", [GPU_PY, "experiments/zou_exact/eval_zou.py", "--tag", f"zou_n100_{v}"], 45)]
STEPS += [("RESULTS", [GPU_PY, "experiments/night1213/make_results.py"], 10)]


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    status = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=[])
    gb_log = open(OUT / "logs" / "GB_fine_relax.log", "w", encoding="utf-8")
    gb = subprocess.Popen([sys.executable, "experiments/ginn_exact/gb_fine_relax.py"], cwd=ROOT, env=env, stdout=gb_log,
                          stderr=subprocess.STDOUT)
    status["GB"] = "running"
    for name, cmd, tmin in STEPS:
        if name == "RESULTS" and gb.poll() is None:
            try:
                gb.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                pass
        if gb.poll() is not None:
            status["GB"] = f"exit {gb.returncode}"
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
    while time.strftime("%H:%M") < KEEP_AWAKE_UNTIL or time.strftime("%H:%M") > "20:00":
        time.sleep(60)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


if __name__ == "__main__":
    main()
