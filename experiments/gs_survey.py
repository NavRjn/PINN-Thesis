"""Survey of ALL saved Gray-Scott runs in outputs/gray_scott/: config, loss stability and pattern quality.

For every run with a config and a checkpoint (final.pt, else best.pt, else the latest model_*.pt):
  * loss stability: last objective value, mean/std over the last 500 logged steps, minimum, trend
  * pattern quality on 16 fresh latent samples: stationary residual, pixel std of v (contrast: ~0 = uniform field),
    nearest-neighbour diversity, dominant wavenumber
Writes experiments/results/gs_survey.json and a sorted text table.
Usage (GPU env): python experiments/gs_survey.py [--device cuda]
"""
import argparse, json, sys, re
from pathlib import Path
import numpy as np, torch, yaml

sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G

ROOT = G.ROOT
RUNS = ROOT / "outputs" / "gray_scott"


def obj_series(run):
    f = run / "losses.json"
    if not f.exists():
        return None
    try:
        h = json.load(open(f))
    except Exception:
        return None
    o = h.get("obj")
    if o is None:
        return None
    if isinstance(o, dict):
        ks = sorted(o, key=int)
        return np.array([o[k] for k in ks], dtype=float)
    return np.array(o, dtype=float)


def pick_ckpt(run):
    d = run / "checkpoints"
    if not d.exists():
        return None
    for n in ("final.pt", "best.pt"):
        if (d / n).exists():
            return d / n
    ms = sorted(d.glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    return ms[-1] if ms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    G.DEV = a.device
    out = []
    for run in sorted(RUNS.iterdir()):
        cfgf = run / "config.yaml"
        if not cfgf.exists():
            continue
        cfg = yaml.safe_load(open(cfgf))
        m, t = cfg.get("model", {}), cfg.get("training", {})
        row = dict(run=run.name, nz=m.get("nz"), arch=m.get("arch"), n=t.get("n"), sigma=t.get("sigma"),
                   w_div=t.get("w_div", 0), w_grad=t.get("w_grad"), softclip=t.get("use_softclip"),
                   bz=t.get("bz"), lr=t.get("lr"), w0=m.get("w0_initial"))
        o = obj_series(run)
        if o is not None and len(o):
            tail = o[-500:]
            row.update(obj_steps=len(o), obj_last=float(o[-1]), obj_tail_mean=float(tail.mean()), obj_tail_std=float(tail.std()),
                       obj_min=float(o.min()), obj_tail_rel_std=float(tail.std() / max(tail.mean(), 1e-30)))
        ck = pick_ckpt(run)
        if ck is not None and (m.get("nz") or 0) >= 1 and (t.get("n") or 0) >= 1000:
            try:
                model = G.gs_models.build_model_from_config(m)
                model.load_state_dict(torch.load(ck, map_location=G.DEV)); model.to(G.DEV).eval()
                u, v = G.generate(model, m["nz"], t.get("sigma", 1.0), 16, 7)
                s, res, drift = G.metrics(u, v, T=200)
                row.update(ckpt=ck.name, eval_residual=s["median_residual"], v_pixel_std=s["v_std_pixels"],
                           diversity=s["nn_distance_mean"], dom_k=s["dom_k_mean"], v_mean=s["v_mean"])
                del model
            except Exception as e:
                row["eval_error"] = repr(e)[:80]
        out.append(row)
    json.dump(out, open(G.OUT / "gs_survey.json", "w"), indent=1)
    hdr = "run               nz   n    sigma w_div   obj_tail_mean obj_tail_relstd v_std   div    dom_k  ckpt"
    print(hdr)
    for r in out:
        if "eval_residual" not in r:
            continue
        print(f"{r['run']:<18}{r['nz']!s:<4}{r['n']!s:<6}{r['sigma']!s:<6}{r['w_div']!s:<8}"
              f"{r.get('obj_tail_mean', float('nan')):<14.2e}{r.get('obj_tail_rel_std', float('nan')):<16.2f}"
              f"{r['v_pixel_std']:<7.3f}{r['diversity']:<7.3f}{r['dom_k']:<7.2f}{r['ckpt']}")


if __name__ == "__main__":
    main()
