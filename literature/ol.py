"""Overleaf sync, safe version: python ol.py pull|push|projects|build [--dry]

The DEFINITIVE local report is overleaf-source/main-2.tex (see ../CLAUDE.md).
  pull   downloads the remote project into overleaf-remote/<timestamp>/ (never touches overleaf-source/).
  push   first snapshots the remote project (same as pull), then uploads overleaf-source/ to Overleaf,
         sending main-2.tex as Overleaf's main.tex. The old local main.tex and build artefacts are skipped.
         Use --dry to only list what would be uploaded (no snapshot, no upload).
  build  compiles main-2.tex locally (pdflatex, bibtex, pdflatex x2) -> overleaf-source/main-2.pdf

Config: .overleaf-cookie (value of the `overleaf_session2` cookie, gitignored), .overleaf-project (project id),
OVERLEAF_HOST (default www.overleaf.com).
"""
import io, os, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "overleaf-source"
REMOTE = ROOT / "overleaf-remote"
DEFINITIVE = "main-2.tex"          # local name of the definitive source
REMOTE_MAIN = "main.tex"           # name it gets on Overleaf
SKIP_NAMES = {"main.tex", DEFINITIVE}   # uploaded separately / never uploaded as-is
SKIP_SUFFIX = {".aux", ".log", ".out", ".blg", ".bbl", ".pdf", ".gz", ".toc"}
MIKTEX = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64"


def api():
    import pyoverleaf
    a = pyoverleaf.Api(timeout=300, host=os.environ.get("OVERLEAF_HOST", "www.overleaf.com"))
    a.login_from_cookies({"overleaf_session2": (ROOT / ".overleaf-cookie").read_text().strip()})
    return a


def project_id():
    return (ROOT / ".overleaf-project").read_text().strip()


def pull(a):
    dest = REMOTE / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(a.download_project(project_id()))) as z:
        z.extractall(dest)
    print("remote snapshot saved to", dest, "(overleaf-source/ untouched)")
    return dest


def upload_plan():
    plan = []  # (local path, remote relative path)
    for f in sorted(SRC.rglob("*")):
        if not f.is_file() or f.suffix in SKIP_SUFFIX or f.name in SKIP_NAMES and f.parent == SRC:
            continue
        plan.append((f, f.relative_to(SRC).as_posix()))
    plan.append((SRC / DEFINITIVE, REMOTE_MAIN))
    return plan


def push(a, dry=False):
    plan = upload_plan()
    if dry:
        for f, rel in plan:
            print("would push", f.relative_to(SRC).as_posix(), "->", rel)
        return
    pull(a)  # safety snapshot of the remote state before overwriting anything
    pid = project_id()
    root = a.project_get_files(pid)
    folders = {"": root.id}

    def walk(folder, prefix):
        for child in getattr(folder, "children", []):
            if hasattr(child, "children"):
                folders[prefix + child.name] = child.id
                walk(child, prefix + child.name + "/")

    walk(root, "")
    for f, rel in plan:
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if parent and parent not in folders:  # create missing remote folders level by level
            cur = ""
            for part in parent.split("/"):
                nxt = (cur + "/" + part).lstrip("/")
                if nxt not in folders:
                    folders[nxt] = a.project_create_folder(pid, folders[cur], part).id
                cur = nxt
        a.project_upload_file(pid, folders[parent], rel.rsplit("/", 1)[-1], f.read_bytes())
        print("pushed", rel)


def build():
    env = dict(os.environ, PATH=f"{MIKTEX};{os.environ['PATH']}")
    stem = DEFINITIVE[:-4]
    for name, arg in (("pdflatex", f"{stem}.tex"), ("bibtex", stem), ("pdflatex", f"{stem}.tex"), ("pdflatex", f"{stem}.tex")):
        args = [str(MIKTEX / name)] + (["-interaction=nonstopmode"] if name == "pdflatex" else []) + [arg]
        subprocess.run(args, cwd=SRC, env=env, check=False, stdout=subprocess.DEVNULL)
    print("built", SRC / f"{stem}.pdf")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "projects":
        for p in api().get_projects():
            print(p.id, p.name)
    elif cmd == "pull":
        pull(api())
    elif cmd == "push":
        push(None if "--dry" in sys.argv else api(), dry="--dry" in sys.argv)
    else:
        print(__doc__)
