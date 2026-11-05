"""Minimal Overleaf sync: python ol.py pull|push|projects|build

Config (all optional except the cookie):
  .overleaf-cookie   value of the `overleaf_session2` cookie (gitignored)
  .overleaf-project  project id (the hex string in the project URL)
  OVERLEAF_HOST      default www.overleaf.com (set for institutional servers)
"""
import io, os, subprocess, sys, zipfile
from pathlib import Path

import pyoverleaf

ROOT = Path(__file__).parent
SRC = ROOT / "overleaf-source"
MIKTEX = Path(os.environ["LOCALAPPDATA"]) / "Programs/MiKTeX/miktex/bin/x64"


def api():
    a = pyoverleaf.Api(timeout=300, host=os.environ.get("OVERLEAF_HOST", "www.overleaf.com"))
    cookie = (ROOT / ".overleaf-cookie").read_text().strip()
    a.login_from_cookies({"overleaf_session2": cookie})
    return a


def project_id():
    return (ROOT / ".overleaf-project").read_text().strip()


def pull(a):
    data = a.download_project(project_id())
    SRC.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(SRC)
    print("pulled into", SRC)


def push(a):
    pid = project_id()
    root = a.project_get_files(pid)
    folders = {"": root.id}

    def walk(folder, prefix):
        for child in getattr(folder, "children", []):
            if hasattr(child, "children"):
                folders[prefix + child.name] = child.id
                walk(child, prefix + child.name + "/")

    walk(root, "")
    for f in sorted(SRC.rglob("*")):
        if not f.is_file() or f.suffix in {".aux", ".log", ".out", ".blg", ".bbl", ".pdf", ".gz"}:
            continue
        rel = f.relative_to(SRC).as_posix()
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if parent not in folders:
            print("skip (folder missing remotely):", rel)
            continue
        a.project_upload_file(pid, folders[parent], f.name, f.read_bytes())
        print("pushed", rel)


def build():
    env = dict(os.environ, PATH=f"{MIKTEX};{os.environ['PATH']}")
    for cmd in (["pdflatex"], ["bibtex"], ["pdflatex"], ["pdflatex"]):
        name = cmd[0]
        cmd = [str(MIKTEX / name)]
        args = cmd + (["main"] if name == "bibtex" else ["-interaction=nonstopmode", "main.tex"])
        subprocess.run(args, cwd=SRC, env=env, check=False, stdout=subprocess.DEVNULL)
    print("built", SRC / "main.pdf")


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
        push(api())
    else:
        print(__doc__)
