"""Instalaciones locales autorizadas y lock de versiones; sin usar datos."""
import argparse
import importlib.metadata
from pathlib import Path
import subprocess
import sys

from utils.provenance import new_run, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",choices=["baseline","resnet","figuras"],required=True)
    args = parser.parse_args()
    out = new_run("ambiente",{"phase":args.phase,"authorization":"CLAUDE.md sección 0 y continuación del usuario"})
    command = [sys.executable,"-m","pip","install","--no-cache-dir","--only-binary=:all:"]
    if args.phase == "baseline":
        command += ["numpy>=2.1,<3","scipy>=1.14,<2","scikit-learn>=1.6,<2","joblib>=1.4,<2","Pillow>=11,<13"]
    elif args.phase == "resnet":
        command += ["torch","torchvision","--index-url","https://download.pytorch.org/whl/cpu"]
    else:
        command += ["matplotlib>=3.9,<4"]
    save_json(out/"install_command.json",command)
    with (out/"pip.log").open("w") as log:
        process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end="",flush=True)
            log.write(line)
        code = process.wait()
    versions = {p.metadata["Name"]:p.version for p in importlib.metadata.distributions()}
    save_json(out/"installed.json",{"returncode":code,"versions":versions})
    (out/"requirements.lock.txt").write_text("\n".join(f"{k}=={v}" for k,v in sorted(versions.items(),key=lambda x:x[0].lower()))+"\n")
    if code:
        raise SystemExit(code)
    print("Lock del ambiente:",out/"requirements.lock.txt")


if __name__ == "__main__":
    main()
