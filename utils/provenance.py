"""Resultados nuevos, configuración y ambiente sin dependencias externas."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import subprocess
from datetime import datetime


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def new_run(name, config=None):
    directory = Path("artifacts/results") / os.environ.get("SCIENTIFIC_RUN_ID", f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}")
    if not (directory/"registration.json").is_file():
        directory.mkdir(parents=True, exist_ok=False)
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                   "thread_env":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
                   "packages": {p.metadata["Name"]: p.version for p in importlib.metadata.distributions()},
                   "program": os.environ.get("SCIENTIFIC_PROGRAM"), "argv": sys.argv,
                   "config": config}
    save_json(directory / "execution.json", environment)
    return directory


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_state():
    """Git + parche de cambios; sin Git, almacén de versiones únicas por contenido."""
    paths = []
    for folder in ("datasets","preprocessing","features","models","engine","evaluation","utils","configs","tests","experiments","scripts","callbacks"):
        paths.extend(p for p in Path(folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py",".sh",".json",".yaml"))
    paths.extend(Path("docs/programas").glob("*.py"))
    paths.extend(Path(".").glob("requirements*.txt"))
    instructions = Path("CLAUDE.md")
    if instructions.is_file():
        paths.append(instructions)
    hashes = {p.as_posix():file_hash(p) for p in sorted(set(paths))}
    try:
        commit = subprocess.check_output(["git","rev-parse","HEAD"],stderr=subprocess.DEVNULL,text=True).strip()
    except (FileNotFoundError,subprocess.CalledProcessError):
        store = Path("artifacts/technical/source_versions")
        store.mkdir(parents=True,exist_ok=True)
        for path,digest in hashes.items():
            target = store/digest
            if not target.exists():
                target.write_bytes(Path(path).read_bytes())
                target.chmod(0o444)
        return {"git_commit":None,"source_sha256":hashes,"unique_versions_dir":str(store)}
    names = list(hashes)
    patch = subprocess.check_output(["git","diff","--binary","HEAD","--",*names])
    tracked = set(subprocess.check_output(["git","ls-files","--",*names],text=True).splitlines())
    for path in names:
        if path not in tracked:
            patch += subprocess.run(["git","diff","--no-index","--binary","/dev/null",path],capture_output=True).stdout
    state = {"git_commit":commit,"source_sha256":hashes,"dirty":bool(patch)}
    if patch:
        digest = hashlib.sha256(patch).hexdigest()
        target = Path("artifacts/technical/source_changes")/f"{digest}.patch"
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            target.write_bytes(patch)
            target.chmod(0o444)
        state.update({"patch_path":str(target),"patch_sha256":digest})
    return state


def resolve_archived_path(path,expected_sha256=None):
    path = Path(path)
    if path.exists() and (expected_sha256 is None or file_hash(path)==expected_sha256):
        return path
    registry = Path("artifacts/technical/history/registry.json")
    if registry.is_file():
        archived = json.loads(registry.read_text()).get("documentation_paths",{}).get(path.as_posix())
        if archived:
            return Path(archived)
    return path


def verify_historical_sources():
    """Verificar hashes antiguos desde Git tras retirar las copias de trabajo."""
    registry = Path("artifacts/technical/history/registry.json")
    if registry.is_file():
        history = json.loads(registry.read_text())
        blobs = {}
        for record in history["historical_hashes"]:
            blob = history["git_blobs"][record["path"]]
            if blob not in blobs:
                content = subprocess.check_output(["git","cat-file","blob",blob])
                blobs[blob] = hashlib.sha256(content).hexdigest()
            if blobs[blob] != record["sha256"]:
                raise ValueError("Versión histórica alterada: "+record["path"])
        return len(history["historical_hashes"])
    count = 0
    for manifest in Path("docs/programas").glob("*.sha256"):
        for line in manifest.read_text().splitlines():
            digest,path = line.split("  ",1)
            if file_hash(path) != digest:
                raise ValueError("Snapshot modificado: "+path)
            count += 1
    return count


def run_registered(script,args):
    """Registrar ejecución, comando, ambiente, fuentes y fallos fuera de la bitácora."""
    script = Path(script)
    if not script.is_file() or script.suffix!=".py":
        raise ValueError("Se requiere un script Python existente")
    main_ids = {"001_auditoria.py":"001","auditoria_dataset.py":"001",
                "002_baseline.py":"002","exp01_baseline_directo.py":"002",
                "003_resnet50.py":"003","exp02_resnet_svm_rf.py":"003"}
    program = main_ids.get(script.name)
    prefix = f"EXP{program}" if program else f"AUX_{script.stem}"
    run_id = f"{prefix}_{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    directory = Path("artifacts/results")/run_id
    directory.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,str(script),*args]
    config_inputs = {}
    for argument in args:
        candidate = Path(argument)
        if candidate.is_file() and candidate.parts[0]=="configs":
            config_inputs[argument] = {"sha256":file_hash(candidate),"text":candidate.read_text()}
    save_json(directory/"registration.json",{"program_id":program,"run_id":run_id,"command":command,
              "cwd":str(Path.cwd()),"started":datetime.now().astimezone().isoformat(),"source":source_state(),"config_inputs":config_inputs})
    environment = dict(os.environ,SCIENTIFIC_RUN_ID=run_id,SCIENTIFIC_PROGRAM=program or "auxiliar",PYTHONPATH=str(Path.cwd()))
    with (directory/"terminal.log").open("w") as log:
        process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=environment)
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        status = process.wait()
    save_json(directory/"status.json",{"returncode":status,"finished":datetime.now().astimezone().isoformat()})
    print(f"Registro técnico: {directory}",flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(run_registered(sys.argv[1],sys.argv[2:]))
