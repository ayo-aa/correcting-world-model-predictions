"""Stage a verified copy of the December H100 release for the crossed-noise test."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

PRA = Path("vendor/praxis-1-oss/praxis")
SCRIPT = Path("cluster/setup_praxis.sbatch")
REC = Path("scripts/record_praxis_research.py")
SOURCE = {
    SCRIPT: "8bb38976d4bc2d61afc574c82ab0c9a6288a206e534e0b3ac7fff75ce13bb99e",
    REC: "d560325fcc3f7e08e1174b95d8ed6f89638ad7db8e42d41e1bde14149ca61842",
    PRA/"model.py": "ff819ba2e4aab3cd952079534f0a152125a800bbb3744bba79df5e9f7201b5d9",
    PRA/"sampler.py": "61cdf1281f7cc0ff5d3c3b6bc0459ba32f9b42f9cfdcfc25c06df10600bff474",
    PRA/"pipeline.py": "227a328657c30c0c8924ac65b5fc4b9ecacfbdd3a3a261a2a04490e6d5bee6c6",
    PRA/"single_arm.py": "1d5b29842b80ed829f7ffe924ebefe21c9d7e56ddab24b098cc65326d34b95cb",
    PRA/"sim/loop.py": "9c89a88efa39704fdd924053d21ba7d3fdddc4bb01e705148940283bc07a3ed2",
}


def stage(base, out):
    for rel, sha in SOURCE.items():
        if hashlib.sha256((base / rel).read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"Capture release mismatch {rel}")
    if shutil.disk_usage(out.parent).free < 25*1024**3:
        raise RuntimeError("Insufficient free space to stage the recorder")
    script=(base / SCRIPT).read_text()
    for a,b in [
        ("runs/option-b-capture-v2","runs/experience-factorial-v1"),
        (str(REC),"scripts/praxis_factorial.py"),
        ('        mkdir -p "$dest"', '''        if (( $(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}') < 26214400 )); then echo 'Insufficient shared storage'; exit 2; fi
        mkdir -p "$dest"'''),
    ]:
        assert script.count(a)==1
        script=script.replace(a,b)
    src=Path(__file__).with_name("praxis_factorial.py")
    compile(src.read_bytes(),str(src),"exec")
    shutil.copytree(base,out,symlinks=True)
    shutil.copy2(src,out/"scripts"/src.name)
    (out/SCRIPT).write_text(script)
    subprocess.run(["bash","-n",str(out/SCRIPT)],check=True)


if __name__=="__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
