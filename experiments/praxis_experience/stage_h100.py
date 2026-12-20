"""Copy the recorded December release and guard both frozen inference jobs."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys


def stage(base, out, mode):
    script_path = Path("cluster/setup_praxis.sbatch")
    recorder = Path("scripts/record_praxis_research.py")
    for rel, sha in [
        (script_path,"8bb38976d4bc2d61afc574c82ab0c9a6288a206e534e0b3ac7fff75ce13bb99e"),
        (recorder,"d560325fcc3f7e08e1174b95d8ed6f89638ad7db8e42d41e1bde14149ca61842"),
    ]:
        if hashlib.sha256((base / rel).read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"Capture release mismatch {rel}")
    if mode not in ("alt101", "branches"):
        raise ValueError(mode)
    if shutil.disk_usage(out.parent).free < 25*1024**3:
        raise RuntimeError("Insufficient free space to stage the recorder")
    script=(base / script_path).read_text()
    destination = "experience-branches-v1" if mode=="branches" else "praxis-experience-20261217-alt101"
    assert script.count("runs/option-b-capture-v2")==1
    script=script.replace("runs/option-b-capture-v2","runs/"+destination)
    script=script.replace('        mkdir -p "$dest"', '''        if (( $(df -Pk "$NNDL_ROOT" | awk 'NR==2{print $4}') < 26214400 )); then echo 'Insufficient shared storage'; exit 2; fi
        mkdir -p "$dest"''')
    shutil.copytree(base,out,symlinks=True)
    if mode=="branches":
        assert script.count("scripts/record_praxis_research.py")==1
        script=script.replace("scripts/record_praxis_research.py","scripts/native_branches.py")
        shutil.copy2(Path(__file__).with_name("native_branches.py"),out/"scripts/native_branches.py")
    else:
        src=(base / recorder).read_text()
        assert src.count('"session.seed=0"')==1
        src=src.replace('"session.seed=0"', '"session.seed=101"')
        src=src.replace('            if deadline - time.time()', '''            if shutil.disk_usage(output).free < 12 * 1024**3:
                    print("Stopped at shared storage reserve", flush=True)
                    return 75
                if deadline - time.time()''')
        compile(src,str(recorder),"exec")
        (out/recorder).write_text(src)
    (out/script_path).write_text(script)
    subprocess.run(["bash","-n",str(out/script_path)],check=True)


if __name__=="__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
