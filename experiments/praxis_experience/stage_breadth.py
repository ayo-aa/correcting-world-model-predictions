"""Prepare a fresh code snapshot from the paired pilot release for breadth trials."""
from pathlib import Path
import sys
import shutil
import subprocess

base=Path(sys.argv[1])
out=Path(sys.argv[2])
script=(base/"cluster/praxis_split.sbatch").read_text()
assert "Staged forward and backward" in script and "exec " in script
script=script[:script.index('exec "$runtime/bin/python" -u scripts/run_native_pilot.py')]
recorder=Path(sys.argv[3])
import hashlib
if hashlib.sha256(recorder.read_bytes()).hexdigest() != "d560325fcc3f7e08e1174b95d8ed6f89638ad7db8e42d41e1bde14149ca61842":
    raise RuntimeError("Supply the H100 recorder with replay and atomic publication")
script=script.replace('SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_END_TIME=',
           'EXPERIENCE_SEED=${1:?Missing scene seed},SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_END_TIME=')
assert script.count('EXPERIENCE_SEED=')==1
script+='''exec "$runtime/bin/python" -u scripts/breadth.py --root "$NNDL_ROOT" --seed "$EXPERIENCE_SEED" --assets "$PRAXIS_SIM_CACHE" --config "$vendor/configs/sim_droid.yaml"
'''
shutil.copytree(base,out,symlinks=True)
shutil.copy2(recorder,out/"scripts/record_praxis_research.py")
shutil.copy2(Path(__file__).with_name("breadth.py"),out/"scripts/breadth.py")
(out/"cluster/praxis_split.sbatch").write_text(script)
subprocess.run(["bash","-n",str(out/"cluster/praxis_split.sbatch")],check=True)
