"""CPU arithmetic fixture tests the native pilot transaction and supervision flow."""
import json
import pytest
import torch

from nndl_research.correction import ResidualCorrector
from nndl_research.data import load_record
from nndl_research.experiment import SyntheticBackend, synthetic_plan
from nndl_research.native_pilot import Pause, run_pilot


class Fixture:
    device = "cpu"
    feature_dim = 4
    backbone_id = "synthetic-backbone"
    model_identity = {"test": "explicit synthetic fixture"}
    def __init__(self):
        self.backend = SyntheticBackend(synthetic_plan())
        self.calls = []
        self.inspect_count = 0
    def reset_memory(self):
        pass
    def memory(self):
        return {"cpu":{"fixture":True}}
    def inspect_frozen(self):
        self.inspect_count += 1
    def capture(self,start,attempt,adapter,revision,identity):
        self.calls.append((start["start_id"],revision,identity))
        if adapter is None:
            adapter = ResidualCorrector(4,3)
        r = self.backend.collect(start,attempt,adapter,revision,identity,"train")
        r.arrays["history_raw_exterior"] = r.arrays["history_exterior_rgb"].copy()
        return r
    def audit(self,path,adapter,revision):
        r=load_record(path)
        output=self.backend.replay(r,adapter)
        assert torch.equal(output.command_pose,torch.from_numpy(r.arrays["command_pose"]))
        return r
    def replay(self,record,adapter):
        return self.backend.replay(record,adapter)


def config():
    return dict(updates=2, width=3, seed=0, lr=0.01, forecast_phase="pre")


def test_pilot_gates_and_fresh_matched_probe(tmp_path):
    engine=Fixture()
    out=run_pilot(config(),tmp_path,lambda cfg:engine)
    assert out["training_executions"]==4 and out["unconfirmed_prior_attempts"] == 0
    assert [c[1] for c in engine.calls] == [0,0,1,1,1]
    assert engine.calls[0][0] == engine.calls[2][0]
    assert engine.calls[0][2] == "frozen" and engine.calls[2][2] != "frozen"
    comp=json.loads((tmp_path/"fresh-command-probe/comparison.json").read_text())
    assert comp["max_pose_difference"]>0
    metrics=json.loads((tmp_path/"update-0001/metrics.json").read_text())
    assert metrics["exact_zero_adapter_replay"] and max(metrics["gradient_l2_per_hook"])>0
    assert engine.inspect_count==2
    for batch in range(2):
        published = json.loads((tmp_path/f"update-{batch+1:04d}"/"metrics.json").read_text())
        for task, summary in zip(("lift","push"), published["attempts"], strict=True):
            slot = tmp_path/"work"/f"{batch:04d}"/task
            raw = load_record(slot/"raw")
            assert json.loads((slot/"summary.json").read_text()) == summary
            assert summary["attempt_id"] == raw.metadata["attempt_id"]
            assert summary["visible_frames"] == int(raw.arrays["executed_visible"].sum())
            assert summary["target_contact_frames"] == int(raw.arrays["contact"].sum())
    assert (tmp_path/"work/probe/raw/arrays.npz").is_file()
    assert (tmp_path/"update-0001/lift.gif").is_file()
    assert run_pilot(config(),tmp_path,lambda cfg:None) == out


def test_pilot_resume_does_not_rerun_saved_native_capture(tmp_path):
    engine=Fixture()
    def pause():
        if engine.calls:
            raise Pause("fixture pause after capture")
    with pytest.raises(Pause):
        run_pilot(config(),tmp_path,lambda cfg:engine,pause)
    assert len(engine.calls)==1 and (tmp_path/"work/0000/lift/raw").exists()
    result=run_pilot(config(),tmp_path,lambda cfg:engine)
    assert len(engine.calls)==5 and result["updates"]==2
    with pytest.raises(ValueError, match="identical"):
        run_pilot(dict(config(),width=99),tmp_path,lambda cfg:None)

def test_attempt_measurements_use_recorded_support():
    import numpy as np
    from nndl_research.native_pilot import _attempt_measurements
    engine=Fixture()
    r=engine.capture(dict(task="lift",start_id="start",family_id="family",scene_seed=3,sampling_seed=3),
                     "test",None,0,"frozen")
    # Three observed native-phase samples, including an occluded middle landmark.
    r.arrays.update(executed_row=np.arange(3),forecast_tick=np.arange(3),
                    target_xyz=np.array([[0.,0.,0.],[0.,0.,5.],[3.,4.,0.]]),
                    target_xy_px=np.array([[1.,1.],[100.,100.],[4.,5.]]),
                    executed_visible=np.array([True,False,True]),contact=np.array([False,True,False]),
                    command_pose=np.pad(np.array([[0.,0.,0.],[3.,0.,0.],[3.,4.,0.]]),((0,0),(0,9))),
                    command_grip=np.array([0.2,0.4,0.7]))
    s=_attempt_measurements(r)
    assert s["visible_fraction"]==pytest.approx(2/3) and s["target_contact_frames"]==1
    assert s["target_first_to_last_sample_m"]==5 and s["target_first_to_last_visible_px"]==5
    assert s["executed_command_xyz_path_length_m"]==7 and s["executed_command_grip_range"]==pytest.approx(0.5)
    for k in ("executed_row","target_xyz","target_xy_px","executed_visible","contact"):
        r.arrays[k]=r.arrays[k][:0]
    s=_attempt_measurements(r)
    assert s["visible_frames"]==s["target_contact_frames"]==0
    assert s["visible_fraction"] is None and s["target_first_to_last_sample_m"] is None
    assert s["executed_command_grip_range"] is None
