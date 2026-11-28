"""CPU-only checks of angle convention, terminal posture, and recovery semantics."""
import importlib.util
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from common import ROOT, verify_protocol
from supplement_metrics import SupplementObserver, self_test


def main():
    verify_protocol()
    self_test()
    spec=importlib.util.spec_from_file_location("frozen_euler_helper",ROOT/"unified_retrain_src/legged_gym/utils/isaacgym_utils.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    angles=np.array([[0,0,0],[.7,0,0],[0,-.6,0],[.3,-.4,1.2],[-.81,1.01,-.9]])
    quats=Rotation.from_euler("xyz",angles).as_quat()
    actual=module.get_euler_xyz(torch.tensor(quats,dtype=torch.float32)).numpy()
    assert np.allclose(actual,angles,rtol=0,atol=2e-7),(actual,angles)
    # A terminal sample must remain in that episode's maximum, then be cleared.
    observer=SupplementObserver.__new__(SupplementObserver)
    observer.maxima=np.array([[.9,.4]])
    observer.lengths=np.array([3]);observer.starts=np.array([1]);observer.episode_ids=np.array([0])
    observer.episodes=[];observer.step=3
    observer.append_episode(0,"fall",(True,False,False,False))
    assert observer.episodes[0]["max_abs_roll_rad"]==.9 and observer.episodes[0]["exclusive_cause"]=="roll"
    assert observer.lengths[0]==0 and observer.starts[0]==4 and not observer.maxima.any()
    observer.lengths[0]=2;observer.maxima[0]=[.1,.2];observer.step=5
    observer.append_episode(0,"right_censored")
    assert observer.episodes[1]["episode_id"]=="0:1" and observer.episodes[1]["outcome"]=="right_censored"
    print("PASS: frozen quaternion xyzw/extrinsic XYZ convention and pre-reset episode maxima")


if __name__=="__main__":
    main()
