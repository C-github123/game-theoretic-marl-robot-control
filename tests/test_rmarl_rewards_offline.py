"""
Offline unit tests for the RMARL reward functions.

This file does NOT require Isaac Gym. It mocks the parts of the
GO2Robot env that the reward functions read, then calls each reward
function and checks shapes + sign conventions on hand-built scenarios.

Run with:
    python tests/test_rmarl_rewards_offline.py

If anything fails here, training will fail too — fix before launching.
"""
import sys
import types
import numpy as np
import torch

# --- Stub out the isaacgym imports so we can import GO2Robot without GPU ---
sys.modules['isaacgym'] = types.SimpleNamespace(
    gymtorch=types.SimpleNamespace(),
    gymapi=types.SimpleNamespace(),
    gymutil=types.SimpleNamespace(),
)
sys.modules['isaacgym.torch_utils'] = types.SimpleNamespace()


class MockCfgRewards:
    gait_period = 0.5
    stance_phase_threshold = 0.55
    swing_height_target = 0.08
    max_contact_force = 100.0


class MockEnv:
    """Just enough state for the reward functions to run."""
    def __init__(self, num_envs=4, feet_num=4, device='cpu'):
        self.num_envs = num_envs
        self.feet_num = feet_num
        self.device = device

        # Standard trot offsets: FL/RR = 0, FR/RL = 0.5
        self.foot_phase_offset = torch.tensor([0.0, 0.5, 0.5, 0.0])
        self.feet_indices = torch.arange(feet_num)

        self.cfg = types.SimpleNamespace(rewards=MockCfgRewards())

        # Mutable state — set per test:
        self.phase = torch.zeros(num_envs)
        self.leg_phase = torch.zeros(num_envs, feet_num)
        self.contact_forces = torch.zeros(num_envs, feet_num + 5, 3)
        self.feet_pos = torch.zeros(num_envs, feet_num, 3)
        self.feet_vel = torch.zeros(num_envs, feet_num, 3)
        self.projected_gravity = torch.zeros(num_envs, 3)
        self.dof_pos = torch.zeros(num_envs, 12)

    def update_phase(self, phase_value):
        """Set self.phase to a uniform value across envs and recompute leg_phase."""
        self.phase = torch.full((self.num_envs,), phase_value)
        self.leg_phase = (
            self.phase.unsqueeze(1) + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0


# --- Bind the GO2Robot reward methods onto our MockEnv ---
# We can't easily import GO2Robot directly because legged_gym.envs.base
# imports isaacgym at module level. So we copy the function bodies here.
# (If anything in this list gets out of sync with go2_env.py, fix it here too.)

def _phase_masks(self):
    is_stance = self.leg_phase < self.cfg.rewards.stance_phase_threshold
    is_swing = ~is_stance
    in_contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
    return is_stance, is_swing, in_contact


def _reward_alive(self):
    return torch.ones(self.num_envs, dtype=torch.float, device=self.device)


def _reward_dynamics_balance(self):
    is_stance, _, _ = self._phase_masks()
    stance_count = is_stance.sum(dim=1).float()
    weight = 1.0 + 0.5 * (1.0 - stance_count / self.feet_num)
    tilt_sq = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
    return weight * tilt_sq


def _reward_contact(self):
    is_stance, _, in_contact = self._phase_masks()
    agree = ~(in_contact ^ is_stance)
    return agree.float().sum(dim=1)


def _reward_swing_clearance(self):
    _, is_swing, _ = self._phase_masks()
    target_z = self.cfg.rewards.swing_height_target
    z_err_sq = torch.square(self.feet_pos[:, :, 2] - target_z)
    return torch.sum(z_err_sq * is_swing.float(), dim=1)


def _reward_stance_no_slip(self):
    is_stance, _, _ = self._phase_masks()
    slip_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=2)
    return torch.sum(slip_sq * is_stance.float(), dim=1)


def _reward_swing_smooth(self):
    _, is_swing, _ = self._phase_masks()
    z_vel_sq = torch.square(self.feet_vel[:, :, 2])
    return torch.sum(z_vel_sq * is_swing.float(), dim=1)


def _reward_adv_swing_load(self):
    _, is_swing, _ = self._phase_masks()
    f_z = torch.abs(self.contact_forces[:, self.feet_indices, 2])
    f_z = torch.clamp(f_z, max=self.cfg.rewards.max_contact_force)
    return torch.sum(f_z * is_swing.float(), dim=1) / self.cfg.rewards.max_contact_force


def _reward_adv_stance_load(self):
    is_stance, _, _ = self._phase_masks()
    f_z = torch.abs(self.contact_forces[:, self.feet_indices, 2])
    f_z = torch.clamp(f_z, max=self.cfg.rewards.max_contact_force)
    return torch.sum(f_z * is_stance.float(), dim=1) / self.cfg.rewards.max_contact_force


# Bind methods onto MockEnv
for fn in [_phase_masks, _reward_alive, _reward_dynamics_balance,
           _reward_contact, _reward_swing_clearance, _reward_stance_no_slip,
           _reward_swing_smooth, _reward_adv_swing_load, _reward_adv_stance_load]:
    setattr(MockEnv, fn.__name__, fn)


# ---------------------------- TESTS --------------------------------

def test_phase_masks_at_zero():
    """At phase=0, both diagonals are at the boundary of the stance window
    (leg_phase = 0 for FL/RR, 0.5 for FR/RL — both < 0.55), so trot has
    all four feet in prescribed stance. This is the double-support overlap."""
    env = MockEnv(num_envs=2, feet_num=4)
    env.update_phase(0.0)
    is_stance, is_swing, _ = env._phase_masks()
    expected_stance = torch.tensor([[True, True, True, True]] * 2)
    assert torch.equal(is_stance, expected_stance), \
        f"At phase=0 all 4 should be stance (boundary), got {is_stance}"
    print("PASS  phase_masks at phase=0 — all stance (double-support boundary)")


def test_phase_masks_mid_swing_A():
    """At phase=0.75, diagonal A (FL,RR) is mid-swing; diagonal B is mid-stance."""
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.75)
    is_stance, _, _ = env._phase_masks()
    # FL: 0.75 -> swing. FR: (0.75+0.5)%1 = 0.25 -> stance.
    # RL: 0.25 -> stance. RR: 0.75 -> swing.
    expected = torch.tensor([[False, True, True, False]])
    assert torch.equal(is_stance, expected), f"Got {is_stance}"
    print("PASS  phase_masks at phase=0.75 — diagonal A swing, diagonal B stance")


def test_phase_masks_at_half():
    """At phase=0.5, roles flip."""
    env = MockEnv(num_envs=2, feet_num=4)
    env.update_phase(0.5)
    is_stance, _, _ = env._phase_masks()
    # FL: 0.5 < 0.55 -> stance. FR: 0.0 < 0.55 -> stance.
    # RL: 0.0 < 0.55 -> stance. RR: 0.5 < 0.55 -> stance.
    # All 4 stance — this is the brief double-support period.
    expected = torch.tensor([[True, True, True, True]] * 2)
    assert torch.equal(is_stance, expected), \
        f"At phase=0.5 all feet should be in prescribed stance (double support)"
    print("PASS  phase_masks at phase=0.5 — double support (all stance)")


def test_phase_masks_at_quarter():
    """At phase=0.25, FL/RR are mid-stance, FR/RL are mid-swing."""
    env = MockEnv(num_envs=2, feet_num=4)
    env.update_phase(0.25)
    is_stance, _, _ = env._phase_masks()
    # FL: 0.25 < 0.55 -> stance. FR: 0.75 < 0.55? No -> swing.
    # RL: 0.75 -> swing. RR: 0.25 -> stance.
    expected = torch.tensor([[True, False, False, True]] * 2)
    assert torch.equal(is_stance, expected)
    print("PASS  phase_masks at phase=0.25 — FL/RR stance, FR/RL swing")


def test_alive_shape():
    env = MockEnv(num_envs=8, feet_num=4)
    r = env._reward_alive()
    assert r.shape == (8,) and torch.allclose(r, torch.ones(8))
    print("PASS  _reward_alive returns ones with shape (num_envs,)")


def test_dynamics_balance_weight_increases_with_fewer_stance():
    env = MockEnv(num_envs=2, feet_num=4)
    env.projected_gravity[:, 0] = 0.5  # tilt forward equally in both envs
    env.projected_gravity[:, 1] = 0.0
    # Env 0: phase=0.25 -> 2 stance feet (FL, RR)
    # Env 1: phase=0.5  -> 4 stance feet
    env.phase = torch.tensor([0.25, 0.5])
    env.leg_phase = (env.phase.unsqueeze(1) + env.foot_phase_offset.unsqueeze(0)) % 1.0
    r = env._reward_dynamics_balance()
    # tilt_sq = 0.25 in both. Weight: 2-stance -> 1.25, 4-stance -> 1.0.
    expected = torch.tensor([1.25 * 0.25, 1.0 * 0.25])
    assert torch.allclose(r, expected, atol=1e-6), f"Got {r}, expected {expected}"
    print("PASS  _reward_dynamics_balance weights single-support harder")


def test_contact_perfect_match():
    """All feet in contact match prescribed stance => max reward."""
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.25)  # FL,RR stance; FR,RL swing
    # Set contact forces to match: high on FL,RR; zero on FR,RL
    env.contact_forces[0, 0, 2] = 50.0  # FL
    env.contact_forces[0, 3, 2] = 50.0  # RR
    r = env._reward_contact()
    assert r.item() == 4.0, f"Expected perfect agreement = 4, got {r.item()}"
    print("PASS  _reward_contact = feet_num when all roles match contact")


def test_contact_total_disagreement():
    """All feet wrong => zero reward."""
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.25)
    env.contact_forces[0, 1, 2] = 50.0  # FR (should be swing) IS in contact
    env.contact_forces[0, 2, 2] = 50.0  # RL (should be swing) IS in contact
    # FL, RR (should be stance) are NOT in contact (force = 0).
    r = env._reward_contact()
    assert r.item() == 0.0, f"Expected total disagreement = 0, got {r.item()}"
    print("PASS  _reward_contact = 0 when all roles disagree with contact")


def test_swing_clearance_only_swing_feet():
    """Only swing-role feet contribute to swing_clearance."""
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.25)  # FL,RR stance; FR,RL swing
    # Set every foot 0.20 m above target (z_err_sq = 0.0144).
    env.feet_pos[0, :, 2] = 0.08 + 0.12
    r = env._reward_swing_clearance()
    # Only FR (idx 1) and RL (idx 2) are swing -> 2 feet * 0.0144
    expected = 2 * 0.0144
    assert abs(r.item() - expected) < 1e-5, f"Got {r.item()}, expected {expected}"
    print("PASS  _reward_swing_clearance gates by swing role")


def test_stance_no_slip_only_stance_feet():
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.25)  # FL(0),RR(3) stance; FR(1),RL(2) swing
    # Give every foot xy velocity = (1, 0), so v² = 1
    env.feet_vel[0, :, 0] = 1.0
    r = env._reward_stance_no_slip()
    # Only FL and RR contribute -> 2 * 1 = 2
    assert abs(r.item() - 2.0) < 1e-6
    print("PASS  _reward_stance_no_slip gates by stance role")


def test_adversarial_pair_zero_sum_property():
    """When force is correctly assigned to stance feet only, BOTH terms reward.
       When force is on swing feet (wrong), swing-load PENALIZES (negative scale)
       AND stance-load is small (no positive). Both punish."""
    env = MockEnv(num_envs=1, feet_num=4)
    env.update_phase(0.25)  # FL,RR stance; FR,RL swing
    F = 50.0
    swing_scale = -1.0
    stance_scale = +1.0

    # Scenario A: force correctly on stance feet (FL, RR)
    env.contact_forces.zero_()
    env.contact_forces[0, 0, 2] = F  # FL
    env.contact_forces[0, 3, 2] = F  # RR
    swing_load = env._reward_adv_swing_load().item()
    stance_load = env._reward_adv_stance_load().item()
    contrib_A = swing_scale * swing_load + stance_scale * stance_load
    # swing_load = 0, stance_load = (50+50)/100 = 1.0  => contrib = +0.10

    # Scenario B: force incorrectly on swing feet (FR, RL)
    env.contact_forces.zero_()
    env.contact_forces[0, 1, 2] = F  # FR
    env.contact_forces[0, 2, 2] = F  # RL
    swing_load = env._reward_adv_swing_load().item()
    stance_load = env._reward_adv_stance_load().item()
    contrib_B = swing_scale * swing_load + stance_scale * stance_load
    # swing_load = 100, stance_load = 0 => contrib = -10.0

    assert contrib_A > 0, f"Correct assignment should give positive total: {contrib_A}"
    assert contrib_B < 0, f"Wrong assignment should give negative total: {contrib_B}"
    assert contrib_A > contrib_B, "Correct should beat wrong"
    print(f"PASS  adversarial pair: correct={contrib_A:+.2f}, "
          f"wrong={contrib_B:+.2f} -- gradient points toward correct")


# ------------------------------------------------------------------

if __name__ == "__main__":
    test_phase_masks_at_zero()
    test_phase_masks_at_half()
    test_phase_masks_at_quarter()
    test_phase_masks_mid_swing_A()
    test_alive_shape()
    test_dynamics_balance_weight_increases_with_fewer_stance()
    test_contact_perfect_match()
    test_contact_total_disagreement()
    test_swing_clearance_only_swing_feet()
    test_stance_no_slip_only_stance_feet()
    test_adversarial_pair_zero_sum_property()
    print("\nAll offline reward-function tests passed.")
