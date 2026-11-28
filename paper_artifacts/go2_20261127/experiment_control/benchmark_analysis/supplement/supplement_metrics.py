"""Read-only pre-reset posture observations and sustained-recovery events."""
import math
import statistics
import numpy as np

from common import write_csv, write_json

CAUSES = ("roll", "pitch", "base_contact", "other", "timeout")


class SustainedRecovery:
    def __init__(self, n, dt):
        self.n, self.dt = n, dt
        self.active = [None] * n
        self.rows = []
        self.sequence = 0

    def close(self, env_id, step, outcome, reason):
        event = self.active[env_id]
        self.rows.append(dict(environment_id=env_id, event_id=event["id"], push_step=event["start"],
            end_step=step, elapsed_steps=step-event["start"]+1,
            elapsed_seconds=(step-event["start"]+1)*self.dt, outcome=outcome, reason=reason,
            final_streak=event["streak"]))
        self.active[env_id] = None

    def start(self, step):
        for i in range(self.n):
            if self.active[i] is not None:
                self.close(i, step-1, "censored", "new_push")
            self.active[i] = dict(id=self.sequence, start=step, streak=0)
            self.sequence += 1

    def update(self, step, stable, falls, timeouts):
        for i, event in enumerate(self.active):
            if event is None:
                continue
            if falls[i]:
                self.close(i, step, "failure", "fall")
                continue
            if timeouts[i]:
                self.close(i, step, "censored", "episode_timeout")
                continue
            event["streak"] = event["streak"] + 1 if stable[i] else 0
            if event["streak"] >= 50:
                self.close(i, step, "success", "")
            elif step-event["start"]+1 >= 100:
                self.close(i, step, "failure", "not_recovered_within_100_steps")

    def finalize(self, step):
        for i, event in enumerate(self.active):
            if event is not None:
                self.close(i, step, "censored", "evaluation_horizon")
        counts = {outcome:sum(r["outcome"] == outcome for r in self.rows) for outcome in ("success", "failure", "censored")}
        times = [r["elapsed_seconds"] for r in self.rows if r["outcome"] == "success"]
        resolved = counts["success"] + counts["failure"]
        return dict(recovery_attempt_count=len(self.rows), recovery_success_count=counts["success"],
            recovery_failure_count=counts["failure"], recovery_censored_count=counts["censored"],
            recovery_success_rate=counts["success"]/resolved if resolved else None,
            recovery_time_success_mean_seconds=statistics.mean(times) if times else None,
            recovery_time_success_median_seconds=statistics.median(times) if times else None)


class SupplementObserver:
    def __init__(self, env, output):
        self.env, self.output = env, output
        self.n, self.dt = env.num_envs, float(env.dt)
        self.step = 0
        self.maxima = np.zeros((self.n, 2), dtype=np.float64)
        self.lengths = np.zeros(self.n, dtype=np.int64)
        self.starts = np.ones(self.n, dtype=np.int64)
        self.episode_ids = np.zeros(self.n, dtype=np.int64)
        self.episodes, self.steps = [], []
        self.recovery = SustainedRecovery(self.n, self.dt)
        assert list(env.cfg.asset.terminate_after_contacts_on) == ["base"]
        body_names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
        indices = env.termination_contact_indices.cpu().tolist()
        write_json(output/"termination_definition.json", dict(roll_threshold_rad=.8,pitch_threshold_rad=1.,
            contact_force_norm_threshold=1., contact_indices=indices,contact_body_names=[body_names[i] for i in indices],
            episode_cap_steps=int(env.max_episode_length),exclusive_priority=["timeout","base_contact","roll","pitch","other"],
            source="unified_retrain_src/legged_gym/envs/base/legged_robot.py:118-124"))
        original = env.check_termination
        def check():
            original()
            self.observe()
        env.check_termination = check

    def append_episode(self, i, outcome, flags=None):
        if self.lengths[i] <= 0:
            return
        roll, pitch, base, timeout = flags if flags is not None else (False, False, False, False)
        cause = "right_censored" if outcome == "right_censored" else "timeout" if timeout else "base_contact" if base else "roll" if roll else "pitch" if pitch else "other"
        self.episodes.append(dict(environment_id=i, episode_id="%d:%d"%(i,self.episode_ids[i]),
            start_step=int(self.starts[i]),end_step=self.step,episode_length_steps=int(self.lengths[i]),outcome=outcome,
            max_abs_roll_rad=float(self.maxima[i,0]),max_abs_pitch_rad=float(self.maxima[i,1]),
            exclusive_cause=cause,roll_exceeded=int(roll),pitch_exceeded=int(pitch),base_contact=int(base),
            timeout=int(timeout),roll_only=int(roll and not pitch and not base and not timeout)))
        self.episode_ids[i] += 1
        self.maxima[i] = 0.
        self.lengths[i] = 0
        self.starts[i] = self.step + 1

    def observe(self):
        import torch
        e = self.env
        self.step += 1
        # env.rpy is already derived from base_quat by the frozen Euler helper.
        angles = e.rpy.detach().cpu().numpy().astype(np.float64)
        self.gravity = e.projected_gravity.detach().cpu().numpy().astype(np.float64)
        done = e.reset_buf.detach().cpu().numpy().astype(bool)
        timeout = e.time_out_buf.detach().cpu().numpy().astype(bool)
        contact = (torch.norm(e.contact_forces[:,e.termination_contact_indices,:],dim=-1)>1.).any(dim=1).cpu().numpy()
        roll = (e.rpy[:,0].abs()>.8).cpu().numpy()
        pitch = (e.rpy[:,1].abs()>1.).cpu().numpy()
        assert np.isfinite(angles).all() and np.isfinite(self.gravity).all()
        self.maxima = np.maximum(self.maxima, np.abs(angles[:,:2]))
        self.lengths += 1
        self.steps.append(dict(step=self.step,roll_proxy_square=float(np.mean(self.gravity[:,1]**2)),
            roll_angle_square=float(np.mean(angles[:,0]**2)),pitch_angle_square=float(np.mean(angles[:,1]**2))))
        for i in np.flatnonzero(done):
            self.append_episode(int(i),"time_limit" if timeout[i] else "fall",(bool(roll[i]),bool(pitch[i]),bool(contact[i]),bool(timeout[i])))

    def update_recovery(self, error, falls, timeouts):
        stable=(error.detach().cpu().numpy()<.25)&(np.abs(self.gravity[:,0])<.25)&(np.abs(self.gravity[:,1])<.25)
        self.recovery.update(self.step,stable,falls.detach().cpu().numpy(),timeouts.detach().cpu().numpy())

    def finalize(self, original_result, original_episodes):
        assert self.step == 1500
        for i in range(self.n):
            self.append_episode(i,"right_censored")
        assert len(self.episodes)==original_result["episode_count"]
        a={(r["environment_id"],r["episode_id"]):(r["episode_length_steps"],r["outcome"]) for r in self.episodes}
        b={(r["environment_id"],r["episode_id"]):(r["episode_length_steps"],r["outcome"]) for r in original_episodes}
        assert a==b
        assert sum(r["episode_length_steps"] for r in self.episodes)==self.n*self.step
        falls=[r for r in self.episodes if r["outcome"]=="fall"]
        result=dict(pitch_proxy_rms=original_result["pitch_rms"],
            roll_proxy_rms=math.sqrt(statistics.mean(r["roll_proxy_square"] for r in self.steps)),
            roll_angle_rms_rad=math.sqrt(statistics.mean(r["roll_angle_square"] for r in self.steps)),
            pitch_angle_rms_rad=math.sqrt(statistics.mean(r["pitch_angle_square"] for r in self.steps)),
            episode_max_abs_roll_mean_rad=statistics.mean(r["max_abs_roll_rad"] for r in self.episodes),
            episode_max_abs_pitch_mean_rad=statistics.mean(r["max_abs_pitch_rad"] for r in self.episodes),
            mean_observed_episode_seconds=original_result["mean_episode_length"]*self.dt)
        for cause in CAUSES:
            count=sum(r["exclusive_cause"]==cause for r in self.episodes)
            result["termination_"+cause+"_count"]=count
            result["termination_"+cause+"_per_100_episodes"]=100*count/len(self.episodes)
        assert sum(result["termination_"+c+"_count"] for c in CAUSES if c!="timeout")==len(falls)==original_result["fall_event_count"]
        for flag in ("roll_exceeded","pitch_exceeded","base_contact","roll_only"):
            count=sum(r[flag] for r in falls)
            result["fall_"+flag+"_count"]=count
            result["fall_"+flag+"_fraction"]=count/len(falls) if falls else None
        result.update(self.recovery.finalize(self.step))
        write_csv(self.output/"posture_steps.csv.gz",self.steps)
        write_csv(self.output/"episode_posture.csv.gz",self.episodes)
        write_csv(self.output/"sustained_recovery_events.csv.gz",self.recovery.rows,
                  ["environment_id","event_id","push_step","end_step","elapsed_steps","elapsed_seconds","outcome","reason","final_streak"])
        return result


def self_test():
    r=SustainedRecovery(1,.02);r.start(101)
    for step in range(101,151):
        r.update(step,[True],[False],[False])
    assert r.finalize(150)["recovery_time_success_mean_seconds"]==1.
    r=SustainedRecovery(1,.02);r.start(101)
    for step in range(101,201):
        r.update(step,[step%50!=0],[False],[False])
    assert r.finalize(200)["recovery_failure_count"]==1
    r=SustainedRecovery(1,.02);r.start(101);r.update(101,[True],[True],[False])
    d=r.finalize(150);assert d["recovery_failure_count"]==1 and d["recovery_time_success_mean_seconds"] is None
    r=SustainedRecovery(1,.02);r.start(101);r.update(101,[True],[False],[True])
    assert r.finalize(150)["recovery_censored_count"]==1
    r=SustainedRecovery(1,.02);r.start(101);r.start(120)
    assert r.finalize(125)["recovery_censored_count"]==2
    print("PASS: 50-step confirmation, streak reset, failure priority, timeout/horizon/new-push censoring")


if __name__=="__main__":
    self_test()
