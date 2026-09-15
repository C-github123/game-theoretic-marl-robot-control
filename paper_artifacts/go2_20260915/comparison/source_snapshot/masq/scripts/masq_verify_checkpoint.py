"""Independent-process, simulator-free verification of a final formal checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from rsl_rl_marl.modules import MASQActorCritic
from rsl_rl_marl.algorithms import MASQ
from scripts.masq_paper_provenance import atomic_json, sha256, now

def verify(path):
    path = Path(path)
    state = torch.load(str(path), map_location='cpu')
    assert state['iter'] == state['current_iteration'] == 3000
    assert state['training_state']['total_timesteps'] == 3000 * 4096 * 24
    cfg = json.loads((path.parent / 'resolved_config.json').read_text())['training']
    model = MASQActorCritic(58, 54, 3, **cfg['policy'])
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.eval()
    alg = MASQ(model, **cfg['algorithm'])
    alg.actor_optimizer.load_state_dict(state['shared_actor_optimizer_state_dict'])
    alg.critic_optimizer.load_state_dict(state['critic_optimizer_state_dict'])
    assert alg.actor_optimizer.param_groups[0]['lr'] == state['learning_rate']
    assert alg.critic_optimizer.param_groups[0]['lr'] == state['learning_rate']
    for tensor in model.state_dict().values():
        assert torch.isfinite(tensor).all()
    for optimizer in (alg.actor_optimizer, alg.critic_optimizer):
        assert optimizer.state
        for values in optimizer.state.values():
            for value in values.values():
                if torch.is_tensor(value):
                    assert torch.isfinite(value).all()
    probe = state['formal_probe']
    assert probe and state['normalization_state'] is None
    with torch.no_grad():
        actions = model.act_inference(probe['observations'])
        value = model.evaluate(probe['critic_observations'])
        for name in actions:
            torch.testing.assert_close(actions[name], probe['actions'][name], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(value, probe['value'], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(model.shared_actor.log_std.exp(), probe['std'], rtol=1e-5, atol=1e-6)
    assert state['gradient_audit']['status'] == 'PASS'
    assert state['reward_audit']['checked_rollouts'] >= 3000
    result = {'status': 'PASS', 'verified_at': now(), 'checkpoint_sha256': sha256(path),
              'iteration': 3000, 'environment_transitions': state['training_state']['total_timesteps'],
              'independent_process': True, 'probe_source': probe['source'],
              'action_max_abs_error': max(float((actions[a] - probe['actions'][a]).abs().max()) for a in actions),
              'value_max_abs_error': float((value - probe['value']).abs().max()),
              'optimizer_states_finite': True, 'normalization': 'no learned observation/return normalizer',
              'simulator_state_saved': False, 'rtol': 1e-4, 'atol': 1e-5}
    atomic_json(path.parent / 'checkpoint_verification.json', result)
    print(result)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    verify(parser.parse_args().checkpoint)
