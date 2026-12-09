"""Opt-in IR addition with a fixed molecule/MS reference initialization and scale."""
import copy
import torch

from .masking import sample_modalities

PAIRED_POLICIES = {'paired_ms_ir_v1': ('molecule', 'ms', 'ir'),
                   'paired_secs_six_v1': ('molecule', 'ms', 'ir', 'h_nmr', 'c_nmr', 'hsqc')}
for _removed in ('h_nmr', 'c_nmr', 'hsqc'):
    PAIRED_POLICIES['paired_secs_without_' + _removed + '_v1'] = tuple(
        n for n in PAIRED_POLICIES['paired_secs_six_v1'] if n != _removed)


def validate_ir_ablation(config):
    policy = config['training'].get('ir_ablation')
    if policy is None:
        return False
    if policy not in PAIRED_POLICIES:
        raise ValueError('Unknown IR ablation policy')
    if policy.startswith('paired_secs_without_'):
        removed = policy[len('paired_secs_without_'):-len('_v1')]
        if config['training'].get('contribution_ablation') != 'six_without_' + removed:
            raise ValueError('Subset policy requires an explicit contribution ablation')
    if tuple(config['model']['modalities']) != PAIRED_POLICIES[policy]:
        raise ValueError('Paired ablation requires ordered modalities: ' + str(PAIRED_POLICIES[policy]))
    if config['model'].get('paired_ir_initialization_seed') != config['training'].get('seed', 42):
        raise ValueError('Paired initialization seed differs from training seed')
    if config['training'].get('context_weights') != [1, 1, 0, 0]:
        raise ValueError('Paired IR contexts require original 50/50 structure/spectrum policy')
    if config['training'].get('encoder_schedule', {}).get('kind') != 'protected_dual_task_v1':
        raise ValueError('IR experiment requires protected A+B schedule')
    return True


@torch.no_grad()
def initialize_paired_common(model):
    """Copy every common initial tensor from the seed-matched two-modality model.

    No checkpoint is loaded. Official backbone loading follows construction as
    usual. IR-only tensors retain their independent random initialization.
    """
    seed = model.config.get('paired_ir_initialization_seed')
    if seed is None:
        return
    if type(seed) is not int or model.names not in PAIRED_POLICIES.values():
        raise ValueError('Paired initialization requires three or six ordered modalities and an integer seed')
    from .model import DualJEPA
    reference = model.config.get('paired_reference_model')
    if reference is not None:
        if (len(model.names) != 5 or tuple(reference['modalities']) != PAIRED_POLICIES['paired_secs_six_v1']
                or 'paired_reference_model' in reference):
            raise ValueError('Subset initialization requires the full six-modality reference')
        for name in model.names:
            if (model.config['modalities'][name] != reference['modalities'][name]
                    or model.config['encoder_configs'][name] != reference['encoder_configs'][name]):
                raise ValueError('Retained encoder/spec differs from six-modality reference')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            base = DualJEPA(copy.deepcopy(reference))
        target, source = model.state_dict(), base.state_dict()
        indices = [base.names.index(name) for name in model.names]
        for key, value in target.items():
            source_key = key
            if key.startswith('cross_out.'):
                parts = key.split('.')
                parts[1] = str(indices[int(parts[1])])
                source_key = '.'.join(parts)
            original = source[source_key]
            if key in ('modality_embedding', 'hidden_embedding'):
                original = original[indices]
            if value.shape != original.shape:
                raise ValueError('Subset initial tensor shape mismatch: ' + key)
            value.copy_(original)
        return
    if len(model.names) == 5:
        raise ValueError('Subset model must embed its complete initialization reference')
    base_config = copy.deepcopy(model.config)
    # Six-modality common tensors come from the identical fresh three-modality
    # construction, which in turn preserves the original molecule/MS tensors.
    common_count = 3 if len(model.names) == 6 else 2
    if common_count == 2:
        del base_config['paired_ir_initialization_seed']
    for name in model.names[common_count:]:
        del base_config['modalities'][name]
        base_config.get('encoder_configs', {}).pop(name, None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = DualJEPA(base_config)
    target = model.state_dict()
    for name, value in base.state_dict().items():
        if name in ('modality_embedding', 'hidden_embedding'):
            target[name][:common_count].copy_(value)
        else:
            if target[name].shape != value.shape:
                raise ValueError('Common initialization tensor shape mismatch: ' + name)
            target[name].copy_(value)


def paired_contexts(available):
    """Keep original M/MS target frequency; extra spectra accompany the MS side.

    M -> MS+IR or MS+IR -> M. No extra random draws versus the original sampler.
    Missing IR stays missing; it is never fabricated or silently a target.
    """
    visible, target, category = sample_modalities(available[:, :2], 0, [1, 1, 0, 0])
    visible = torch.cat((visible, visible[:, 1:2] & available[:, 2:]), dim=1)
    target = torch.cat((target, target[:, 1:2] & available[:, 2:]), dim=1)
    return visible, target, category
