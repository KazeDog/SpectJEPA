"""Explicit component-removal contracts; historical recipes remain unchanged."""
import math

SIX = ('molecule', 'ms', 'ir', 'h_nmr', 'c_nmr', 'hsqc')
VARIANTS = {
    'two_a_only': ('molecule', 'ms'),
    'six_b_only': SIX,
    'six_no_sigreg': SIX,
    'six_legacy_mask': SIX,
    'six_peak_no_budget': SIX,
    **{'six_without_' + name: tuple(n for n in SIX if n != name)
       for name in ('h_nmr', 'c_nmr', 'hsqc')},
}


def validate_contribution_ablation(config):
    t = config['training']
    name = t.get('contribution_ablation')
    if name is None:
        return None
    if name not in VARIANTS or tuple(config['model']['modalities']) != VARIANTS[name]:
        raise ValueError('Unknown contribution ablation or wrong ordered modalities')
    if type(config['model'].get('pretraining_view_recompute', False)) is not bool:
        raise ValueError('pretraining_view_recompute must be boolean')
    expected = (0.0 if name == 'six_b_only' else 0.3,
                0.0 if name == 'two_a_only' else 1.0,
                0.0 if name == 'six_no_sigreg' else 0.7)
    weights = tuple(t.get(k) for k in ('a_weight', 'b_weight', 'reg_weight'))
    if weights != expected or not all(math.isfinite(x) for x in weights):
        raise ValueError('Ablation must remove only its declared objective term')
    if t.get('encoder_schedule', {}).get('kind') != 'protected_dual_task_v1':
        raise ValueError('Contribution ablations preserve the protected dual schedule')
    if bool(t.get('a_weight_schedule')) != bool(expected[0]):
        raise ValueError('Only active A has an A-weight ramp')
    if len(VARIANTS[name]) > 2:
        if 'paired_ir_initialization_seed' not in config['model']:
            raise ValueError('Six-derived ablations require paired common initialization')
        if 'c_nmr' in VARIANTS[name] and config['model']['modalities']['c_nmr'].get(
                'representation') != 'secs_shift_binary512_v1':
            raise ValueError('Contribution ablations require the repaired carbon inputs')
    masks = t.get('local_mask_policies', {})
    nmrs = set(VARIANTS[name]) & {'h_nmr', 'c_nmr', 'hsqc'}
    if name in {'two_a_only', 'six_legacy_mask'}:
        if masks:
            raise ValueError('Legacy-mask control must not enable peak-cluster masks')
    else:
        kind = ('peak_cluster_no_signal_budget_v1' if name == 'six_peak_no_budget'
                else 'peak_cluster_budget_v1')
        if set(masks) != nmrs or any(p.get('kind') != kind for p in masks.values()):
            raise ValueError('Ablation local-mask policy differs from its declared variant')
    return name
