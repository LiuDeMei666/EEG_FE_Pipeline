"""
Model Registry - Extensible model selection system.

Usage:
    from models import build_model
    model = build_model("CTNet", dataset_type="A", cfg=cfg)
"""

from .ctnet import number_class_channel


def _is_loso_mode(cfg):
    evaluate_mode = str(cfg.get('data', {}).get('evaluate_mode', ''))
    return evaluate_mode.upper().startswith('LOSO')


def _resolve_method(cfg):
    return str(cfg.get('method', 'baseline')).strip().lower()


def _resolve_eegnet_dropout_rate(cfg, default_non_loso=0.5, default_loso=0.25):
    model_cfg = cfg.get('model', {})
    dropout_value = model_cfg.get('eegnet1_dropout_rate', 'auto')
    if dropout_value == 'auto' or dropout_value is None:
        return default_loso if _is_loso_mode(cfg) else default_non_loso
    return float(dropout_value)


def _resolve_heads(model_cfg, default=2):
    return model_cfg.get('heads', model_cfg.get('num_heads', default))


def _resolve_depth(model_cfg, default=6):
    return model_cfg.get('depth', model_cfg.get('encoder_depth', default))


def _build_ctnet(dataset_type, cfg):
    from .ctnet import EEGTransformer
    m = cfg['model']
    _, n_ch = number_class_channel(dataset_type)
    return EEGTransformer(
        heads=_resolve_heads(m),
        emb_size=m.get('emb_dim', 16),
        depth=_resolve_depth(m),
        database_type=dataset_type,
        eeg1_f1=m['eegnet1_f1'],
        eeg1_kernel_size=m['eegnet1_kernel_size'],
        eeg1_D=m['eegnet1_d'],
        eeg1_dropout_rate=_resolve_eegnet_dropout_rate(cfg),
        eeg1_number_channel=n_ch,
        flatten_eeg1=m['flatten_eegnet1'],
        use_transformer=m.get('use_transformer', True),
    )


def _build_ctnet_tsa2(dataset_type, cfg):
    from .ctnet_tsa_v2 import EEGTSAV2
    m = cfg['model']
    return EEGTSAV2(
        database_type=dataset_type,
        eeg1_f1=m['eegnet1_f1'],
        eeg1_kernel_size=m['eegnet1_kernel_size'],
        eeg1_D=m['eegnet1_d'],
        eeg1_dropout_rate=_resolve_eegnet_dropout_rate(cfg),
        flatten_eeg1=m['flatten_eegnet1'],
        tsa_reduction=m.get('tsa_reduction', 4),
        tsa_time_kernel=m.get('tsa_time_kernel_v2', 9),
        tsa_gate_scale=m.get('tsa_gate_scale', 0.5),
    )

def _build_ctnet_tsa2_axisasym(dataset_type, cfg):
    from .ctnet_tsa2_axisasym import EEGTSA2AxisAsym
    m = cfg['model']
    return EEGTSA2AxisAsym(
        database_type=dataset_type,
        eeg1_f1=m['eegnet1_f1'],
        eeg1_kernel_size=m['eegnet1_kernel_size'],
        eeg1_D=m['eegnet1_d'],
        eeg1_dropout_rate=_resolve_eegnet_dropout_rate(cfg),
        flatten_eeg1=m['flatten_eegnet1'],
        tsa_reduction=m.get('tsa_reduction', 4),
        tsa_time_kernel=m.get('tsa_time_kernel_v2', 9),
        tsa_gate_scale=m.get('tsa_gate_scale', 0.5),
        asym_branch_scale=m.get('asym_branch_scale', 0.15),
    )


MODEL_REGISTRY = {
    'CTNet': _build_ctnet,
    'CTNetTSA2': _build_ctnet_tsa2,
    'CTNetTSA2AxisAsym': _build_ctnet_tsa2_axisasym,
}


def _wrap_method(base_model, dataset_type, cfg):
    method = _resolve_method(cfg)
    if method in {'', 'baseline', 'none'}:
        return base_model
    if method != 'proto_coral_dg':
        raise ValueError(f'Unknown method {method!r}. Supported methods: baseline, proto_coral_dg')

    from .proto_coral_dg import ProtoCORALDGWrapper

    feat_dim = int(cfg.get('model', {}).get('flatten_eegnet1', 0) or getattr(base_model, 'flatten_eeg1', 0) or 0)
    num_classes, _ = number_class_channel(dataset_type)
    method_cfg = cfg.get('proto_coral_dg', {})
    temperature = float(method_cfg.get('temperature', 0.07))
    return ProtoCORALDGWrapper(base_model, feat_dim=feat_dim, num_classes=num_classes, temperature=temperature)


def build_model(model_name, dataset_type, cfg):
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    base_model = MODEL_REGISTRY[model_name](dataset_type, cfg)
    return _wrap_method(base_model, dataset_type, cfg)


def list_models():
    return list(MODEL_REGISTRY.keys())
