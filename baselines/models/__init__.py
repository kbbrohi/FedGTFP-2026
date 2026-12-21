"""
Baseline model implementations for traffic forecasting
All 10 baseline models for comparison with federated methods
"""

# Lazy imports - models are imported only when requested
# This avoids import conflicts with ASTGNN

def get_model_module(model_name):
    """Lazy import model modules to avoid conflicts"""
    if model_name == 'astgnn':
        from . import astgnn
        return astgnn
    elif model_name == 'astgcn_centralized':
        from . import astgcn_centralized
        return astgcn_centralized
    elif model_name == 'stgcn':
        from . import stgcn
        return stgcn
    elif model_name == 'dcrnn':
        from . import dcrnn
        return dcrnn
    elif model_name == 'stgode':
        from . import stgode
        return stgode
    elif model_name == 'mtgnn':
        from . import mtgnn
        return mtgnn
    elif model_name == 'graphwavenet':
        from . import graphwavenet
        return graphwavenet
    elif model_name == 'pdformer':
        from . import pdformer
        return pdformer
    elif model_name == 'fedagat':
        from . import fedagat
        return fedagat
    elif model_name == 'fedgtp':
        from . import fedgtp
        return fedgtp
    elif model_name == 'cnfgnn':
        from . import cnfgnn
        return cnfgnn
    elif model_name == 'fedgode':
        from . import fedgode
        return fedgode
    elif model_name == 'autofed':
        from . import autofed
        return autofed
    elif model_name == 'feddis':
        from . import feddis
        return feddis
    else:
        raise ValueError(f"Unknown model: {model_name}")

__all__ = [
    'get_model_module',
    'astgnn',
    'astgcn_centralized',
    'stgcn',
    'dcrnn',
    'stgode',
    'mtgnn',
    'graphwavenet',
    'pdformer',
    'fedagat',
    'fedgtp'
]