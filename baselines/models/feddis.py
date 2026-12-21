"""
FedDis Baseline Wrapper
Paper: FedDis - Federated Disentangled Spatial-Temporal Learning
Repo: repositories/FedDis

FedDis disentangles spatial-temporal representations into personal (local) and
global (shared) components using dual AGCRN encoders, with CLUB mutual information
minimization and pattern memory banks.
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np

FEDDIS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '..', 'repositories', 'FedDis')

# Import FedDis modules using importlib to avoid conflicts with our 'models' and 'lib' packages
try:
    import importlib.util
    import types

    # Save existing modules that may conflict
    _saved_modules = {}
    for key in ['lib', 'lib.utils', 'models', 'models.CLUB', 'models.AGCRN',
                'models.AGCRNCell', 'models.InterAGCN', 'models.layers',
                'models.our_model', 'models.graph_attention']:
        if key in sys.modules:
            _saved_modules[key] = sys.modules[key]

    # 1. Load lib.utils
    _lib_pkg = types.ModuleType('lib')
    _lib_pkg.__path__ = [os.path.join(FEDDIS_PATH, 'lib')]
    _lib_pkg.__package__ = 'lib'
    sys.modules['lib'] = _lib_pkg

    _utils_path = os.path.join(FEDDIS_PATH, 'lib', 'utils.py')
    _spec = importlib.util.spec_from_file_location('lib.utils', _utils_path)
    _utils_mod = importlib.util.module_from_spec(_spec)
    _utils_mod.__package__ = 'lib'
    sys.modules['lib.utils'] = _utils_mod
    _lib_pkg.utils = _utils_mod
    _spec.loader.exec_module(_utils_mod)

    # 2. Create fake 'models' package pointing to FedDis/models
    _models_pkg = types.ModuleType('models')
    _models_pkg.__path__ = [os.path.join(FEDDIS_PATH, 'models')]
    _models_pkg.__package__ = 'models'
    sys.modules['models'] = _models_pkg

    # 3. Load models.InterAGCN
    _p = os.path.join(FEDDIS_PATH, 'models', 'InterAGCN.py')
    _s = importlib.util.spec_from_file_location('models.InterAGCN', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.InterAGCN'] = _m
    _models_pkg.InterAGCN = _m
    _s.loader.exec_module(_m)

    # 4. Load models.AGCRNCell
    _p = os.path.join(FEDDIS_PATH, 'models', 'AGCRNCell.py')
    _s = importlib.util.spec_from_file_location('models.AGCRNCell', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.AGCRNCell'] = _m
    _models_pkg.AGCRNCell = _m
    _s.loader.exec_module(_m)

    # 5. Load models.AGCRN
    _p = os.path.join(FEDDIS_PATH, 'models', 'AGCRN.py')
    _s = importlib.util.spec_from_file_location('models.AGCRN', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.AGCRN'] = _m
    _models_pkg.AGCRN = _m
    _s.loader.exec_module(_m)

    # 6. Load models.layers
    _p = os.path.join(FEDDIS_PATH, 'models', 'layers.py')
    _s = importlib.util.spec_from_file_location('models.layers', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.layers'] = _m
    _models_pkg.layers = _m
    _s.loader.exec_module(_m)

    # 7. Load models.CLUB
    _p = os.path.join(FEDDIS_PATH, 'models', 'CLUB.py')
    _s = importlib.util.spec_from_file_location('models.CLUB', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.CLUB'] = _m
    _models_pkg.CLUB = _m
    _s.loader.exec_module(_m)

    # 8. Load models.our_model (DisST)
    _p = os.path.join(FEDDIS_PATH, 'models', 'our_model.py')
    _s = importlib.util.spec_from_file_location('models.our_model', _p)
    _m = importlib.util.module_from_spec(_s)
    _m.__package__ = 'models'
    sys.modules['models.our_model'] = _m
    _models_pkg.our_model = _m
    _s.loader.exec_module(_m)

    DisSTModel = _m.DisST

    # Restore original modules
    for key in ['lib', 'lib.utils', 'models', 'models.CLUB', 'models.AGCRN',
                'models.AGCRNCell', 'models.InterAGCN', 'models.layers',
                'models.our_model', 'models.graph_attention']:
        if key in _saved_modules:
            sys.modules[key] = _saved_modules[key]
        else:
            sys.modules.pop(key, None)

except Exception as e:
    print(f"WARNING: Could not import FedDis. Error: {e}")
    print(f"  Expected path: {FEDDIS_PATH}")
    import traceback
    traceback.print_exc()
    DisSTModel = None


class FedDisWrapper(nn.Module):
    """
    Wrapper for FedDis DisST model adapted to the unified baseline runner.

    DisST uses dual AGCRN encoders for disentangled spatial-temporal learning:
    - Global encoder: captures shared traffic patterns
    - Personal encoder: captures local-specific patterns
    - CLUB MI minimization between the two (handled internally)
    - Pattern memory banks for both personal and global features

    Input:  (batch, nodes, features, time)  -- runner format
    Output: (batch, nodes, pred_len)         -- runner format
    """
    def __init__(self, num_nodes, adj_filename, **kwargs):
        super().__init__()

        if DisSTModel is None:
            raise ImportError("FedDis DisST model not available. Check repository structure.")

        self.num_nodes = num_nodes
        self.device = kwargs.get('device', torch.device('cuda:0'))

        # FedDis parameters (from PEMS04.yaml defaults)
        input_dim = kwargs.get('input_dim', 1)
        output_dim = kwargs.get('output_dim', 1)
        pred_len = kwargs.get('pred_len', 12)
        d_model = kwargs.get('d_model', 64)

        # Actual history length (same logic as AutoFed)
        points_per_hour = kwargs.get('points_per_hour', 12)
        input_length = points_per_hour

        # Create mock args object with FedDis hyperparameters
        class Args:
            pass
        args = Args()
        args.num_nodes = num_nodes
        args.d_input = input_dim
        args.d_model = d_model
        args.d_output = output_dim
        args.output_T_dim = pred_len
        args.input_length = input_length
        args.batch_size = 32  # only used for mask tensor (unused in forward)
        args.mi_w = 4
        args.kw = 2.5
        args.embed_dim = 2
        args.bank_gamma = 0.5
        args.traffic_pattern_N = 32
        args.traffic_pattern_c = d_model
        args.traffic_pattern_temperature = 0.1

        self.pred_len = pred_len
        self.input_dim = input_dim

        # Load adjacency matrix for DisST
        adj = self._load_adjacency(adj_filename, num_nodes)

        # Create DisST model
        try:
            self.model = DisSTModel(
                args=args,
                adj=adj,
                in_channels=input_dim,
                embed_size=d_model,
                T_dim=input_length,
                output_T_dim=pred_len,
                output_dim=output_dim,
                device=self.device
            )
        except Exception as e:
            raise RuntimeError(f"Error creating FedDis DisST model: {e}")

    def _load_adjacency(self, adj_filename, num_nodes):
        """Load adjacency matrix and return as torch tensor"""
        try:
            if adj_filename.endswith('.npy'):
                adj_mx = np.load(adj_filename)
                adj = torch.from_numpy(adj_mx).float().to(self.device)
            elif adj_filename.endswith('.npz'):
                data = np.load(adj_filename)
                adj_mx = data.get('adj_mx', data.get('adjacency_matrix'))
                if adj_mx is None:
                    # Try first array
                    adj_mx = data[list(data.files)[0]]
                adj = torch.from_numpy(adj_mx).float().to(self.device)
            elif adj_filename.endswith('.pkl') or adj_filename.endswith('.pickle'):
                import pickle
                with open(adj_filename, 'rb') as f:
                    adj_dict = pickle.load(f)
                    if isinstance(adj_dict, list):
                        adj_mx = adj_dict[0]
                    elif isinstance(adj_dict, dict):
                        adj_mx = adj_dict.get('adj_mx', adj_dict.get('adjacency_matrix'))
                    else:
                        adj_mx = adj_dict
                adj = torch.from_numpy(np.array(adj_mx)).float().to(self.device)
            else:
                print(f"Warning: Unknown adj format, using identity matrix")
                adj = torch.eye(num_nodes).float().to(self.device)
            return adj
        except Exception as e:
            print(f"Warning: Could not load adjacency matrix: {e}, using identity")
            return torch.eye(num_nodes).float().to(self.device)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (batch, nodes, features, time) -- standard runner format

        Returns:
            output: (batch, nodes, pred_len)
        """
        # Convert: (batch, nodes, features, time) -> (batch, time, nodes, features)
        x_input = x.permute(0, 3, 1, 2)  # (B, T, N, F)

        # DisST forward: returns (S_global, D_personal)
        S, D = self.model(x_input)

        # Get predictions using predict_test (includes pattern extraction)
        Y, att, D_hat, S_hat = self.model.predict_test(D, S)

        # Y shape: (B, pred_len, N, d_output)
        # Convert to runner format: (B, N, pred_len)
        output = Y.permute(0, 2, 1, 3)  # (B, N, pred_len, d_output)
        output = output.squeeze(-1)  # (B, N, pred_len)

        return output


def get_model(config):
    """Factory function to create FedDis model"""
    return FedDisWrapper(**config)
