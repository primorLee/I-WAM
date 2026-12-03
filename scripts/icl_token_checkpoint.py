"""Retire old token optimizers while preserving their exact model weights."""
import re
from pathlib import Path

import torch


def dedicated_optimizer_subset(auxiliary, reader):
    """The saved auxiliary group was ordered dedicated, bridges, action decoder."""
    params = list(reader.parameters())
    assert len(auxiliary['param_groups']) == 1
    group = dict(auxiliary['param_groups'][0])
    ids = group['params'][:len(params)]
    assert len(ids) == len(params)
    for key, parameter in zip(ids, params):
        state = auxiliary['state'].get(key, {})
        for name in ('exp_avg', 'exp_avg_sq'):
            if name in state: assert state[name].shape == parameter.shape
    group['params'] = list(range(len(params)))
    return {'param_groups': [group], 'state': {
        i: auxiliary['state'][key] for i, key in enumerate(ids) if key in auxiliary['state']}}


def apply_pretrained_reader(reader, optimizer, packet):
    """Update only reader tensors and moments, preserving other auxiliary states."""
    reader.load_state_dict(packet['dedicated'], strict=True)
    names = dict(reader.named_parameters())
    assert set(packet['named_optimizer']) <= set(names)
    for name, parameter in names.items():
        if name in packet['named_optimizer']:
            optimizer.state[parameter] = {
                k: (v.to(parameter.device) if torch.is_tensor(v) and k != 'step' else v)
                for k, v in packet['named_optimizer'][name].items()}
        else:
            optimizer.state.pop(parameter, None)


def retire_token_optimizers(folder, current):
    folder, current = Path(folder).resolve(), Path(current).resolve()
    assert current.parent == folder and current.is_file()
    for old in folder.glob('token_step*.pt'):
        if old.resolve() == current or not re.fullmatch(r'token_step\d{6}\.pt', old.name):
            continue
        packet = torch.load(old, map_location='cpu', mmap=True, weights_only=False)
        weights = old.with_name(old.stem + '_weights_only.pt')
        if not weights.exists():
            temp = weights.with_suffix('.tmp')
            torch.save({k: v for k, v in packet.items()
                        if k not in ('optimizer', 'named_optimizer')}, temp)
            temp.replace(weights)
        saved = torch.load(weights, map_location='cpu', mmap=True, weights_only=False)
        assert 'optimizer' not in saved and 'named_optimizer' not in saved
        assert saved['pretrain_step'] == packet['pretrain_step']
        assert saved['dedicated'].keys() == packet['dedicated'].keys()
        assert all(torch.equal(v, saved['dedicated'][k]) for k, v in packet['dedicated'].items())
        del saved, packet
        old.unlink()
        old.with_suffix('.json').unlink(missing_ok=True)
