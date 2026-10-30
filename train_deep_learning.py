"""Train the reported LSTM, CNN and Transformer models from data.csv.

Usage (data.csv and vocab.pt next to this script):
    python train_deep_learning.py
    python train_deep_learning.py --data data.csv --model LSTM --target S1_exc

Inputs: smiles, gap (eV), S1_exc (eV), T1_exc (eV), T2_exc (eV).
Dependencies: NumPy, pandas, PyTorch. All model hyperparameters are fixed.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class BaseRegressor(nn.Module):
    def __init__(self, mean: float, std: float) -> None:
        super().__init__()
        self.register_buffer("target_mean", torch.tensor(float(mean)))
        self.register_buffer("target_std", torch.tensor(float(std)))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(x) * self.target_std + self.target_mean


class CNNRegressor(BaseRegressor):
    def __init__(self, vocab_size: int, max_len: int, mean: float, std: float,
                 embedding_dim: int = 64, channels: int = 64, dropout: float = 0.1) -> None:
        super().__init__(mean, std)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim, channels, kernel_size=k, padding=k // 2) for k in (3, 5)])
        self.head = nn.Sequential(nn.Linear(2 * channels, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        mask = x.ne(0)
        features = self.embedding(x).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            z = torch.relu(conv(features)).masked_fill(~mask.unsqueeze(1), -1e4)
            pooled.append(z.amax(dim=2))
        return self.head(torch.cat(pooled, dim=1)).squeeze(1)


class LSTMRegressor(BaseRegressor):
    def __init__(self, vocab_size: int, max_len: int, mean: float, std: float,
                 embedding_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__(mean, std)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        lengths = x.ne(0).sum(dim=1).cpu()
        packed = pack_padded_sequence(self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.head(torch.cat((hidden[-2], hidden[-1]), dim=1)).squeeze(1)


class TransformerRegressor(BaseRegressor):
    def __init__(self, vocab_size: int, max_len: int, mean: float, std: float,
                 embedding_dim: int = 64, feedforward_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__(mean, std)
        if embedding_dim % 4:
            raise ValueError("Transformer embedding_dim must be divisible by 4")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.position = nn.Embedding(max_len, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=4, dim_feedforward=feedforward_dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(embedding_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        mask = x.eq(0)
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        z = self.embedding(x) + self.position(pos)
        z = self.encoder(z, src_key_padding_mask=mask)
        valid = (~mask).unsqueeze(-1)
        pooled = (z * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        return self.head(pooled).squeeze(1)


MODELS = {"CNN": CNNRegressor, "Transformer": TransformerRegressor, "LSTM": LSTMRegressor}

import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

TARGET_COLUMNS = {'gap': 'gap (eV)', 'S1_exc': 'S1_exc (eV)',
                  'T1_exc': 'T1_exc (eV)', 'T2_exc': 'T2_exc (eV)'}
MAX_EPOCHS = 200
PATIENCE = 30
BASE_SEED = 42
CNN = {'batch_size': 256, 'learning_rate': 0.0003, 'weight_decay': 0.0001,
       'model_kwargs': {'embedding_dim': 96, 'channels': 96, 'dropout': 0.1}, 'seed': 50}
LSTM = {'batch_size': 128, 'learning_rate': 0.0007, 'weight_decay': 0.001,
        'model_kwargs': {'embedding_dim': 96, 'hidden_dim': 96, 'dropout': 0.2}, 'seed': 51}
TRANSFORMER_96 = {'batch_size': 128, 'learning_rate': 0.0003, 'weight_decay': 0.0001,
                  'model_kwargs': {'embedding_dim': 96, 'feedforward_dim': 192,
                                   'num_layers': 2, 'dropout': 0.1}, 'seed': 50}
TRANSFORMER_64 = {'batch_size': 64, 'learning_rate': 0.0003, 'weight_decay': 0.0001,
                  'model_kwargs': {'embedding_dim': 64, 'feedforward_dim': 128,
                                   'num_layers': 2, 'dropout': 0.1}, 'seed': 44}
CONFIG = {'CNN': {target: CNN for target in TARGET_COLUMNS},
          'LSTM': {target: LSTM for target in TARGET_COLUMNS},
          'Transformer': {'gap': TRANSFORMER_96, 'S1_exc': TRANSFORMER_64,
                          'T1_exc': TRANSFORMER_64, 'T2_exc': TRANSFORMER_96}}


def tokenize(smiles):
    tokens, i = [], 0
    while i < len(smiles):
        if smiles[i] == '[':
            j = smiles.find(']', i + 1)
            if j < 0:
                raise ValueError(f'Unmatched bracket in SMILES: {smiles}')
            tokens.append(smiles[i:j + 1])
            i = j + 1
        elif smiles[i:i + 2] in ('Cl', 'Br'):
            tokens.append(smiles[i:i + 2])
            i += 2
        else:
            tokens.append(smiles[i])
            i += 1
    return tokens


def read_data(path, vocab):
    columns = ['smiles', *TARGET_COLUMNS.values()]
    frame = pd.read_csv(path, usecols=columns, dtype={'smiles': 'string'}, low_memory=False)
    smiles = frame['smiles'].str.strip()
    targets = frame[list(TARGET_COLUMNS.values())].apply(pd.to_numeric, errors='coerce')
    valid = smiles.notna() & smiles.ne('') & np.isfinite(targets.to_numpy(dtype=np.float32)).all(axis=1)
    smiles = smiles[valid].astype(str).tolist()
    y = targets.loc[valid].to_numpy(dtype=np.float32, copy=True)
    n = len(smiles)
    if n < 10:
        raise ValueError('After filtering, at least 10 valid rows are required for an 8:1:1 split.')
    mapping, max_len = vocab['char_to_idx'], int(vocab['max_len'])
    if int(vocab['pad_idx']) != 0 or '?' not in mapping or '+' not in mapping:
        raise ValueError('Unexpected vocabulary format: padding and start tokens are required.')
    dtype = np.uint8 if len(mapping) <= 256 else np.int16
    x = np.zeros((n, max_len), dtype=dtype)
    for row, text in enumerate(smiles):
        words = tokenize(text)
        unknown = [t for t in words if t not in mapping]
        if unknown:
            raise ValueError(f'Unknown SMILES token {unknown[0]!r} on filtered row {row + 1}: {text}')
        if len(words) + 1 > max_len:
            raise ValueError(f'SMILES on filtered row {row + 1} needs {len(words) + 1} tokens, '
                             f'but vocab.pt allows {max_len}.')
        indices = [mapping['?']] + [mapping[t] for t in words]
        x[row, :len(indices)] = indices
    idx = np.random.default_rng(BASE_SEED).permutation(n)
    a = int(0.8 * n)
    b = a + int(0.1 * n)
    indices = {'train': idx[:a], 'val': idx[a:b], 'test': idx[b:]}
    print(f'Loaded {n} valid rows; train/validation/test = {a}/{b-a}/{n-b}', flush=True)
    return torch.from_numpy(x), torch.from_numpy(y), indices


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(x, y, batch, shuffle, device):
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=shuffle,
                      num_workers=0, pin_memory=device.type == 'cuda')


def mae(model, batches, device):
    model.eval()
    error, n = 0.0, 0
    with torch.inference_mode():
        for x, y in batches:
            predictions = model(x.to(device, non_blocking=True).long()).cpu()
            error += (predictions - y).abs().double().sum().item()
            n += len(y)
    if not n:
        raise ValueError('Empty evaluation set')
    return error / n


def train(model_name, target, inputs, vocab, output_dir):
    x, all_y, ids = inputs
    col = list(TARGET_COLUMNS).index(target)
    y = all_y[:, col]
    cfg = CONFIG[model_name][target]
    seed_all(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_x, val_x, test_x = (x[ids[s]] for s in ('train', 'val', 'test'))
    train_y, val_y, test_y = (y[ids[s]] for s in ('train', 'val', 'test'))
    mean = train_y.double().mean().item()
    std = max(train_y.double().std(unbiased=False).item(), 1e-6)
    model = MODELS[model_name](len(vocab['char_to_idx']), vocab['max_len'], mean, std,
                               **cfg['model_kwargs']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                                  weight_decay=cfg['weight_decay'])
    loss_fn = nn.L1Loss()
    train_loader = loader(train_x, train_y, cfg['batch_size'], True, device)
    val_loader = loader(val_x, val_y, cfg['batch_size'], False, device)
    best_mae, best_epoch, best_state, stagnant = float('inf'), 0, None, 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True).long()
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model.forward_normalized(batch_x),
                           (batch_y - model.target_mean) / model.target_std)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss for {model_name}/{target}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(batch_y)
        val_mae = mae(model, val_loader, device)
        history.append({'epoch': epoch, 'train_normalized_mae': loss_sum / len(train_y),
                        'validation_mae': val_mae})
        print(f'{model_name}/{target} epoch {epoch}/{MAX_EPOCHS}: '
              f'validation MAE={val_mae:.6f} eV', flush=True)
        if val_mae < best_mae - 1e-8:
            best_mae, best_epoch, stagnant = val_mae, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stagnant += 1
            if stagnant >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError('No valid model checkpoint was selected.')
    model.load_state_dict(best_state)
    test_mae = mae(model, loader(test_x, test_y, cfg['batch_size'], False, device), device)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f'{model_name}_{target}'
    torch.save({'state_dict': best_state, 'model': model_name, 'target': target,
                'model_kwargs': cfg['model_kwargs'], 'vocab': vocab,
                'target_mean': mean, 'target_std': std, 'seed': cfg['seed']},
               output_dir / f'{prefix}_model.pt')
    result = {'model': model_name, 'target': target, 'configuration': cfg,
              'max_epochs': MAX_EPOCHS, 'patience': PATIENCE, 'best_epoch': best_epoch,
              'validation_mae_eV': best_mae, 'test_mae_eV': test_mae}
    (output_dir / f'{prefix}_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    with (output_dir / f'{prefix}_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f'{prefix} test MAE: {test_mae:.6f} eV', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().with_name('data.csv'))
    parser.add_argument('--vocab', type=Path, default=Path(__file__).resolve().with_name('vocab.pt'))
    parser.add_argument('--model', choices=['all', *MODELS], default='all')
    parser.add_argument('--target', choices=['all', *TARGET_COLUMNS], default='all')
    parser.add_argument('--output-dir', type=Path, default=Path('deep_learning_results'))
    args = parser.parse_args()
    try:
        vocab = torch.load(args.vocab, map_location='cpu', weights_only=True)
    except TypeError:
        vocab = torch.load(args.vocab, map_location='cpu')
    inputs = read_data(args.data, vocab)
    model_names = list(MODELS) if args.model == 'all' else [args.model]
    targets = list(TARGET_COLUMNS) if args.target == 'all' else [args.target]
    for model_name in model_names:
        for target in targets:
            train(model_name, target, inputs, vocab, args.output_dir)


if __name__ == '__main__':
    main()
