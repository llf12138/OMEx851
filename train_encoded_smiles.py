"""Train RF, ETR and GBRT models using encoded SMILES from data.csv.

Place data.csv and vocab.pt next to this script, then run:
    python train_encoded_smiles.py

Optional: --data /path/to/data.csv --model rf --target gap --output-dir results
The supplied vocab.pt must be alongside this script (or pass --vocab).
Dependencies: numpy, pandas, scikit-learn and joblib.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits

TARGETS = {
    'gap': 'gap (eV)',
    'S1_exc': 'S1_exc (eV)',
    'T1_exc': 'T1_exc (eV)',
    'T2_exc': 'T2_exc (eV)',
}
SEED = 42


def tokenize(smiles: str) -> list[str]:
    result = []
    i = 0
    while i < len(smiles):
        if smiles[i] == '[':
            end = smiles.find(']', i + 1)
            if end < 0:
                raise ValueError(f'Unclosed bracket in SMILES: {smiles!r}')
            result.append(smiles[i:end + 1])
            i = end + 1
        elif smiles[i:i + 2] in ('Cl', 'Br'):
            result.append(smiles[i:i + 2])
            i += 2
        else:
            result.append(smiles[i])
            i += 1
    return result


def encode_smiles(smiles: pd.Series, vocab: dict) -> np.ndarray:
    token_ids = vocab['char_to_idx']
    max_len = int(vocab['max_len'])
    pad = int(vocab['pad_idx'])
    bos = int(vocab['bos_idx'])
    if token_ids.get('+') != pad or token_ids.get('?') != bos:
        raise ValueError('Vocabulary padding/start tokens do not match its recorded indices')
    dtype = np.uint8 if max(token_ids.values()) <= 255 else np.int32
    encoded = np.full((len(smiles), max_len), pad, dtype=dtype)
    for row, value in enumerate(smiles):
        seq = tokenize(value)
        if '+' in seq or '?' in seq:
            raise ValueError(f'SMILES at valid-row index {row} conflicts with the vocabulary special tokens: {value!r}')
        if len(seq) + 1 > max_len:
            raise ValueError(f'SMILES at valid-row index {row} exceeds vocabulary max_len={max_len}: {value!r}')
        missing = sorted(set(seq).difference(token_ids))
        if missing:
            raise ValueError(f'SMILES at valid-row index {row} contains tokens absent from vocab.pt: {missing}')
        encoded[row, 0] = bos
        encoded[row, 1:len(seq) + 1] = [token_ids[token] for token in seq]
    return encoded


def load_vocab(path: Path) -> dict:
    # The supplied vocab.pt contains only a plain dictionary of strings and integers.
    # A restricted reader avoids needing PyTorch for these scikit-learn models.
    class PlainUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError('Objects requiring imported classes are not allowed')

        def persistent_load(self, pid):
            raise pickle.UnpicklingError('Persistent objects are not allowed')

    with zipfile.ZipFile(path) as archive:
        matches = [item for item in archive.infolist() if item.filename.endswith('/data.pkl')]
        if len(matches) != 1 or matches[0].file_size > 2_000_000:
            raise ValueError('vocab.pt must contain one small vocabulary dictionary')
        vocab = PlainUnpickler(io.BytesIO(archive.read(matches[0]))).load()
    if not isinstance(vocab, dict) or not isinstance(vocab.get('char_to_idx'), dict):
        raise ValueError('vocab.pt does not contain the expected dictionary')
    return vocab


def load_data(path: Path):
    required = ['smiles', *TARGETS.values()]
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f'data.csv is missing required columns: {missing}')
    data = pd.read_csv(path, usecols=required, low_memory=False)
    smiles = data['smiles'].astype('string').str.strip()
    with np.errstate(over='ignore', invalid='ignore'):
        values = data[list(TARGETS.values())].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    keep = (smiles.notna() & smiles.ne('')).to_numpy(dtype=bool, na_value=False)
    keep &= np.isfinite(values).all(axis=1)
    removed = int((~keep).sum())
    smiles = smiles[keep].astype(str).reset_index(drop=True)
    values = values[keep]
    if len(smiles) < 10:
        raise ValueError('At least 10 rows with SMILES and all four target values are required')
    print(f'Retained {len(smiles):,} valid rows; removed {removed:,} incomplete rows.')
    return smiles, values


def build_model(name: str, n_jobs: int):
    # Fixed configurations selected for the reported models; no tuning.
    if name in ('rf', 'etr'):
        cls = RandomForestRegressor if name == 'rf' else ExtraTreesRegressor
        return cls(n_estimators=48, criterion='absolute_error', max_depth=16,
                   min_samples_leaf=10, max_features=0.7, bootstrap=True,
                   max_samples=0.25, n_jobs=n_jobs, random_state=SEED)
    if name == 'gbrt':
        return GradientBoostingRegressor(loss='absolute_error', n_estimators=100,
                                         learning_rate=0.07, max_depth=3,
                                         min_samples_leaf=20, subsample=0.25,
                                         max_features=0.7, random_state=SEED)
    raise ValueError(f'Unsupported model {name!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().with_name('data.csv'))
    parser.add_argument('--vocab', type=Path, default=Path(__file__).resolve().with_name('vocab.pt'))
    parser.add_argument('--model', choices=('all', 'rf', 'etr', 'gbrt'), default='all')
    parser.add_argument('--target', choices=('all', *TARGETS), default='all')
    parser.add_argument('--output-dir', type=Path, default=Path('trained_encoded_smiles'))
    parser.add_argument('--n-jobs', type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    if not args.data.is_file():
        parser.error(f'Cannot find data.csv: {args.data}')
    if not args.vocab.is_file():
        parser.error(f'Cannot find vocab.pt: {args.vocab}')
    smiles, values = load_data(args.data)
    vocab = load_vocab(args.vocab)
    encoded = encode_smiles(smiles, vocab)
    order = np.random.default_rng(SEED).permutation(len(smiles))
    train_end = int(len(order) * 0.8)
    val_end = train_end + int(len(order) * 0.1)
    train, test = order[:train_end], order[val_end:]
    print(f'Split: train {len(train):,}, validation {val_end - train_end:,}, test {len(test):,}')
    models = ('rf', 'etr', 'gbrt') if args.model == 'all' else (args.model,)
    targets = tuple(TARGETS) if args.target == 'all' else (args.target,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for model_name in models:
        for target in targets:
            column = list(TARGETS).index(target)
            model = build_model(model_name, args.n_jobs)
            with threadpool_limits(limits=1):
                model.fit(encoded[train], values[train, column])
            mae = float(mean_absolute_error(values[test, column], model.predict(encoded[test])))
            output = args.output_dir / f'{model_name}_{target}_encoded_smiles.joblib'
            joblib.dump({'model': model, 'target': target, 'vocab': vocab}, output, compress=3)
            results.append({'model': model_name, 'target': target, 'test_mae_eV': mae})
            print(f'{model_name} {target}: test MAE = {mae:.6f} eV; saved {output}', flush=True)
    (args.output_dir / 'test_mae.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
