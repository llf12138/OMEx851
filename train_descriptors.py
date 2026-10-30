"""Train RF, ETR and GBRT on the 93 molecular descriptors in data.csv.

Usage: python train_descriptors.py
Optional: --data PATH --model rf|etr|gbrt --target gap|S1_exc|T1_exc|T2_exc
Requires numpy, pandas, scikit-learn, joblib and threadpoolctl.
The selected model parameters are fixed below; no tuning is performed.
"""
from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

TARGETS = {
    "gap": "gap (eV)",
    "S1_exc": "S1_exc (eV)",
    "T1_exc": "T1_exc (eV)",
    "T2_exc": "T2_exc (eV)",
}
DESCRIPTORS = ['MaxAbsEStateIndex',
 'MinAbsEStateIndex',
 'MinEStateIndex',
 'qed',
 'SPS',
 'MolWt',
 'NumRadicalElectrons',
 'MaxPartialCharge',
 'MinPartialCharge',
 'FpDensityMorgan1',
 'FpDensityMorgan3',
 'BCUT2D_MWHI',
 'BCUT2D_MWLOW',
 'BCUT2D_CHGHI',
 'BCUT2D_CHGLO',
 'BCUT2D_LOGPHI',
 'BCUT2D_LOGPLOW',
 'BCUT2D_MRLOW',
 'AvgIpc',
 'BalabanJ',
 'BertzCT',
 'Chi1v',
 'Chi3n',
 'Chi3v',
 'HallKierAlpha',
 'Ipc',
 'Kappa2',
 'Kappa3',
 'PEOE_VSA1',
 'PEOE_VSA10',
 'PEOE_VSA11',
 'PEOE_VSA14',
 'PEOE_VSA2',
 'PEOE_VSA3',
 'PEOE_VSA5',
 'PEOE_VSA6',
 'PEOE_VSA7',
 'PEOE_VSA8',
 'PEOE_VSA9',
 'SMR_VSA1',
 'SMR_VSA10',
 'SMR_VSA3',
 'SMR_VSA4',
 'SMR_VSA5',
 'SMR_VSA6',
 'SMR_VSA7',
 'SMR_VSA9',
 'SlogP_VSA1',
 'SlogP_VSA10',
 'SlogP_VSA11',
 'SlogP_VSA12',
 'SlogP_VSA2',
 'SlogP_VSA3',
 'SlogP_VSA4',
 'SlogP_VSA5',
 'TPSA',
 'EState_VSA1',
 'EState_VSA10',
 'EState_VSA2',
 'EState_VSA3',
 'EState_VSA4',
 'EState_VSA5',
 'EState_VSA6',
 'EState_VSA7',
 'EState_VSA8',
 'EState_VSA9',
 'VSA_EState1',
 'VSA_EState10',
 'VSA_EState2',
 'VSA_EState3',
 'VSA_EState4',
 'VSA_EState5',
 'VSA_EState7',
 'VSA_EState8',
 'VSA_EState9',
 'FractionCSP3',
 'NumAliphaticCarbocycles',
 'NumAliphaticRings',
 'NumAmideBonds',
 'NumAtomStereoCenters',
 'NumHeteroatoms',
 'NumHeterocycles',
 'NumRotatableBonds',
 'RingCount',
 'MolLogP',
 'fr_NH0',
 'fr_N_O',
 'fr_aniline',
 'fr_ester',
 'fr_ether',
 'fr_halogen',
 'fr_hdrzine',
 'fr_methoxy']
SEED = 42


def make_model(name: str, n_jobs: int):
    if name in ("rf", "etr"):
        cls = RandomForestRegressor if name == "rf" else ExtraTreesRegressor
        return cls(n_estimators=48, criterion="absolute_error", max_depth=16,
                   min_samples_leaf=10, max_features=0.7, bootstrap=True,
                   max_samples=0.25, n_jobs=n_jobs, random_state=SEED)
    if name == "gbrt":
        return GradientBoostingRegressor(loss="absolute_error", n_estimators=100,
                                        learning_rate=0.07, max_depth=3,
                                        min_samples_leaf=20, subsample=0.25,
                                        max_features=0.7, random_state=SEED)
    raise ValueError(f"Unsupported model: {name}")


def load_data(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find data.csv: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    needed = ["smiles", *TARGETS.values(), *DESCRIPTORS]
    missing = [column for column in needed if column not in header]
    if missing:
        raise ValueError("data.csv is missing required columns: " + ", ".join(missing))
    frame = pd.read_csv(path, usecols=needed, low_memory=False)
    smiles = frame["smiles"].astype("string").str.strip()
    target_frame = frame[list(TARGETS.values())].apply(pd.to_numeric, errors="coerce")
    targets = target_frame.to_numpy(dtype=np.float32, copy=True)
    keep = (smiles.notna() & smiles.ne("")).to_numpy(dtype=bool, na_value=False)
    keep &= np.isfinite(targets).all(axis=1)
    if keep.sum() < 10:
        raise ValueError("At least 10 records with SMILES and all four finite targets are required")
    features = frame.loc[keep, DESCRIPTORS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    features[~np.isfinite(features)] = np.nan
    targets = targets[keep]
    indices = np.random.default_rng(SEED).permutation(len(targets))
    train_end = int(0.8 * len(indices))
    val_end = train_end + int(0.1 * len(indices))
    splits = {"train": indices[:train_end], "val": indices[train_end:val_end], "test": indices[val_end:]}
    print(f"Accepted {len(targets):,} records; train/validation/test: "
          f"{len(splits['train']):,}/{len(splits['val']):,}/{len(splits['test']):,}.")
    return features, targets, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().with_name("data.csv"))
    parser.add_argument("--model", choices=("rf", "etr", "gbrt"))
    parser.add_argument("--target", choices=tuple(TARGETS))
    parser.add_argument("--output-dir", type=Path, default=Path("descriptor_models"))
    parser.add_argument("--n-jobs", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1")
    x, y, splits = load_data(args.data)
    imputer_args = {"strategy": "median", "copy": True}
    if "keep_empty_features" in inspect.signature(SimpleImputer).parameters:
        imputer_args["keep_empty_features"] = True
    imputer = SimpleImputer(**imputer_args)
    x_train = imputer.fit_transform(x[splits["train"]])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chosen_models = (args.model,) if args.model else ("rf", "etr", "gbrt")
    chosen_targets = (args.target,) if args.target else tuple(TARGETS)
    for model_name in chosen_models:
        for target_name in chosen_targets:
            target_index = list(TARGETS).index(target_name)
            estimator = make_model(model_name, args.n_jobs)
            print(f"Training {model_name}/{target_name}...", flush=True)
            with threadpool_limits(limits=1):
                estimator.fit(x_train, y[splits["train"], target_index])
            model = Pipeline([("imputer", imputer), ("regressor", estimator)])
            path = args.output_dir / f"descriptors_{model_name}_{target_name}.joblib"
            joblib.dump(model, path, compress=3)
            for split in ("train", "val", "test"):
                ids = splits[split]
                mae = mean_absolute_error(y[ids, target_index], model.predict(x[ids]))
                print(f"{model_name}/{target_name} {split} MAE: {mae:.6f} eV", flush=True)
            print(f"Saved model: {path}", flush=True)


if __name__ == "__main__":
    main()
