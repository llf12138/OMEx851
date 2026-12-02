"""Look up an exact released smiles_xyz key or resolve one from a mol_N record ID.

Example:
    python query_omex851_xyz.py --csv OMEx851_data.csv --id mol_1
    python query_omex851_xyz.py --csv OMEx851_data.csv --id mol_1 \
        --zip OMEx851_xyz.zip --xyz-dir selected_xyz

The search uses the canonical isomeric SMILES as stored in the release.
It returns each independent record and can copy the matching archived XYZ
files. Geometry comparison and chemical graph reconstruction are separate steps.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import re
import sys
from zipfile import ZipFile


def get_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        records=csv.DictReader(stream)
        if not records.fieldnames or not {"name","smiles_xyz"} <= set(records.fieldnames):
            raise ValueError("The CSV must contain name and smiles_xyz fields.")
        yield from records


def options():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,default=Path("OMEx851_data.csv"),help="released property table")
    search=p.add_mutually_exclusive_group(required=True)
    search.add_argument("--id",help="an original mol_N record ID")
    search.add_argument("--smiles-xyz",help="an exact canonical key from the smiles_xyz field")
    p.add_argument("--zip",type=Path,default=Path("OMEx851_xyz.zip"),help="released XYZ ZIP")
    p.add_argument("--xyz-dir",type=Path,help="new or existing directory for the copied XYZ files")
    return p.parse_args()


def main():
    args=options()
    if args.id and not re.fullmatch(r"mol_[1-9][0-9]*",args.id):
        raise SystemExit("Use an original mol_N record ID.")
    key=args.smiles_xyz
    if args.id:
        key=next((row["smiles_xyz"] for row in get_rows(args.csv) if row["name"]==args.id),None)
    if not key:
        raise SystemExit("No nonempty smiles_xyz key was found.")
    matched=[row for row in get_rows(args.csv) if row["smiles_xyz"]==key]
    if not matched:
        raise SystemExit("No records match the supplied smiles_xyz key.")
    names=[row["name"] for row in matched]
    if len(set(names))!=len(names) or not all(re.fullmatch(r"mol_[1-9][0-9]*",name) for name in names):
        raise ValueError("The matching records have invalid or duplicate mol_N identifiers.")
    if args.xyz_dir is not None:
        args.xyz_dir.mkdir(parents=True,exist_ok=True)
        with ZipFile(args.zip) as archive:
            files={name:archive.read(f"xyz/{name}.xyz") for name in names}
            targets={name:args.xyz_dir/f"{name}.xyz" for name in names}
            if any(target.exists() for target in targets.values()):
                raise FileExistsError("At least one requested XYZ file already exists.")
            for name,data in files.items():
                with targets[name].open("xb") as stream:
                    stream.write(data)
    writer=csv.DictWriter(sys.stdout,fieldnames=list(matched[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(matched)


if __name__=="__main__":
    main()
