"""Reproduce the four OMEx851 XYZ revision classification fields.

Usage: python classify_molecules.py --input INPUT.csv --output OUTPUT.csv
Input must contain a smiles column. The source file is never overwritten.
"""
import argparse
import csv
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")
MOTIF_SMARTS = {
    "amide": "[#7]-[CX3](=[OX1])",
    "imide": "[CX3](=[OX1])-[#7]-[CX3](=[OX1])",
    "hydrazone": "[CX3]=[NX2]-[#7]",
    "nitrile": "[CX2]#[NX1]",
    "quinoxaline": "c1ccc2nccnc2c1",
    "quinoline": "c1ccc2ncccc2c1",
    "indole": "c1ccc2[nH,n]ccc2c1",
    "benzimidazole": "c1ccc2[nH,n]cnc2c1",
    "phenazine": "c1ccc2nc3ccccc3nc2c1",
    "pyridine_ring": "n1ccccc1",
    "pyrrole_ring": "[nH,n]1cccc1",
    "furan_ring": "o1cccc1",
    "thiophene_ring": "s1cccc1",
    "ester": "[CX3](=[OX1])[OX2H0][#6]",
    "carboxylic_acid": "[CX3](=[OX1])[OX2H1]",
    "ketone": "[#6][CX3](=[OX1])[#6]",
    "aldehyde": "[CX3H1](=[OX1])[#6]",
    "lactam": "[N;R]@[C;R](=[O])",
    "lactone": "[O;R]@[C;R](=[O])",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "urea": "[NX3][CX3](=[OX1])[NX3]",
    "carbamate": "[NX3][CX3](=[OX1])[OX2]",
    "hydrazide": "[CX3](=[OX1])[NX3][NX3]",
    "imine": "[CX3]=[NX2]",
    "azo": "[N]=[N]",
    "nitro": "[N+](=[O])[O-]",
}

MOTIF_NAMES = ("acene", "naphthalene_core", *MOTIF_SMARTS)

STRUCTURE_NAMES = (
    "explicit_double_bond",
    "explicit_triple_bond",
    "explicit_double_or_triple_bond",
    "carbon_carbon_double_bond",
    "carbon_carbon_triple_bond",
    "pi_or_aromatic_bond",
    "aromatic_compound",
    "acyclic",
    "monocyclic",
    "polycyclic",
    "heterocycle",
    "fused_heterocycle",
    "heteroaromatic_ring",
    "saturated_heterocycle",
    "carbocycle",
    "fused_carbocycle",
    "aromatic_carbocycle",
    "fused_aromatic_carbocycle",
    "saturated_carbocycle",
    "both_hetero_and_carbo_rings",
    "fused_hetero_carbo_rings",
    "aromatic_compound_with_carbocycle",
    "spirocyclic",
    "bridged_polycyclic",
)

def compile_queries() -> tuple[tuple[str, Chem.Mol], ...]:
    result = []
    for name, smarts in MOTIF_SMARTS.items():
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"Invalid SMARTS for {name}: {smarts}")
        result.append((name, query))
    return tuple(result)

QUERIES = compile_queries()

def is_linear_acene(mol: Chem.Mol, atom_rings: tuple, fused: dict) -> bool:
    """Detect a linear run of >=3 fused aromatic all-carbon six-rings."""
    eligible = {
        i
        for i, ring in enumerate(atom_rings)
        if len(ring) == 6
        and all(
            mol.GetAtomWithIdx(a).GetAtomicNum() == 6
            and mol.GetAtomWithIdx(a).GetIsAromatic()
            for a in ring
        )
    }
    if len(eligible) < 3:
        return False
    neighbours = {i: set() for i in eligible}
    for (i, j), common_bonds in fused.items():
        if i in eligible and j in eligible and len(common_bonds) == 1:
            neighbours[i].add(j)
            neighbours[j].add(i)

    remaining = set(eligible)
    while remaining:
        seed = remaining.pop()
        component = {seed}
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            for neighbour in neighbours[current] & remaining:
                remaining.remove(neighbour)
                component.add(neighbour)
                frontier.append(neighbour)
        if len(component) < 3:
            continue
        degree = {i: len(neighbours[i] & component) for i in component}
        if sum(d == 1 for d in degree.values()) != 2 or any(d not in (1, 2) for d in degree.values()):
            continue

        straight = True
        for i in component:
            if degree[i] != 2:
                continue
            ring = atom_rings[i]
            positions = []
            for j in neighbours[i] & component:
                shared_bond = next(iter(fused[tuple(sorted((i, j)))]))
                bond = mol.GetBondWithIdx(shared_bond)
                endpoints = {bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()}
                positions.append(
                    next(
                        k
                        for k in range(6)
                        if {ring[k], ring[(k + 1) % 6]} == endpoints
                    )
                )
            if abs(positions[0] - positions[1]) != 3:
                straight = False
                break
        if straight:
            return True
    return False

def classify(mol: Chem.Mol) -> tuple[dict[str, bool], dict[str, bool]]:
    motifs = {name: mol.HasSubstructMatch(query) for name, query in QUERIES}

    bonds = tuple(mol.GetBonds())
    double_bonds = [b for b in bonds if b.GetBondType() == BondType.DOUBLE]
    triple_bonds = [b for b in bonds if b.GetBondType() == BondType.TRIPLE]
    aromatic = any(atom.GetIsAromatic() for atom in mol.GetAtoms())

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    bond_rings = ring_info.BondRings()
    carbon = [all(mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for a in ring) for ring in atom_rings]
    aromatic_ring = [all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring) for ring in atom_rings]
    saturated = [
        all(mol.GetBondWithIdx(b).GetBondType() == BondType.SINGLE for b in ring)
        for ring in bond_rings
    ]

    fused = {}
    spiro = False
    bridged = False
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            common_atoms = set(atom_rings[i]) & set(atom_rings[j])
            common_bonds = set(bond_rings[i]) & set(bond_rings[j])
            if common_bonds:
                fused[(i, j)] = common_bonds
            elif len(common_atoms) == 1:
                spiro = True
            elif len(common_atoms) >= 2:
                bridged = True

    aromatic_carbon_fused = any(
        carbon[i] and carbon[j] and aromatic_ring[i] and aromatic_ring[j]
        for i, j in fused
    )
    six_carbon_aromatic = {
        i for i, ring in enumerate(atom_rings)
        if len(ring) == 6 and carbon[i] and aromatic_ring[i]
    }
    edges = [(i, j) for (i, j), shared in fused.items()
             if len(shared) == 1 and i in six_carbon_aromatic and j in six_carbon_aromatic]
    degree = {}
    for i, j in edges:
        degree[i] = degree.get(i, 0) + 1
        degree[j] = degree.get(j, 0) + 1
    two_ring_acene = any(degree[i] == degree[j] == 1 for i, j in edges)
    motifs["naphthalene_core"] = bool(edges)
    motifs["acene"] = two_ring_acene or is_linear_acene(mol, atom_rings, fused)

    has_heterocycle = any(not is_carbon for is_carbon in carbon)
    has_carbocycle = any(carbon)
    structures = {
        "explicit_double_bond": bool(double_bonds),
        "explicit_triple_bond": bool(triple_bonds),
        "explicit_double_or_triple_bond": bool(double_bonds or triple_bonds),
        "carbon_carbon_double_bond": any(
            b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6
            for b in double_bonds
        ),
        "carbon_carbon_triple_bond": any(
            b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6
            for b in triple_bonds
        ),
        "pi_or_aromatic_bond": bool(double_bonds or triple_bonds or aromatic),
        "aromatic_compound": aromatic,
        "acyclic": len(atom_rings) == 0,
        "monocyclic": len(atom_rings) == 1,
        "polycyclic": len(atom_rings) >= 2,
        "heterocycle": has_heterocycle,
        "fused_heterocycle": any(not carbon[i] or not carbon[j] for i, j in fused),
        "heteroaromatic_ring": any(not carbon[i] and aromatic_ring[i] for i in range(len(atom_rings))),
        "saturated_heterocycle": any(not carbon[i] and saturated[i] for i in range(len(atom_rings))),
        "carbocycle": has_carbocycle,
        "fused_carbocycle": any(carbon[i] and carbon[j] for i, j in fused),
        "aromatic_carbocycle": any(carbon[i] and aromatic_ring[i] for i in range(len(atom_rings))),
        "fused_aromatic_carbocycle": aromatic_carbon_fused,
        "saturated_carbocycle": any(carbon[i] and saturated[i] for i in range(len(atom_rings))),
        "both_hetero_and_carbo_rings": has_heterocycle and has_carbocycle,
        "fused_hetero_carbo_rings": any(carbon[i] != carbon[j] for i, j in fused),
        "aromatic_compound_with_carbocycle": aromatic and has_carbocycle,
        "spirocyclic": spiro,
        "bridged_polycyclic": bridged,
    }
    return motifs, structures

MOTIF_PRIORITY = (
    "acene",
    "quinoxaline",
    "phenazine",
    "benzimidazole",
    "indole",
    "quinoline",
    "naphthalene_core",
    "imide",
    "hydrazone",
    "hydrazide",
    "lactam",
    "lactone",
    "sulfonamide",
    "urea",
    "carbamate",
    "amide",
    "nitrile",
    "carboxylic_acid",
    "ester",
    "ketone",
    "aldehyde",
    "azo",
    "nitro",
    "imine",
    "pyridine_ring",
    "pyrrole_ring",
    "furan_ring",
    "thiophene_ring",
)

STRUCTURE_PRIORITY = (
    "spirocyclic",
    "bridged_polycyclic",
    "fused_hetero_carbo_rings",
    "fused_heterocycle",
    "heteroaromatic_ring",
    "saturated_heterocycle",
    "heterocycle",
    "fused_aromatic_carbocycle",
    "fused_carbocycle",
    "aromatic_carbocycle",
    "saturated_carbocycle",
    "carbocycle",
    "carbon_carbon_triple_bond",
    "carbon_carbon_double_bond",
    "explicit_triple_bond",
    "explicit_double_bond",
    "aromatic_compound",
    "acyclic",
)

def choose_primary(labels: str, priority: tuple[str, ...]) -> str:
    if labels in ("", "none", "invalid_smiles"):
        return labels or "none"
    present = set(labels.split(";"))
    for name in priority:
        if name in present:
            return name
    return labels.split(";", 1)[0]
LABEL_COLUMNS = ("motif_labels", "motif_primary_label", "structure_labels", "structure_primary_label")

def classify_labels(mol):
    motifs, structures = classify(mol)
    motif_labels = ";".join(name for name in MOTIF_NAMES if motifs[name]) or "none"
    structure_labels = ";".join(name for name in STRUCTURE_NAMES if structures[name]) or "none"
    return [motif_labels, choose_primary(motif_labels, MOTIF_PRIORITY),
            structure_labels, choose_primary(structure_labels, STRUCTURE_PRIORITY)]

def classify_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return classify_labels(mol) if mol is not None else ["invalid_smiles"] * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must differ.")
    with args.input.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "smiles" not in reader.fieldnames:
            raise ValueError("Input CSV must contain a smiles column.")
        fields = list(reader.fieldnames)
        fields.extend(name for name in LABEL_COLUMNS if name not in fields)
        with args.output.open("x", encoding="utf-8-sig", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                row.update(dict(zip(LABEL_COLUMNS, classify_smiles(row["smiles"]))))
                writer.writerow(row)

if __name__ == "__main__":
    main()
