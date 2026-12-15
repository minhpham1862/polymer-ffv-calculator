from rdkit import Chem
from wu_patterns import WU_PATTERNS
from calculator import get_group_atoms

smiles = "CC1(C)CC3(CC(C)(C)C4=C3C=CC=C4)C2=C1C=CC=C2"

mol = Chem.MolFromSmiles(smiles)
pattern = WU_PATTERNS["S2"]

print("Molecule valid:", mol is not None)
print("S2 pattern valid:", pattern is not None)

matches = mol.GetSubstructMatches(pattern)

print("Matches:", matches)
print("Number of S2 matches:", len(matches))

for match in matches:
    group_atoms = get_group_atoms(pattern, match)

    print("Full match:", match)
    print("S2 group atoms:", group_atoms)
    print("Number of S2 group atoms:", len(group_atoms))