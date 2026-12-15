from rdkit import Chem
from rdkit.Chem import Draw

# Candidate P24 structure
smiles =   "c1([*:100])c([*:101])c([*:102])c([*:103])c([*:104])c1[*:105]"

mol = Chem.MolFromSmiles(smiles)

print("Molecule valid:", mol is not None)

if mol is not None:
    print("Canonical SMILES:", Chem.MolToSmiles(mol))
    print("Number of atoms:", mol.GetNumAtoms())

    Draw.MolToFile(
        mol,
        "S20_test.png",
        size=(800, 500)
    )

    print("Image saved as S20_test.png")