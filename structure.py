from rdkit import Chem
from rdkit.Chem import Draw

smiles = r"O=C(N2[*])C1=CC([*])=CC=C1C2=O"

mol = Chem.MolFromSmiles(smiles)

print("SMILES:", smiles)
print("Molecule valid:", mol is not None)

if mol is not None:

    # PRINT EACH ATOM AND ITS CONNECTIONS
    for atom in mol.GetAtoms():
        print(
            "Atom:", atom.GetIdx(),
            "Element:", atom.GetSymbol(),
            "Neighbors:", [n.GetIdx() for n in atom.GetNeighbors()]
        )

    # PUT ATOM NUMBERS ON DRAWING
    for atom in mol.GetAtoms():
        atom.SetProp("atomNote", str(atom.GetIdx()))

    Draw.MolToFile(
        mol,
        "complex_group_check.png",
        size=(900, 900)
    )