from rdkit import Chem

smiles = "CC1(C)CC3(CC(C)(C)C4=C3C=CC=C4)C2=C1C=CC=C2"

mol = Chem.MolFromSmiles(smiles)

# Red aromatic atoms = context
context_atoms = set(range(9, 21))

context_number = 100

for atom in mol.GetAtoms():
    if atom.GetIdx() in context_atoms:
        atom.SetAtomMapNum(context_number)
        context_number += 1
    else:
        # Black atoms = actual Wu group
        atom.SetAtomMapNum(0)

smarts = Chem.MolToSmarts(mol)

print("SMARTS:")
print(smarts)


