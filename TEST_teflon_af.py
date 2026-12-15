from rdkit import Chem
from rdkit.Chem import Draw

from calculator import assign_wu_groups, assign_a_groups

def get_group_atoms(pattern, match):

    connection_positions = []

    for atom in pattern.GetAtoms():
        if atom.GetAtomMapNum() >= 100:
            connection_positions.append(atom.GetIdx())

    group_atoms = [
        atom_idx
        for i, atom_idx in enumerate(match)
        if i not in connection_positions
    ]

    return group_atoms


def assign_wu_groups(mol, priority):
    used_atoms = set()
    group_counts = {}

    for group_name in priority:

        pattern = WU_PATTERNS[group_name]

        if pattern is None:
            continue

        matches = mol.GetSubstructMatches(pattern)

        for match in matches:

            group_atoms = get_group_atoms(pattern, match)

            overlap = set(group_atoms) & used_atoms

            if overlap:
                continue

            group_counts[group_name] = group_counts.get(group_name, 0) + 1

            used_atoms.update(group_atoms)

    return group_counts, used_atoms

# ==========================================
# TEFLON AF TEST
# ==========================================

# Left cyclic repeat unit
mol = Chem.MolFromSmiles(
    "[*]C1(F)C(F)([*])OC(C(F)(F)F)(C(F)(F)F)O1"
)

print("Molecule valid:", mol is not None)

if mol is not None:
    print("SMILES:", Chem.MolToSmiles(mol))

    Draw.MolToFile(
        mol,
        "teflon_AF_left_test.png",
        size=(700, 500)
    )

    print("Saved: teflon_AF_left_test.png")


# ==========================================
# TEFLON AF - SECOND COMONOMER (n unit)
# ==========================================

mol_n = Chem.MolFromSmiles(
    "[*]C(F)(F)C(F)(F)[*]"
)

print("\nSecond unit valid:", mol_n is not None)

if mol_n is not None:
    print("Second unit SMILES:", Chem.MolToSmiles(mol_n))

    Draw.MolToFile(
        mol_n,
        "teflon_AF_second_unit.png",
        size=(700, 500)
    )

    print("Saved: teflon_AF_second_unit.png")

from wu_patterns import WU_PATTERNS, A_PATTERNS

print("\n--- SECOND UNIT GROUP TEST ---")

# =========================
# Test P34
# =========================

p34_pattern = WU_PATTERNS["P34"]
p34_matches = mol_n.GetSubstructMatches(p34_pattern)

print("P34 matches:", p34_matches)
print("Number of P34:", len(p34_matches))


# =========================
# Test A6
# =========================

a6_pattern = A_PATTERNS["A6"]
a6_matches = mol_n.GetSubstructMatches(a6_pattern)

print("A6 matches:", a6_matches)
print("Number of A6:", len(a6_matches))


print("\n--- FIRST CYCLIC UNIT: ALL GROUPS ---")

# Test all P groups
for group_name, pattern in WU_PATTERNS.items():

    if pattern is None:
        continue

    matches = mol.GetSubstructMatches(pattern)

    if matches:
        print(group_name)
        print("  Number:", len(matches))
        print("  Matches:", matches)


print("\n--- FIRST CYCLIC UNIT: A6 ---")

a6_matches = mol.GetSubstructMatches(A_PATTERNS["A6"])

print("A6 matches:", a6_matches)
print("Number of A6:", len(a6_matches))


print("\n--- CYCLIC UNIT: PRIORITY ASSIGNMENT ---")

priority = [
    "P9",
    "P10",
    "P6",
    "P34",
]

used_atoms = set()
accepted_groups = {}

for group_name in priority:

    pattern = WU_PATTERNS[group_name]
    matches = mol.GetSubstructMatches(pattern)

    for match in matches:

        group_atoms = get_group_atoms(pattern, match)

        overlap = set(group_atoms) & used_atoms

        print(
            group_name,
            "group atoms =", group_atoms,
            "overlap =", overlap
        )

        if overlap:
            print("   SKIP")
            continue

        print("   ACCEPT")

        accepted_groups[group_name] = (
            accepted_groups.get(group_name, 0) + 1
        )

        used_atoms.update(group_atoms)


print("\nAccepted P groups:", accepted_groups)
print("Used atoms:", used_atoms)

print("\nA6 =", len(
    mol.GetSubstructMatches(A_PATTERNS["A6"])
))

print("\n--- TEST P6 ---")

p6_pattern = WU_PATTERNS["P6"]

p6_matches = mol.GetSubstructMatches(p6_pattern)

print("P6 matches:", p6_matches)
print("Number of P6:", len(p6_matches))

for match in p6_matches:
    print(
        "match =", match,
        "actual P6 atom =",
        get_group_atoms(p6_pattern, match)
    )



print("\n--- TEST P9 ---")

p9_pattern = WU_PATTERNS["P9"]

p9_matches = mol.GetSubstructMatches(p9_pattern)

print("P9 matches:", p9_matches)
print("Number of P9:", len(p9_matches))

for match in p9_matches:
    print(
        "match =", match,
        "actual P9 atoms =",
        get_group_atoms(p9_pattern, match)
    )

print("\n--- TEST P34 ---")

p34_pattern = WU_PATTERNS["P34"]

p34_matches = mol.GetSubstructMatches(p34_pattern)

print("P34 matches:", p34_matches)
print("Number of P34:", len(p34_matches))

for match in p34_matches:
    print(
        "match =", match,
        "actual P34 atoms =",
        get_group_atoms(p34_pattern, match)
    )


print("\n--- FINAL CYCLIC UNIT ASSIGNMENT ---")

priority = ["P9", "P6", "P34"]

group_counts, used_atoms = assign_wu_groups(mol, priority)

print("P groups:", group_counts)
print("Used atoms:", used_atoms)


print("\n--- A GROUP ASSIGNMENT ---")


a_counts = {}

for group_name, pattern in A_PATTERNS.items():

    matches = mol.GetSubstructMatches(pattern)

    count = 0

    for match in matches:

        a_atoms = set(match)

        # Only count A group if its atom is NOT
        # already contained in a P group
        if a_atoms & used_atoms:
            continue

        count += 1

    if count > 0:
        a_counts[group_name] = count

print("A groups:", a_counts)


print("\n==============================")
print("SECOND UNIT")
print("==============================")

priority_n = ["P34"]

p_counts_n, used_atoms_n = assign_wu_groups(
    mol_n,
    priority_n
)

print("P groups:", p_counts_n)
print("Used atoms:", used_atoms_n)


# A groups
a_counts_n = {}

for group_name, pattern in A_PATTERNS.items():

    matches = mol_n.GetSubstructMatches(pattern)

    count = 0

    for match in matches:

        a_atoms = set(match)

        if a_atoms & used_atoms_n:
            continue

        count += 1

    if count > 0:
        a_counts_n[group_name] = count

print("A groups:", a_counts_n)