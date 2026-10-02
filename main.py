from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from overlaps import BOND_OVERLAPS
from wu_patterns import WU_PATTERNS
from calculator import (
    detect_connection_sites,
    classify_connection,
    detect_internal_overlaps,
    calculate_overlap_volume,
    assign_wu_groups,
    assign_a_groups,
    calculate_group_volume,
    get_pattern_group_size,
    get_pattern_context_size,
    close_polymer_ring,
    get_periodic_connections,
    count_periodic_connections,
    connect_polymer_units,
    read_cdxml_composition,
)


FUNCTIONAL_GROUPS = {
    "Hydroxyl": "[OX2H]",
    "Carbonyl": "[CX3]=[OX1]",
    "Ether": "[OD2]([#6])[#6]",
    "Amine": "[NX3;H2,H1]",
    "Fluorine": "[F]",
    "Chlorine": "[Cl]",
    "Bromine": "[Br]"
}



def detect_functional_groups(molecule):
    print("\nDetected functional groups:")

    found = False

    for name, smarts in FUNCTIONAL_GROUPS.items():
        pattern = Chem.MolFromSmarts(smarts)
        matches = molecule.GetSubstructMatches(pattern)

        if matches:
            found = True
            print(f"{name}: {len(matches)}")

    if not found:
        print("None")


smiles = input("Enter a SMILES structure: ")

molecule = Chem.MolFromSmiles(smiles)

# Closed version used only for Wu group assignment
wu_molecule = close_polymer_ring(molecule)

print(
    "Closed polymer SMILES:",
    Chem.MolToSmiles(wu_molecule)
)

if molecule is None:
    print("Invalid structure")

else:
    formula = rdMolDescriptors.CalcMolFormula(wu_molecule)
    molecular_weight = Descriptors.MolWt(wu_molecule)

    detect_functional_groups(molecule)

    # Detect internal bond overlaps
    internal_overlaps = detect_internal_overlaps(molecule)

    print("\nInternal bond overlaps:")
    print(internal_overlaps)

    internal_overlap_volume = calculate_overlap_volume(
        internal_overlaps
    )

    print(
        "Internal overlap volume:",
        internal_overlap_volume,
        "cm^3/mol"
    )

    connection_sites = detect_connection_sites(molecule)

    print("\nPolymer connection sites:")

    for site in connection_sites:
        print(
            f"* atom {site['star_index']} -> "
            f"{site['symbol']} atom {site['atom_index']} "
            f"(aromatic = {site['aromatic']})"
        )

    print(f"Molecular formula: {formula}")
    print(f"Molecular weight: {molecular_weight:.2f} g/mol")

    if len(connection_sites) == 2:

        connection_type = classify_connection(
            connection_sites[0],
            connection_sites[1]
        )

    print("\nPolymer connection overlap type:")
    print(connection_type)

    if connection_type is not None:

        connection_overlap = BOND_OVERLAPS[
            connection_type
        ]["overlap_volume"]

        print(
            "Polymer connection overlap volume:",
            connection_overlap,
            "cm^3/mol"
        )
        total_overlap_volume = (
            internal_overlap_volume
            + connection_overlap
        )

        print(
            "\nTotal overlap volume:",
            total_overlap_volume,
            "cm^3/mol"
        )
# ============================================================
# WU GROUP ASSIGNMENT
# ============================================================

print("\n--- WU GROUP ASSIGNMENT ---")

priority = sorted(
    WU_PATTERNS.keys(),
    key=lambda name: (
        get_pattern_group_size(WU_PATTERNS[name]),
        get_pattern_context_size(WU_PATTERNS[name])
    ),
    reverse=True
)

p_groups, used_atoms, p_instances = assign_wu_groups(
    wu_molecule,
    priority
)

a_groups, a_instances = assign_a_groups(
    wu_molecule,
    used_atoms
)


print("P groups:", p_groups)
print("A groups:", a_groups)
print("Used atoms:", used_atoms)


# Combine P and A groups
all_groups = {}

for group, count in p_groups.items():
    all_groups[group] = all_groups.get(group, 0) + count

for group, count in a_groups.items():
    all_groups[group] = all_groups.get(group, 0) + count

print("\nAll Wu groups:", all_groups)

group_volume, group_sigma = calculate_group_volume(
    all_groups
)

print("\n--- GROUP VOLUME ---")
print("Total group volume =", group_volume, "cm^3/mol")
print("Group uncertainty =", group_sigma, "cm^3/mol")

# ============================================================
# VAN DER WAALS VOLUME
# ============================================================

vdw_volume = group_volume - total_overlap_volume

print("\n--- VAN DER WAALS VOLUME ---")
print("Group volume =", group_volume, "cm^3/mol")
print("Total overlap volume =", total_overlap_volume, "cm^3/mol")
print("Vw =", vdw_volume, "cm^3/mol")

# ============================================================
# FRACTIONAL FREE VOLUME
# ============================================================

density = float(
    input("\nEnter polymer density (g/cm^3): ")
)

ffv = 1 - 1.3 * (density / molecular_weight) * vdw_volume

print("\n--- FRACTIONAL FREE VOLUME ---")
print("Density =", density, "g/cm^3")
print("MW =", molecular_weight, "g/mol")
print("Vw =", vdw_volume, "cm^3/mol")
print("FFV =", ffv)
