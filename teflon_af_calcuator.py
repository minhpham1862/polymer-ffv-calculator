from rdkit import Chem
from rdkit.Chem import Descriptors

from calculator import (
    assign_wu_groups,
    assign_a_groups,
    calculate_group_volume,
    calculate_overlap_volume,
    find_group_overlaps,
)

# ==========================================
# TEFLON AF COMONOMERS
# ==========================================

# Cyclic comonomer
cyclic_unit = Chem.MolFromSmiles(
    "[*]C1(F)C(F)([*])OC(C(F)(F)F)(C(F)(F)F)O1"
)

# TFE comonomer: -CF2-CF2-
tfe_unit = Chem.MolFromSmiles(
    "[*]C(F)(F)C(F)(F)[*]"
)


print("Cyclic unit valid:", cyclic_unit is not None)
print("TFE unit valid:", tfe_unit is not None)

# ==========================================
# GROUP ASSIGNMENT
# ==========================================

# ----- Cyclic unit -----

cyclic_priority = ["P9", "P6", "P34"]

cyclic_p, cyclic_used, cyclic_instances = assign_wu_groups(
    cyclic_unit,
    cyclic_priority
)

cyclic_a, cyclic_a_instances = assign_a_groups(
    cyclic_unit,
    cyclic_used
)

print("\n--- CYCLIC UNIT ---")
print("P groups:", cyclic_p)
print("A groups:", cyclic_a)
print("P group instances:", cyclic_instances)

# ----- TFE unit -----

tfe_priority = ["P34"]

tfe_p, tfe_used, tfe_instances = assign_wu_groups(
    tfe_unit,
    tfe_priority
)

tfe_a, tfe_a_instances = assign_a_groups(
    tfe_unit,
    tfe_used
)

print("\n--- TFE UNIT ---")
print("P groups:", tfe_p)
print("A groups:", tfe_a)
print("P group instances:", tfe_instances)
print("A group instances:", cyclic_a_instances)
print("A group instances:", tfe_a_instances)

# ==========================================
# COPOLYMER COMPOSITION
# ==========================================

m = 0.65   # cyclic unit fraction
n = 0.35   # TFE unit fraction

# Check composition
if abs(m + n - 1.0) > 1e-8:
    raise ValueError("m + n must equal 1")


# ==========================================
# COMBINE GROUP COUNTS
# ==========================================

total_groups = {}

# Cyclic P groups
for group, count in cyclic_p.items():
    total_groups[group] = total_groups.get(group, 0) + m * count

# Cyclic A groups
for group, count in cyclic_a.items():
    total_groups[group] = total_groups.get(group, 0) + m * count

# TFE P groups
for group, count in tfe_p.items():
    total_groups[group] = total_groups.get(group, 0) + n * count

# TFE A groups
for group, count in tfe_a.items():
    total_groups[group] = total_groups.get(group, 0) + n * count


print("\n--- TEFLON AF TOTAL GROUPS ---")

for group, count in total_groups.items():
    print(group, "=", count)


# ==========================================
# CALCULATE GROUP VOLUME
# ==========================================

group_volume, group_sigma = calculate_group_volume(total_groups)

print("\n--- GROUP VOLUME ---")
print("Total group volume =", group_volume)
print("Group uncertainty =", group_sigma)


# ==========================================
# TEST BOND OVERLAPS
# ==========================================

cyclic_overlaps = find_group_overlaps(
    cyclic_unit,
    cyclic_instances,
    cyclic_a_instances
)

tfe_overlaps = find_group_overlaps(
    tfe_unit,
    tfe_instances,
    tfe_a_instances
)

print("\n--- CYCLIC UNIT OVERLAPS ---")
print(cyclic_overlaps)

print("\n--- TFE UNIT OVERLAPS ---")
print(tfe_overlaps)


# ==========================================
# INTERNAL OVERLAP VOLUMES
# ==========================================

cyclic_overlap_volume = calculate_overlap_volume(
    cyclic_overlaps
)

tfe_overlap_volume = calculate_overlap_volume(
    tfe_overlaps
)

print("\n--- INTERNAL OVERLAP VOLUMES ---")
print("Cyclic overlap volume =", cyclic_overlap_volume)
print("TFE overlap volume =", tfe_overlap_volume)

# Composition-weighted overlap
weighted_internal_overlap = (
    m * cyclic_overlap_volume
    + n * tfe_overlap_volume
)

print(
    "Weighted internal overlap =",
    weighted_internal_overlap
)


# Temporary Vw
vdw_internal_only = (
    group_volume
    - weighted_internal_overlap
)

print("\n--- VDW VOLUME: INTERNAL ONLY ---")
print("Vw =", vdw_internal_only)


# ==========================================
# POLYMER CONNECTION OVERLAP
# ==========================================

# Both comonomers connect through aliphatic carbon atoms.
# Therefore each inter-unit polymer connection is C-C = C3.

polymer_connection_overlaps = {
    "C3": 1.0
}

polymer_connection_volume = calculate_overlap_volume(
    polymer_connection_overlaps
)

print("\n--- POLYMER CONNECTION OVERLAP ---")
print(
    "Connection overlap volume =",
    polymer_connection_volume
)


# ==========================================
# TOTAL OVERLAP VOLUME
# ==========================================

total_overlap_volume = (
    weighted_internal_overlap
    + polymer_connection_volume
)

print("\n--- TOTAL OVERLAP ---")
print("Total overlap volume =", total_overlap_volume)


# ==========================================
# FINAL VDW VOLUME
# ==========================================

vdw_volume = (
    group_volume
    - total_overlap_volume
)

print("\n--- FINAL VDW VOLUME ---")
print("Vw =", vdw_volume)

# ==========================================
# MOLAR MASS
# ==========================================

def calculate_fragment_molar_mass(mol):
    """
    Calculate molar mass of the comonomer fragment.
    Dummy atoms (*) have atomic number 0 and are ignored.
    """

    mass = 0.0

    for atom in mol.GetAtoms():

        # Ignore * connection atoms
        if atom.GetAtomicNum() == 0:
            continue

        mass += atom.GetMass()

    return mass


cyclic_mw = calculate_fragment_molar_mass(cyclic_unit)
tfe_mw = calculate_fragment_molar_mass(tfe_unit)

average_mw = (
    m * cyclic_mw
    + n * tfe_mw
)

print("\n--- MOLAR MASS ---")
print("Cyclic MW =", cyclic_mw, "g/mol")
print("TFE MW =", tfe_mw, "g/mol")
print("Average MW =", average_mw, "g/mol")

# ==========================================
# FFV CALCULATION
# ==========================================

density = 2.00   # g/cm^3 (temporary test value)

ffv = 1 - 1.3 * (density / average_mw) * vdw_volume

print("\n--- FFV ---")
print("Density =", density, "g/cm^3")
print("MW =", average_mw, "g/mol")
print("Vw =", vdw_volume, "cm^3/mol")
print("FFV =", ffv)