from rdkit import Chem
import math
import xml.etree.ElementTree as ET
from wu_groups import WU_GROUPS
from overlaps import BOND_OVERLAPS
from wu_patterns import WU_PATTERNS, A_PATTERNS


# ============================================================
# 1. CALCULATE GROUP VOLUME
# ============================================================

def calculate_group_volume(group_counts):
    total_volume = 0.0
    uncertainty_squared = 0.0

    for group_id, count in group_counts.items():

        if group_id not in WU_GROUPS:
            raise ValueError(f"Unknown group: {group_id}")

        group = WU_GROUPS[group_id]

        total_volume += count * group["volume"]
        uncertainty_squared += (count * group["sigma"]) ** 2

    total_sigma = math.sqrt(uncertainty_squared)

    return total_volume, total_sigma


# ============================================================
# 2. CALCULATE BOND OVERLAP VOLUME
# ============================================================

def calculate_overlap_volume(overlap_counts):
    total_overlap = 0.0

    for overlap_id, count in overlap_counts.items():

        if overlap_id not in BOND_OVERLAPS:
            raise ValueError(
                f"Unknown overlap type: {overlap_id}"
            )

        overlap = BOND_OVERLAPS[overlap_id]["overlap_volume"]

        total_overlap += count * overlap

    return total_overlap


# ============================================================
# 3. CALCULATE TOTAL VAN DER WAALS VOLUME
# ============================================================

def calculate_vdw_volume(group_counts, overlap_counts):

    group_volume, group_sigma = calculate_group_volume(
        group_counts
    )

    overlap_volume = calculate_overlap_volume(
        overlap_counts
    )

    total_vdw_volume = group_volume - overlap_volume

    return total_vdw_volume, group_sigma


# ============================================================
# 4. GET ACTUAL ATOMS BELONGING TO A WU GROUP
# ============================================================

def get_group_atoms(pattern, match):
    """
    Return atoms that actually belong to the Wu group.

    Wildcard atoms (*) are connection/context atoms
    and are excluded from the actual group.
    """

    connection_positions = []

    for atom in pattern.GetAtoms():

        # Exclude wildcard/context atoms
        if atom.GetAtomicNum() == 0:
            connection_positions.append(atom.GetIdx())

        # Also exclude explicitly mapped context atoms >= 100
        elif atom.GetAtomMapNum() >= 100:
            connection_positions.append(atom.GetIdx())

    group_atoms = [
        atom_idx
        for i, atom_idx in enumerate(match)
        if i not in connection_positions
    ]

    return group_atoms


def get_pattern_group_size(pattern):
    """
    Count only the atoms that actually belong to the Wu group.
    Context atoms (:100, :101, etc.) are not counted.
    """

    count = 0

    for atom in pattern.GetAtoms():
        if atom.GetAtomicNum() != 0 and atom.GetAtomMapNum() < 100:
            count += 1

    return count


def get_pattern_context_size(pattern):
    """
    Count atoms used only to describe the environment
    around the actual Wu group.
    """

    count = 0

    for atom in pattern.GetAtoms():
        if atom.GetAtomicNum() == 0 or atom.GetAtomMapNum() >= 100:
            count += 1

    return count

# ============================================================
# 5. AUTOMATIC P-GROUP ASSIGNMENT
# ============================================================


def assign_wu_groups(mol, priority):
    """
    Identify Wu P groups in an RDKit molecule.

    Groups earlier in 'priority' are assigned first.

    Once an atom belongs to a P group, another P group cannot
    claim that same atom.
    """

    used_atoms = set()
    group_counts = {}
    group_instances = []

    for group_name in priority:

        if group_name not in WU_PATTERNS:
            continue

        pattern = WU_PATTERNS[group_name]

        if pattern is None:
            continue

        matches = mol.GetSubstructMatches(pattern)

        for match in matches:

            group_atoms = get_group_atoms(
                pattern,
                match
            )

            overlap = set(group_atoms) & used_atoms

            if overlap:
                continue

            # Accept group
            group_counts[group_name] = (
                group_counts.get(group_name, 0) + 1

            )
            # Remember which atoms belong to this particular group
            group_instances.append(
                (group_name, set(group_atoms))
            )

            # Mark atoms as used
            used_atoms.update(group_atoms)

    return group_counts, used_atoms, group_instances


# ============================================================
# 6. AUTOMATIC A-GROUP ASSIGNMENT
# ============================================================

def assign_a_groups(mol, used_atoms):
    """
    Identify Wu A groups.

    A atoms already contained inside a P group are NOT counted
    again.

    Example:
        The six F atoms contained inside P9 are not counted
        again as A6.
    """

    a_counts = {}
    a_instances = []

    for group_name, pattern in A_PATTERNS.items():

        if pattern is None:
            continue

        matches = mol.GetSubstructMatches(pattern)

        count = 0

        for match in matches:

            a_atoms = set(match)

            # Already contained inside a P group
            if a_atoms & used_atoms:
                continue

            count += 1

            a_instances.append(
                (group_name, set(a_atoms))
            )

        if count > 0:
            a_counts[group_name] = count

    return a_counts, a_instances

# ============================================================
# 7. CLASSIFY WU BOND OVERLAP
# ============================================================


def classify_bond_overlap(atom1, atom2, bond):
    """
    Classify a bond according to the Wu et al. overlap table.

    Returns:
        "C1", "C2", ... "C25"
        or None if the bond type is not recognized.
    """

    s1 = atom1.GetSymbol()
    s2 = atom2.GetSymbol()

    aromatic1 = atom1.GetIsAromatic()
    aromatic2 = atom2.GetIsAromatic()

    bond_type = bond.GetBondType()

    # C-H
    if {s1, s2} == {"C", "H"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C2"       # Car-H
        else:
            return "C1"       # C-H

    # C-C
    if s1 == "C" and s2 == "C":

        # aromatic-aromatic
        if aromatic1 and aromatic2:
            return "C5"       # Car-Car

        # aromatic-aliphatic
        if aromatic1 != aromatic2:
            return "C4"       # C-Car

        # aliphatic C=C
        if str(bond_type) == "DOUBLE":
            return "C6"

        # aliphatic C-C
        return "C3"

    # C-O
    if {s1, s2} == {"C", "O"}:
        carbon = atom1 if s1 == "C" else atom2

        if str(bond_type) == "DOUBLE":
            return "C9"       # C=O

        if carbon.GetIsAromatic():
            return "C8"       # Car-O

        return "C7"           # C-O

    # O-H
    if {s1, s2} == {"O", "H"}:
        return "C10"

    # C-N
    if {s1, s2} == {"C", "N"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C12"      # Car-N

        return "C11"          # C-N

    # N-H
    if {s1, s2} == {"N", "H"}:
        return "C13"

    # C-S
    if {s1, s2} == {"C", "S"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C15"      # Car-S

        return "C14"          # C-S

    # S-H
    if {s1, s2} == {"S", "H"}:
        return "C16"

    # C-F
    if {s1, s2} == {"C", "F"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C18"      # Car-F

        return "C17"          # C-F

    # C-Cl
    if {s1, s2} == {"C", "Cl"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C20"      # Car-Cl

        return "C19"          # C-Cl

    # C-Br
    if {s1, s2} == {"C", "Br"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C22"      # Car-Br

        return "C21"          # C-Br

    # C-Si
    if {s1, s2} == {"C", "Si"}:
        carbon = atom1 if s1 == "C" else atom2

        if carbon.GetIsAromatic():
            return "C24"      # Car-Si

        return "C23"          # C-Si

    # Si-O
    if {s1, s2} == {"Si", "O"}:
        return "C25"

    return None


# ============================================================
# 8. FIND OVERLAPS BETWEEN WU GROUPS
# ============================================================

def find_group_overlaps(mol, p_instances, a_instances):
    """
    Find bonds connecting different Wu group instances.

    Returns:
        overlap_counts, e.g.
        {"C3": 2, "C7": 1, "C17": 4}
    """

    all_instances = p_instances + a_instances

    # atom index -> instance number
    atom_to_instance = {}

    for instance_id, (group_name, atoms) in enumerate(all_instances):
        for atom_idx in atoms:
            atom_to_instance[atom_idx] = instance_id

    overlap_counts = {}

    for bond in mol.GetBonds():

        idx1 = bond.GetBeginAtomIdx()
        idx2 = bond.GetEndAtomIdx()

        # Ignore bonds where one/both atoms are not assigned
        # to a Wu group (for example * connection atoms)
        if idx1 not in atom_to_instance:
            continue

        if idx2 not in atom_to_instance:
            continue

        instance1 = atom_to_instance[idx1]
        instance2 = atom_to_instance[idx2]

        # Both atoms belong to the SAME Wu group:
        # internal bond -> no overlap subtraction
        if instance1 == instance2:
            continue

        atom1 = mol.GetAtomWithIdx(idx1)
        atom2 = mol.GetAtomWithIdx(idx2)

        overlap_id = classify_bond_overlap(
            atom1,
            atom2,
            bond
        )

        if overlap_id is None:
            continue

        overlap_counts[overlap_id] = (
            overlap_counts.get(overlap_id, 0) + 1
        )

    return overlap_counts

# ============================================================
# POLYMER CONNECTION SITES
# ============================================================


def detect_connection_sites(molecule):
    """
    Find polymer connection points represented by *.
    """

    connection_sites = []

    for atom in molecule.GetAtoms():

        # * atoms have atomic number 0
        if atom.GetAtomicNum() != 0:
            continue

        neighbors = atom.GetNeighbors()

        if len(neighbors) != 1:
            continue

        neighbor = neighbors[0]

        connection_sites.append({
            "star_index": atom.GetIdx(),
            "atom_index": neighbor.GetIdx(),
            "symbol": neighbor.GetSymbol(),
            "aromatic": neighbor.GetIsAromatic()
        })

    return connection_sites


def classify_connection(site1, site2, bond_type="SINGLE"):
    """
    Classify a bond using the Wu et al. overlap IDs C1-C25.
    """

    symbol1 = site1["symbol"]
    symbol2 = site2["symbol"]

    aromatic1 = site1["aromatic"]
    aromatic2 = site2["aromatic"]

    # Aromatic carbon is represented as Car
    type1 = "Car" if symbol1 == "C" and aromatic1 else symbol1
    type2 = "Car" if symbol2 == "C" and aromatic2 else symbol2

    # ==========================================
    # DOUBLE BONDS
    # ==========================================

    if bond_type == "DOUBLE":

        # C=C
        if type1 == "C" and type2 == "C":
            return "C6"

        # C=O
        if {type1, type2} == {"C", "O"}:
            return "C9"

    # ==========================================
    # SINGLE BONDS
    # ==========================================

    bond_map = {

        # Carbon / hydrogen
        frozenset(["C", "H"]): "C1",
        frozenset(["Car", "H"]): "C2",

        # Carbon / carbon
        frozenset(["C", "C"]): "C3",
        frozenset(["C", "Car"]): "C4",
        frozenset(["Car", "Car"]): "C5",

        # Oxygen
        frozenset(["C", "O"]): "C7",
        frozenset(["Car", "O"]): "C8",
        frozenset(["O", "H"]): "C10",

        # Nitrogen
        frozenset(["C", "N"]): "C11",
        frozenset(["Car", "N"]): "C12",
        frozenset(["N", "H"]): "C13",

        # Sulfur
        frozenset(["C", "S"]): "C14",
        frozenset(["Car", "S"]): "C15",
        frozenset(["S", "H"]): "C16",

        # Fluorine
        frozenset(["C", "F"]): "C17",
        frozenset(["Car", "F"]): "C18",

        # Chlorine
        frozenset(["C", "Cl"]): "C19",
        frozenset(["Car", "Cl"]): "C20",

        # Bromine
        frozenset(["C", "Br"]): "C21",
        frozenset(["Car", "Br"]): "C22",

        # Silicon
        frozenset(["C", "Si"]): "C23",
        frozenset(["Car", "Si"]): "C24",
        frozenset(["Si", "O"]): "C25",
    }

    connection_key = frozenset([type1, type2])

    return bond_map.get(connection_key)


def detect_internal_overlaps(molecule):

    overlap_counts = {}

    for bond in molecule.GetBonds():

        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()

        # Ignore bonds involving *
        if atom1.GetAtomicNum() == 0 or atom2.GetAtomicNum() == 0:
            continue

        site1 = {
            "symbol": atom1.GetSymbol(),
            "aromatic": atom1.GetIsAromatic()
        }

        site2 = {
            "symbol": atom2.GetSymbol(),
            "aromatic": atom2.GetIsAromatic()
        }

        bond_type = str(bond.GetBondType())

        overlap_id = classify_connection(
            site1,
            site2,
            bond_type
        )

        if overlap_id is not None:
            overlap_counts[overlap_id] = (
                overlap_counts.get(overlap_id, 0) + 1
            )

    return overlap_counts


def calculate_overlap_volume(overlap_counts):
    """
    Calculate total overlap volume from C1-C25 counts.
    """

    total_overlap = 0.0

    for overlap_id, count in overlap_counts.items():

        overlap_volume = BOND_OVERLAPS[
            overlap_id
        ]["overlap_volume"]

        total_overlap += count * overlap_volume

    return total_overlap


def close_polymer_ring(mol):
    """
    Remove the two polymer * atoms and connect
    their neighboring real atoms directly.

    *-R-*  ->  closed polymer ring
    """

    rw = Chem.RWMol(mol)

    # Find the two * atoms
    stars = [
        atom.GetIdx()
        for atom in rw.GetAtoms()
        if atom.GetAtomicNum() == 0
    ]

    if len(stars) != 2:
        raise ValueError(
            "Polymer must contain exactly two * connection atoms."
        )

    star1, star2 = stars

    # Find the real atom attached to each *
    neighbors1 = [
        n.GetIdx()
        for n in rw.GetAtomWithIdx(star1).GetNeighbors()
    ]

    neighbors2 = [
        n.GetIdx()
        for n in rw.GetAtomWithIdx(star2).GetNeighbors()
    ]

    if len(neighbors1) != 1 or len(neighbors2) != 1:
        raise ValueError(
            "Each * must have exactly one neighboring atom."
        )

    end1 = neighbors1[0]
    end2 = neighbors2[0]

    print("Connecting polymer atoms:", end1, "<--->", end2)

    # Connect the two real polymer ends
    rw.AddBond(
        end1,
        end2,
        Chem.BondType.SINGLE
    )

    # Remove * atoms, highest index first
    for idx in sorted(stars, reverse=True):
        rw.RemoveAtom(idx)

    closed_mol = rw.GetMol()

    # Recalculate the molecule
    Chem.SanitizeMol(closed_mol)

    return closed_mol


def get_periodic_connections(sequence):
    """
    Determine connections in a periodic copolymer sequence.

    Example:
        ["A", "B", "B", "B"]

    gives:
        A-B
        B-B
        B-B
        B-A
    """

    connections = []

    for i in range(len(sequence)):
        current_unit = sequence[i]
        next_unit = sequence[(i + 1) % len(sequence)]

        connections.append((current_unit, next_unit))

    return connections


def count_periodic_connections(sequence):
    connections = get_periodic_connections(sequence)

    counts = {}

    for unit1, unit2 in connections:

        # A-B and B-A are the same connection type
        connection = tuple(sorted((unit1, unit2)))

        counts[connection] = counts.get(connection, 0) + 1

    return counts


def connect_polymer_units(unit_smiles_list):
    """
    Connect polymer units in the specified order.

    Each unit must contain exactly two [*] atoms.

    Example:
        [A_smiles, B_smiles, B_smiles, B_smiles]

    produces:
        A-B-B-B

    The two outer [*] atoms are kept so the resulting
    super-repeat can later be closed periodically.
    """

    if len(unit_smiles_list) == 0:
        raise ValueError("No polymer units provided.")

    # Start with first unit
    combined = Chem.MolFromSmiles(unit_smiles_list[0])

    if combined is None:
        raise ValueError("Invalid first polymer unit SMILES.")

    for next_smiles in unit_smiles_list[1:]:

        next_mol = Chem.MolFromSmiles(next_smiles)

        if next_mol is None:
            raise ValueError(
                f"Invalid polymer unit SMILES: {next_smiles}"
            )

        # Find * atoms in current structure
        stars1 = [
            atom.GetIdx()
            for atom in combined.GetAtoms()
            if atom.GetAtomicNum() == 0
        ]

        # Find * atoms in next unit
        stars2 = [
            atom.GetIdx()
            for atom in next_mol.GetAtoms()
            if atom.GetAtomicNum() == 0
        ]

        if len(stars1) != 2 or len(stars2) != 2:
            raise ValueError(
                "Each polymer unit must contain exactly two [*] atoms."
            )

        # For our A/B orientation:
        # right side of current unit = O-[*]
        # left side of next unit = [*]-Car

        def neighbor_of_star(mol, star_idx):
            neighbors = list(
                mol.GetAtomWithIdx(star_idx).GetNeighbors()
            )

            if len(neighbors) != 1:
                raise ValueError(
                    "Each [*] must have exactly one neighbor."
                )

            return neighbors[0]

        # Determine which star is attached to O
        right_star = None

        for s in stars1:
            neighbor = neighbor_of_star(combined, s)

            if neighbor.GetSymbol() == "O":
                right_star = s
                break

        # Determine which star is attached to aromatic C
        left_star = None

        for s in stars2:
            neighbor = neighbor_of_star(next_mol, s)

            if (
                neighbor.GetSymbol() == "C"
                and neighbor.GetIsAromatic()
            ):
                left_star = s
                break

        if right_star is None:
            raise ValueError(
                "Could not find O-[*] endpoint."
            )

        if left_star is None:
            raise ValueError(
                "Could not find [*]-aromatic C endpoint."
            )

        # Combine both molecules
        combo = Chem.CombineMols(combined, next_mol)
        rw = Chem.RWMol(combo)

        offset = combined.GetNumAtoms()

        right_star_combo = right_star
        left_star_combo = left_star + offset

        right_neighbor = (
            rw.GetAtomWithIdx(right_star_combo)
            .GetNeighbors()[0]
            .GetIdx()
        )

        left_neighbor = (
            rw.GetAtomWithIdx(left_star_combo)
            .GetNeighbors()[0]
            .GetIdx()
        )

        # Add the real polymer bond: O-Car
        rw.AddBond(
            right_neighbor,
            left_neighbor,
            Chem.BondType.SINGLE
        )

        # Remove the two stars.
        # Remove higher index first so indices remain valid.
        for idx in sorted(
            [right_star_combo, left_star_combo],
            reverse=True
        ):
            rw.RemoveAtom(idx)

        combined = rw.GetMol()
        Chem.SanitizeMol(combined)

    return combined


def read_cdxml_composition(cdxml_file):
    """
    Read numerical composition labels from a ChemDraw CDXML file.

    Example:
        0.25 and 0.75

    returns:
        [0.25, 0.75]
    """

    tree = ET.parse(cdxml_file)
    root = tree.getroot()

    fractions = []

    # Search all text elements in the CDXML
    for element in root.iter():

        text = "".join(element.itertext()).strip()

        try:
            value = float(text)

            # Composition must be between 0 and 1
            if 0.0 <= value <= 1.0:
                fractions.append(value)

        except ValueError:
            continue

    # Remove duplicates while preserving order
    fractions = list(dict.fromkeys(fractions))

    return fractions


def read_cdxml_polymer_groups(cdxml_file):
    """
    Inspect ChemDraw bracketed groups and numerical composition labels.
    For now this is a diagnostic function.
    """

    tree = ET.parse(cdxml_file)
    root = tree.getroot()

    print("\n--- CDXML POLYMER GROUPS ---")

    # Find bracketed groups
    bracket_groups = []

    for element in root.iter():
        tag = element.tag.split("}")[-1].lower()

        if tag == "bracketedgroup":
            bracket_groups.append(element)

    print("Number of bracketed groups:", len(bracket_groups))

    for i, group in enumerate(bracket_groups, start=1):
        print(f"\nBracket group {i}:")
        print("ID:", group.get("id"))
        print("BracketedObjectIDs:", group.get("BracketedObjectIDs"))
        print("Attributes:", group.attrib)

    # Find numeric text labels
    labels = []

    for element in root.iter():
        tag = element.tag.split("}")[-1].lower()

        if tag == "t":
            text = "".join(element.itertext()).strip()

            try:
                value = float(text)

                if 0 <= value <= 1:
                    labels.append({
                        "value": value,
                        "position": element.get("p"),
                        "id": element.get("id")
                    })

            except ValueError:
                pass

    print("\nComposition labels:")

    for label in labels:
        print(label)

    # Calculate center of each bracketed group
    print("\nBracket centers:")

    for i, group in enumerate(bracket_groups, start=1):

        center = get_cdxml_group_center(root, group)

        print(
            f"Group {i}:",
            "ID =", group.get("id"),
            "center =", center,
            "objects =", len(
                group.get("BracketedObjectIDs", "").split()
            )
        )

    return bracket_groups, labels


def get_cdxml_group_center(root, group):
    """
    Calculate the average x,y position of all atoms/nodes
    belonging to a ChemDraw bracketed group.
    """

    object_ids = group.get("BracketedObjectIDs", "").split()

    positions = []

    for element in root.iter():

        element_id = element.get("id")

        if element_id not in object_ids:
            continue

        position = element.get("p")

        if position is None:
            continue

        try:
            x, y = map(float, position.split())
            positions.append((x, y))

        except ValueError:
            continue

    if not positions:
        return None

    center_x = sum(x for x, y in positions) / len(positions)
    center_y = sum(y for x, y in positions) / len(positions)

    return center_x, center_y
