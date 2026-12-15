from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from overlaps import BOND_OVERLAPS
from wu_patterns import WU_PATTERNS
from calculator import (
    detect_connection_sites,
    classify_connection,
    calculate_overlap_volume,
    assign_wu_groups,
    assign_a_groups,
    calculate_group_volume,
    get_pattern_group_size,
    get_pattern_context_size,
    find_group_overlaps,
)

FUNCTIONAL_GROUPS = {
    "Hydroxyl": "[OX2H]",
    "Carbonyl": "[CX3]=[OX1]",
    "Ether": "[OD2]([#6])[#6]",
    "Amine": "[NX3;H2,H1]",
    "Fluorine": "[F]",
    "Chlorine": "[Cl]",
    "Bromine": "[Br]",
}


def detect_functional_groups(molecule):
    print("\nDetected functional groups:")
    found = False
    for name, smarts in FUNCTIONAL_GROUPS.items():
        matches = molecule.GetSubstructMatches(Chem.MolFromSmarts(smarts))
        if matches:
            found = True
            print(f"{name}: {len(matches)}")
    if not found:
        print("None")


USE_S20_FOR_TETRAVALENT_RINGS = True


def analyze_unit(smiles):
    """Wu group-contribution Vw for ONE repeat unit written as [*]...[*].

    Groups are matched on the star-capped unit (no ring closing), and only
    bonds BETWEEN groups are subtracted as overlap, plus one polymer
    connection bond per repeat unit.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")

    sites = detect_connection_sites(mol)
    if len(sites) != 2:
        raise ValueError(f"Need exactly two [*] atoms, found {len(sites)}")

    names = [n for n, p in WU_PATTERNS.items() if p is not None]
    priority = sorted(
        names,
        key=lambda n: (get_pattern_group_size(WU_PATTERNS[n]),
                       get_pattern_context_size(WU_PATTERNS[n])),
        reverse=True,
    )

    p_groups, used_atoms, p_instances = assign_wu_groups(mol, priority)
    a_groups, a_instances = assign_a_groups(mol, used_atoms)

    # every real (non-*) atom must belong to a P or A group
    covered = set(used_atoms)
    for _, atoms in a_instances:
        covered |= atoms
    missing = [a.GetIdx() for a in mol.GetAtoms()
               if a.GetAtomicNum() != 0 and a.GetIdx() not in covered]
    if missing:
        desc = [f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}" for i in missing]
        raise ValueError(
            "These atoms are not covered by any Wu group: "
            + ", ".join(desc)
            + "  (a pattern is missing or does not match)"
        )

    # Wu et al.: a benzene ring that carries 4 attachments is the hexavalent
    # core S20, and each of its aromatic H is a separate P40 group joined by a
    # Car-H overlap (C2).  (Within ~0.1 cm3/mol of the single tetravalent P11.)
    h_atoms = []
    if USE_S20_FOR_TETRAVALENT_RINGS:
        new_inst = []
        for gname, gatoms in p_instances:
            if gname == "P11":
                p_groups["P11"] -= 1
                if p_groups["P11"] == 0:
                    del p_groups["P11"]
                p_groups["S20"] = p_groups.get("S20", 0) + 1
                gname = "S20"
                for idx in sorted(gatoms):
                    at = mol.GetAtomWithIdx(idx)
                    if at.GetIsAromatic() and at.GetTotalNumHs() > 0:
                        h_atoms.append(idx)
            new_inst.append((gname, gatoms))
        p_instances = new_inst

    groups = dict(p_groups)
    for g, c in a_groups.items():
        groups[g] = groups.get(g, 0) + c
    if h_atoms:
        groups["P40"] = len(h_atoms)
    group_volume, group_sigma = calculate_group_volume(groups)

    # overlaps between different groups inside the unit
    inter_group = find_group_overlaps(mol, p_instances, a_instances)
    if h_atoms:
        inter_group["C2"] = inter_group.get("C2", 0) + len(h_atoms)
    inter_group_volume = calculate_overlap_volume(inter_group)

    # the bond that links this unit to the next one
    conn_id = classify_connection(sites[0], sites[1])
    if conn_id is None:
        raise ValueError("Polymer connection bond type not in the overlap table")
    conn_volume = BOND_OVERLAPS[conn_id]["overlap_volume"]

    return {
        "mol": mol,
        "instances": list(p_instances) + list(a_instances),
        "h_atoms": h_atoms,
        "groups": groups,
        "group_volume": group_volume,
        "group_sigma": group_sigma,
        "inter_group_overlaps": inter_group,
        "inter_group_volume": inter_group_volume,
        "connection_id": conn_id,
        "connection_volume": conn_volume,
        "vdw_volume": group_volume - inter_group_volume - conn_volume,
        "molecular_weight": Descriptors.MolWt(mol),  # * has mass 0, implicit H included
        "formula": rdMolDescriptors.CalcMolFormula(mol),
    }


if __name__ == "__main__":
    smiles = input("Enter a repeat-unit SMILES with two [*]: ")
    try:
        r = analyze_unit(smiles)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")

    detect_functional_groups(r["mol"])
    print("\nFormula (with * as 0-mass):", r["formula"])
    print(f"Repeat-unit MW: {r['molecular_weight']:.3f} g/mol")
    print("\nWu groups:", r["groups"])
    print(f"Group volume: {r['group_volume']:.3f} +/- {r['group_sigma']:.3f} cm^3/mol")
    print("Overlaps between groups:", r["inter_group_overlaps"],
          f"= {r['inter_group_volume']:.3f} cm^3/mol")
    print(f"Polymer connection {r['connection_id']}: {r['connection_volume']:.3f} cm^3/mol")
    print(f"Vw = {r['vdw_volume']:.3f} cm^3/mol")

    density = float(input("\nEnter polymer density (g/cm^3): "))
    ffv = 1 - 1.3 * density * r["vdw_volume"] / r["molecular_weight"]
    print(f"FFV = {ffv:.4f}")
