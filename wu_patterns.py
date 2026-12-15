from rdkit import Chem

WU_PATTERNS = {
    "P1": Chem.MolFromSmarts("[*]-C([CH3])([CH3])-[*]"),
    "P2": Chem.MolFromSmarts("[*]-c1cc([CH3])c([*])c([CH3])c1"),
    "P3": Chem.MolFromSmarts("[*]-c1ccc([*])cc1"),
    "P4": Chem.MolFromSmarts("[*]-O-C(=O)-O-[*]"),
    "P5": Chem.MolFromSmarts("[*]-S(=O)(=O)-[*]"),
    "P6": Chem.MolFromSmarts("[*:100]-[O:1]-[*:101]"),
    # P7: chlorine attached to aromatic carbon
    "P7": Chem.MolFromSmarts("[c:100]-[Cl:1]"),
    "P8": Chem.MolFromSmarts("[*]-Br"),
    "P9": Chem.MolFromSmarts("[*:100]-[C:1](-[C:2](F)(F)F)(-[C:3](F)(F)F)-[*:101]"),
    "P10": Chem.MolFromSmarts("[*]-C(F)(F)F"),
    "P11": Chem.MolFromSmarts("[*]-c1c([*])c([*])cc([*])c1"),
    "P12": Chem.MolFromSmarts("[*:100]-[CH2:1]-[*:101]"),
    "P13": Chem.MolFromSmarts("[*]-c1ccc2cc([*])ccc2c1"),
    "P14": Chem.MolFromSmarts("[*]-[C:1](=[O:2])-[*]"),
    "P15": Chem.MolFromSmarts("[*]-c1cc([*])c([*])cc1"),
    "P16": Chem.MolFromSmarts("[*]-N1C(=O)c2cc3c(cc2C1=O)C(=O)N([*])C3=O"),
    "P17": Chem.MolFromSmarts("[*]-[CH3:1]"),
    "P18": Chem.MolFromSmarts("[*]-[C:1]([*])=[C:2]([*])-[*]"),
    # P9: chlorine attached to aliphatic carbon
    "P19": Chem.MolFromSmarts("[C:100]-[Cl:1]"),
    "P20": Chem.MolFromSmarts("[*]-[C:1](=[O:2])-[O:3]-[*]"),
    "P21": Chem.MolFromSmarts("[C&H3]-[C&H0]1(-[C&H2]-[C&H0]2(-[c&H0]3:[c&H0]-1:[c&H1]:[c&H0](:[c&H1]:[c&H1]:3)-[*:100])-[C&H2]-[C&H0](-[C&H3])(-[C&H3])-[c&H0]1:[c&H1]:[c&H1]:[c&H0](-[*:101]):[c&H1]:[c&H0]:1-2)-[C&H3]"),
    "P22": Chem.MolFromSmarts("O=C1N([*:100])C(=O)c2ccc([*:101])cc21"),
    "P23": Chem.MolFromSmarts("[*:100]-c1ccc2c(c1)C(=O)c1ccc([*:101])cc12"),
    "P24": Chem.MolFromSmarts("[*:100]C1([*:101])CC2CCC1C2"),
    "P25": Chem.MolFromSmarts("[*:100]-[C:1]1([*:101])CCCCC1"),
    "P26": Chem.MolFromSmarts("[*:100]-[S:1]-[*:101]"),
    "P27": Chem.MolFromSmarts("[*:100]-c1ccccc1"),
    "P28": Chem.MolFromSmarts("[*:100]-[O;H1:1]"),
    "P29": Chem.MolFromSmarts("[*:100]-[CH:1](-[*:101])-[*:102]"),
    "P30": Chem.MolFromSmarts("[*:100]-[C:1]([CH3:2])([CH3:3])[CH3:4]"),
    "P31": Chem.MolFromSmarts("O=C1O[C:1]([*:100])([*:101])c2ccccc21"),
    "P32": Chem.MolFromSmarts("[*:100]-[C:1]1([*:101])c2ccccc2-c2ccccc21"),
    "P33": Chem.MolFromSmarts("[*:100]-[C:1]1([*:101])c2ccccc2C(=O)c2ccccc21"),
    "P34": Chem.MolFromSmarts("[*:100]-[C:1](-[*:101])(-[*:102])-[*:103]"),
    "P35": Chem.MolFromSmarts("[*:100]-[c:1]1[c:2][c:3][c:4][c:5]([*:101])[c:6]1"),
    "P36": Chem.MolFromSmarts("[*:100]-[c:1]1[c:2][c:3]([*:101])[c:4][c:5]([*:102])[c:6]1"),
    "P37": Chem.MolFromSmarts("[*:100]c1ccc2c(c1)Cc1cc([*:101])ccc12"),
    "P38": Chem.MolFromSmarts("[*:100]-[C:1](=[O:2])-[NH:3]-[*:101]"),
    "P39": Chem.MolFromSmarts("[*:100]-[NH2:1]"),
    "P40": Chem.MolFromSmarts("[*:100]-[H:1]"),
    "P41": Chem.MolFromSmarts("[O&H0]=[C&H0]1-[c&H0]2:[c&H1]:[c&H1]:[c&H0](-[*:100]):[c&H1]:[c&H0]:2-[c&H0]2:[n&H0]:[c&H0]3:[c&H0](:[c&H1]:[c&H1]:[c&H0](-[*:101]):[c&H1]:3):[n&H0]:2-1"),
    # S GROUPS
    "S1": Chem.MolFromSmarts("[*:100]-[C:1]#[N:2]"),
    "S2": Chem.MolFromSmarts("[C&H3]-[C&H0]1(-[C&H3])-[C&H2]-[C&H0]2(-[C&H2]-[C&H0](-[C&H3])(-[C&H3])-[c:100]3:[c:101]-2:[c:102]:[c:103]:[c:104]:[c:105]:3)-[c:106]2:[c:107]-1:[c:108]:[c:109]:[c:110]:[c:111]:2"),
    "S20": Chem.MolFromSmarts("c1([*:100])c([*:101])c([*:102])c([*:103])c([*:104])c1[*:105]"),
    "S26": Chem.MolFromSmarts("[*:100]-[C&H0]1(-[C&H3])-[c&H0]2:[c&H0](:[c&H1]:[c&H1]:[c&H0](-[*:101]):[c&H1]:2)-[C&H0](-[C&H3])(-[C&H3])-[C&H2]-1"),
    # S26 drawn with 5(6) attachment in the paper: same group, 5-position twin
    "S26_5": Chem.MolFromSmarts("[*:100]-[C&H0]1(-[C&H3])-[C&H2]-[C&H0](-[C&H3])(-[C&H3])-[c&H0]2:[c&H1]:[c&H0](-[*:101]):[c&H1]:[c&H1]:[c&H0]:2-1"),
}

A_PATTERNS = {
    "A6": Chem.MolFromSmarts("[F]"),
}

# pattern name -> group name used for volumes
PATTERN_ALIASES = {
    "S26_5": "S26",
}


# ----------------------------------------------------------------------
# Monocyclic benzene groups: a ring atom without an attachment in the
# pattern must be a real C-H, otherwise e.g. P15 (3 attachments) would also
# match a ring that carries a 4th substituent such as Cl.
# ----------------------------------------------------------------------
def _require_ring_hydrogens(names=("P2", "P3", "P11", "P15", "P27", "P35", "P36")):
    for name in names:
        q = WU_PATTERNS.get(name)
        if q is None:
            continue
        rw = Chem.RWMol(q)
        for atom in q.GetAtoms():
            sm = atom.GetSmarts()
            if not (sm == "c" or (sm.startswith("[c:") and sm.endswith("]"))):
                continue
            if not all(n.GetSmarts().startswith(("c", "[c")) for n in atom.GetNeighbors()):
                continue                       # carries an attachment (star / methyl / ...)
            mapno = atom.GetAtomMapNum()
            new = Chem.AtomFromSmarts(f"[cH:{mapno}]" if mapno else "[cH]")
            rw.ReplaceAtom(atom.GetIdx(), new)
        WU_PATTERNS[name] = rw.GetMol()


# Same group, other substitution patterns: the paper only counts the NUMBER of
# attachments on a benzene ring (P3 ~ P35, P15 ~ P36), not their positions.
WU_PATTERNS["P11_p"] = Chem.MolFromSmarts("[*]-c1c([*])[cH]c([*])c([*])[cH]1")   # 1,2,4,5
WU_PATTERNS["P11_o"] = Chem.MolFromSmarts("[*]-c1c([*])c([*])c([*])[cH][cH]1")   # 1,2,3,4
WU_PATTERNS["P15_v"] = Chem.MolFromSmarts("[*]-c1c([*])c([*])[cH][cH][cH]1")     # 1,2,3
PATTERN_ALIASES.update({"P11_p": "P11", "P11_o": "P11", "P15_v": "P15"})

_require_ring_hydrogens(("P2", "P3", "P11", "P15", "P27", "P35", "P36"))
