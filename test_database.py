from wu_groups import WU_GROUPS

print("Total number of groups:", len(WU_GROUPS))

print()

print("P3 =", WU_GROUPS["P3"]["volume"])
print("S8 =", WU_GROUPS["S8"]["volume"])
print("L21 =", WU_GROUPS["L21"]["volume"])

from overlaps import BOND_OVERLAPS

print("Number of overlap types:", len(BOND_OVERLAPS))

print("C8 =", BOND_OVERLAPS["C8"])
print("C20 overlap =", BOND_OVERLAPS["C20"]["overlap_volume"])
print("C25 bond type =", BOND_OVERLAPS["C25"]["bond_type"])