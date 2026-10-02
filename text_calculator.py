from calculator import calculate_vdw_volume

group_counts = {
    "P3": 2,
    "P6": 1,
}

overlap_counts = {
    "C8": 2,
}

vw, sigma = calculate_vdw_volume(
    group_counts,
    overlap_counts
)

print(f"Van der Waals Volume = {vw:.3f} cm³/mol")
print(f"Uncertainty = ±{sigma:.3f} cm³/mol")