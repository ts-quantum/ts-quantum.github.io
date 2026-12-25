import matplotlib.pyplot as plt
from gpaw import GPAW
import numpy as np

# Base name of the ground-state file (without extension)
name = 'zro2_c'  # enter base_name

# 1. Load the converged ground-state calculation
calc = GPAW(f'{name}_opt.gpw', txt=None)
ef = calc.get_fermi_level()

# 2. Compute the density of states (DOS) using GPAW's default energy grid
energies, dos_values = calc.get_dos(spin=0, width=0.1)

# 3. Shift energies relative to the Fermi level (EF = 0 eV)
energies = energies - ef

# 4. Initialize the Matplotlib figure
fig, ax = plt.subplots(figsize=(7, 5), dpi=150)

# Plot the DOS curve and shade the area underneath
ax.plot(energies, dos_values, color='#2ca02c', linewidth=2, label='Total DOS')
ax.fill_between(energies, 0, dos_values, color='#2ca02c', alpha=0.15)

# Add a vertical reference line at the Fermi level
ax.axvline(0.0, color='red', linestyle='--', linewidth=1.2, label='$E_F$')

# Extract the DOS value closest to the Fermi level (relevant for electronic conductivity)
idx_ef = np.abs(energies).argmin()
dos_at_ef = dos_values[idx_ef]

# Configure axis limits and labels
ax.set_xlim(-5.0, 5.0)  # Focus on the [-5, +5] eV window around EF
ax.set_ylim(0, max(dos_values) * 1.05)

ax.set_xlabel('Energy ($E - E_F$, eV)', fontsize=12)
ax.set_ylabel('Density of States (1/eV)', fontsize=12)
ax.set_title(f'Density of States - {name.replace("_", " ")}', fontsize=13, pad=15)

# Annotate the plot with the DOS value at the Fermi level
ax.text(0.2, max(dos_values) * 0.8, f'DOS at $E_F$: {dos_at_ef:.2f} 1/eV',
        color='red', fontsize=11, fontweight='bold')

ax.legend(loc='upper left')
ax.grid(axis='x', color='lightgray', linestyle='-', linewidth=0.5)

# Save the figure
plt.savefig(f'{name}_dos.png', bbox_inches='tight')
print(f"DOS plot saved to '{name}_dos.png'.")
print(f"DOS at Fermi level for {name}: {dos_at_ef:.4f} 1/eV")