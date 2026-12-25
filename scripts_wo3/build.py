from ase import Atom, Atoms
from ase.io import write
from ase.visualize import view
from gpaw import GPAW
import numpy as np

# python build.py

# --- 1. Load the pre-optimized, distorted WO3 supercell from file ---
calc_gs = GPAW('WO3.gpw')
supercell = calc_gs.get_atoms()
cell_vectors = supercell.get_cell()

# --- 2. Define the Target Concentration ---
na_frac = 0.875  # Choose: 0.125, 0.375, 0.25, 0.625, 0.50, 0.75, 0.875, 1.00
num_na = int(na_frac * 8)
name = f'Na_{na_frac}_WO3'

# --- 3. Hardcoded, Symmetrically Perfect Matrices ---
# Matrix A: Optimized for x = 0.125 and x = 0.25 (Perfect long-distance pair)
matrix_low_x = [
    [0.75, 0.25, 0.25],  # Na 1 (exact start position)
    [0.25, 0.75, 0.75],  # Na 2 (The true body diagonal to Na 1!)
]

# Matrix B: Optimized for x = 0.50, 0.75, 1.00 (perfect tetraeder base)
matrix_high_x = [
    [0.75, 0.25, 0.25],  # Na 1
    [0.75, 0.75, 0.75],  # Na 2
    [0.25, 0.25, 0.75],  # Na 3
    [0.25, 0.75, 0.25],  # Na 4 -> Up to here: perfect 0.50 tetraeder!
    [0.25, 0.25, 0.25],  # Na 5
    [0.75, 0.75, 0.25],  # Na 6
    [0.75, 0.25, 0.75],  # Na 7
    [0.25, 0.75, 0.75],  # Na 8
]

# --- 4. Conditional Selection based on Atom Count ---
if num_na <= 2:
    chosen_matrix = matrix_low_x
    print(f"Using Matrix A (Max-Distance Mode) for x = {na_frac}")
else:
    chosen_matrix = matrix_high_x
    print(f"Using Matrix B (Tetrahedral/High-Symmetry Mode) for x = {na_frac}")

# --- 5. Build the Sublattice ---
bronze = supercell.copy()  # Copy to avoid altering the original object

for i in range(num_na):
    frac_coords = np.array(chosen_matrix[i])
    
    # Vector-matrix multiplication to get real Cartesian coordinates
    real_pos = frac_coords @ cell_vectors
    
    # Append the single Na atom safely
    bronze = bronze + Atoms('Na', positions=[real_pos])

print(f"Successfully generated: {bronze.get_chemical_formula()}")

#view(bronze)
#print(bronze.get_positions())

write (f'{name}.traj', bronze)
