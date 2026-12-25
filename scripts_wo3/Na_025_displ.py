import numpy as np
from gpaw import GPAW, PW
from ase.parallel import parprint as print

# Run via: mpirun -np 8 gpaw python Na_025_displ.py > Na_025_displ.log &

name_start = 'Na_025_WO3'  # Your fully optimized gpw ground state for x=0.25
name = 'Na_025_displ'

# 1. Load the pre-optimized starting configuration
print("1: Loading optimized start state...")
calc_start = GPAW(f'{name_start}.gpw')
atoms = calc_start.get_atoms()
cell_vectors = atoms.get_cell()

# 2. Identify indices of the intercalated Sodium atoms
na_indices = [atom.index for atom in atoms if atom.symbol == 'Na']
print(f"Found Sodium atoms at indices: {na_indices}")

# Select the second Sodium atom for the migration path
moving_na_idx = na_indices[1]
print(f"Original position of Na {moving_na_idx}: {atoms[moving_na_idx].position}")

# 3. Displace the selected Na atom by exactly one lattice vector step
# In build.py, Na 2 was placed at [0.25, 0.75, 0.75] (the spatial diagonal pair).
# We displace it by -0.5 fractional units along the z-axis (cell_vectors[2]).
# This brings it into a face-diagonal configuration relative to Na 1 (0.75, 0.25, 0.25)!
displacement_vector = -0.5 * cell_vectors[2] 
atoms[moving_na_idx].position += displacement_vector

print(f"New target position of Na {moving_na_idx}: {atoms[moving_na_idx].position}")

# --- 4. Crucial step: Full ATOMIC relaxation with a LOCKED cell ---
print("2: Running atomic geometry optimization for the final state (fixed cell)...")
calc_final = GPAW(mode=PW(550),
                   xc='PBE',
                   kpts={'size': (2, 2, 2), 'gamma': True},
                   txt=f'{name}_scf.txt')

atoms.calc = calc_final

# Use BFGS to let the oxygen octehedra relax around the new Na position!
from ase.optimize import BFGS
opt_final = BFGS(atoms, trajectory=f'{name}_relax.traj')
opt_final.run(fmax=0.03) # Relax atoms until forces are below 0.03 eV/A

# --- 5. Export the final state for the NEB script ---
# mode='all' ensures that wavefunctions are fully written to the file
calc_final.write(f'{name}.gpw', mode='all')
print(f"Successfully optimized and saved '{name}.gpw' for NEB calculations!")

