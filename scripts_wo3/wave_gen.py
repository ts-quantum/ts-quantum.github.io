import sys
import numpy as np
from gpaw import GPAW
from ase.io import write
from ase.parallel import parprint as print

# Terminal execution is now done as follows:
# mpirun -np 8 gpaw python wave_gen.py base_name 0 1 -1 -2 > wave_gen.log &
# ('base_name' is the name, and all numbers after it are the relative bands)

if len(sys.argv) < 3:
    print("Missing arguments!")
    print("Syntax: mpirun -np 8 gpaw python wave_gen.py {name} {rel_band1} {rel_band2} ...")
    sys.exit(1)

name = sys.argv[1]

# Collect all arguments starting from index 2 and convert them to integers
relative_bands = [int(x) for x in sys.argv[2:]]

# 1. Load converged gpw file
calc = GPAW(f'{name}.gpw', txt=None)
atoms = calc.get_atoms()

fermi_level = calc.get_fermi_level()
print(f"Fermi level from file: {fermi_level:.4f} eV")

# Dynamically read electrons and HOMO
n_e = calc.get_number_of_electrons()
homo_idx = int(n_e / 2) - 1

print(f"Number of valence electrons: {n_e}")
print(f"Highest occupied molecular orbital (HOMO) index: {homo_idx}")

# Calculate safety buffer: 
# If the user queries very high unoccupied bands, the buffer must be large enough
max_rel_band = max(relative_bands)
buffer = max(10, max_rel_band + 2) 
band_no = homo_idx + 1 + buffer

print(f"Calculating a total of {band_no} bands in RAM (including unoccupied buffer)...")

# 2. Clone calculator and relax convergence criteria for bands
calc = calc.new(
    maxiter=1,
    nbands=band_no,
    convergence={'bands': 'all'} # Allows calculating all bands without hard abort
)
atoms.calc = calc
calc.initialize(atoms)

print("Triggering step to reconstruct wave functions in RAM...")
try:
    atoms.get_potential_energy()
except Exception:
    print("Convergence message caught. Proceeding directly with orbital export...")

# 3. Loop over all requested relative bands
for rel_idx in relative_bands:

    target_band = homo_idx + rel_idx
    
    # Safety check in case a band lies outside the calculated range
    if target_band < 0 or target_band >= band_no:
        print(f"Error: Band index {target_band} (relative: {rel_idx}) is outside the calculated range!")
        continue

    # 4. Extract the pseudo-wave function
    phi = calc.get_pseudo_wave_function(band=target_band, kpt=0, spin=0)
    phi_squared = np.abs(phi)**2

    phi_real = np.real(phi)

    # 5. Save as Cube file for Orbvista/VESTA
    output_filename = f'{name}_band_{target_band}'
    write(f'{output_filename}_phi**2.cube', atoms, data=phi_squared)
    write(f'{output_filename}_phi.cube', atoms, data=phi_real)

    print(f"Success! Relative band {rel_idx} (Absolute: {target_band}) was written to '{output_filename}_phi**2/phi.cube'.")