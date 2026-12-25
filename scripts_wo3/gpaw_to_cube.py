import numpy as np
from gpaw import GPAW
from ase.io import write
from ase.parallel import parprint as print
import sys, os

# python gpaw_to_cube.py name[.gpw] 

if len(sys.argv) < 2:
    print("no input ")
    sys.exit(1)

path = sys.argv[1]
system = os.path.splitext(os.path.basename(path))[0]

print(f"Processing system: {system}")
   
# 1. Load the optimized ground state
calc = GPAW(f'{system}.gpw')
atoms = calc.get_atoms()
   
# 2. Extract Pseudo-Electron Density (Valence electrons driving the chemistry)
print(f" -> Extracting pseudo electron density for {system}...")
density = calc.get_pseudo_density()
write(f'{system}_density.cube', atoms, data=density)
 
# 3. Extract Electrostatic Potential (ESP)
print(f" -> Extracting electrostatic potential for {system}...")
esp = calc.get_electrostatic_potential()
write(f'{system}_esp.cube', atoms, data=esp)
print("Extraction finished successfully. Cube files are ready for VESTA.")
