from ase import Atom, Atoms
from ase.build import make_supercell
from ase.io import read
import numpy as np
from gpaw import GPAW, PW
from ase.filters import ExpCellFilter
from ase.optimize import BFGS
from ase.parallel import parprint as print

#mpirun -np 8 gpaw python Na_025_WO3.py > Na_025_WO3.log &

name = 'Na_025_WO3'

# 1./2. Load the pre-optimized, distorted WO3 supercell from file
print('1: Loading initial Na_x_WO3 structure from traj file')
supercell = read('Na_0.25_WO3.traj') 

print(f"Chemical Formula: {supercell.get_chemical_formula()}")

# 3. Calculator settings (High accuracy to suppress grid fluctuations)
print('3: Defining calculation settings')
calc = GPAW(mode=PW(550),  # 550 eV prevents Pulay stress from breaking the cell filter
            xc='PBE',
            kpts={'size': (2, 2, 2), 'gamma': True},
            txt=f'{name}.txt')

supercell.calc = calc

# 4. Structure Optimization (Two-step relaxation to ensure numerical stability)
# Step A: Optimize atomic coordinates first while keeping the cell locked
print('Step A: Optimizing atomic positions with fixed cell dimensions...')
opt_atoms = BFGS(supercell, trajectory=f'{name}_stepA_atoms.traj')
opt_atoms.run(fmax=0.02)  # 

# Step B: Release cell variables (lengths and angles) for full relaxation
print('Step B: Releasing cell variables for full relaxation...')
ecf = ExpCellFilter(supercell)
opt_full = BFGS(ecf, trajectory=f'{name}_stepB_full.traj', maxstep=0.05) 
opt_full.run(fmax=0.03)   # 

# 5. Save the optimized ground state
calc.write(f'{name}.gpw')
print('Intercalated Na_x_WO3 structure successfully optimized and saved.')

