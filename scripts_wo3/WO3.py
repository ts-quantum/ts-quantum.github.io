from ase import Atom, Atoms
from ase.build import make_supercell
import numpy as np
from gpaw import GPAW, PW
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.parallel import parprint as print

#mpirun -np 8 gpaw python WO3.py > WO3.log &

name = 'WO3'

# 1. Basis Unit Cell (WO3, cubic)
print('1: WO3 cubic basis cell')
a = 3.8
unit_cell = Atoms('WO3',
                  scaled_positions=[
                      [0.0, 0.0, 0.0],  # W center 
                      [0.5, 0.0, 0.0],  # O1 x axis
                      [0.0, 0.5, 0.0],  # O2 y axis
                      [0.0, 0.0, 0.5]   # O3 z axis
                  ],
                  cell=(a, a, a),
                  pbc=True)

# 2. Supercell (2x2x2), multiples atoms by a factor of 8 -> W8 O24
print('2: set-up 2x2x2 super cell')
P = np.diag([2, 2, 2]) 
supercell = make_supercell(unit_cell, P)

# 4. Calculation settings
print('defince calculation settings')
supercell.rattle(stdev=0.02) # displace coordinates to break symmetry 

calc = GPAW(mode=PW(550),
            xc='PBE',
            kpts={'size': (2,2,2), 'gamma': True}, 
            txt=f'{name}.txt')

supercell.calc = calc

# PRE-OPTIMIZATION (Step A): Fix the cell, optimize only atom positions first
print('Step A: Optimizing atomic positions with fixed cell dimensions...')
opt_atoms = BFGS(supercell, trajectory=f'{name}_stepA_atoms.traj')
opt_atoms.run(fmax=0.10)  # Loose convergence criteria to clear the worst strain

# FULL OPTIMIZATION (Step B): Release cell shape, volume, and angles
print('Step B: Releasing cell variables for full relaxation...')
ecf = FrechetCellFilter(supercell)

opt_full = BFGS(ecf, trajectory=f'{name}_stepB_full.traj')
opt_full.run(fmax=0.05)  # Strict convergence to target criteria

# Save final state
calc.write(f'{name}.gpw')
print('Triclinic/monoclinic WO3 supercell successfully optimized')

