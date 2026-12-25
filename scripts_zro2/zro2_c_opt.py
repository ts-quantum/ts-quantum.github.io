import numpy as np
from ase.build import bulk, make_supercell
from ase.filters import ExpCellFilter
from ase.optimize import BFGS
from gpaw import GPAW, PW

# Run via: mpirun -np 8 gpaw python zro2_c_opt.py > zro2_c_opt.log &

name = 'zro2_c_opt'

# 1. Build the 2x2x2 Supercell (96 atoms)
primitive_cryst = bulk('ZrO2', 'fluorite', a=5.08, cubic=True)
P = [[2, 0, 0],
     [0, 2, 0],
     [0, 0, 2]] 
supercell = make_supercell(primitive_cryst, P)

# 2. Break symmetry to let the oxygen ions find their real positions
supercell.rattle(stdev=0.03, seed=42)

# 3. High-accuracy calculator settings
# PW(550) is highly recommended here, as a high cutoff prevents 
# numerical grid fluctuations (Pulay stress) when the cell dimensions change!
calc = GPAW(mode=PW(550),
            xc='PBE',
            kpts={'size': (1, 1, 1), 'gamma': True},
            txt=f'{name}.txt')

supercell.calc = calc

# --- THE KEY STEP: Hydrostatic Volume Relaxation ---
# hydrostatic_strain=True forces a=b=c and alpha=beta=gamma=90°
# It locks the cubic symmetry but lets the cell "breathe" freely!
cubic_cell_filter = ExpCellFilter(supercell, hydrostatic_strain=True)

# 4. Run the relaxation on the FILTER instead of the atoms directly
# This simultaneously optimizes atomic positions and the lattice parameter.
relax = BFGS(cubic_cell_filter, trajectory=f'{name}.traj')
relax.run(fmax=0.03) # 0.03 eV/A ensures excellent convergence for cell parameters

# 5. Export the fully relaxed state
calc.write(f'{name}.gpw', mode='all')

# 6. Output the optimized lattice constant (Master only)
from gpaw.mpi import world
if world.rank == 0:
    opt_cell = supercell.get_cell()
    # Since it is a 2x2x2 supercell, we divide by 2 to get the standard cubic lattice parameter 'a'
    lattice_constant_a = opt_cell[0, 0] / 2.0
    print("\n" + "="*50)
    print(f" HYDROSTATIC OPTIMIZATION COMPLETE")
    print(f" Optimized cubic cell length (Supercell): {opt_cell[0, 0]:.4f} Angstrom")
    print(f" Optimized standard lattice parameter 'a':  {lattice_constant_a:.4f} Angstrom")
    print(f" Final Cell Volume:                         {supercell.get_volume():.2f} Angstrom^3")
    print("="*50 + "\n")

