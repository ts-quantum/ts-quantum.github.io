import numpy as np
from gpaw import GPAW, PW, FermiDirac
from ase.parallel import parprint as print
import sys, time

#mpirun -np 8 gpaw python Na_05_WO3_band.py >& Na_05_WO3_band.log &

start = time.time()
# Input
n_points = 100
up = 5.0 # space above highest band
buffer_bands = 30
e_min = -5.0
name = 'Na_05_WO3'

origout=sys.stdout
def print_out(text, file=f'{name}_band.out'):
    with open(file,'a') as fi:
        sys.stdout=fi
        print(text)
        sys.stdout=origout

# load GPAW calculator from file and extract atoms
calc_gs = GPAW(f'{name}.gpw')
atoms = calc_gs.get_atoms()

# get Fermi Level
ef = calc_gs.get_fermi_level()
print_out(f'Fermi Level: {ef:.4f} eV')

# read electrons
n_el = calc_gs.get_number_of_electrons()
occ_bands = int(np.ceil(n_el / 2.0))
n_bands = occ_bands + buffer_bands
print_out(f'number of electrons: {n_el}')
print_out(f'neccessary for ground state: {occ_bands}')
print_out(f'total number of bands: {n_bands}')

# generate path from ASE database
bandpath = atoms.cell.bandpath(npoints=n_points)
print_out(f'automatic k-path: {bandpath.path}')

# Fixed density band structure calculation:
calc_band = calc_gs.fixed_density(
    nbands=n_bands,
    symmetry='off',
    kpts=bandpath,
    convergence={'bands': occ_bands + int(buffer_bands // 3) })

# plot band structure
bs = calc_band.band_structure()
bs = bs.subtract_reference()

# automatic energy window
energies = bs.energies
e_max = np.max(energies)
e_max_rel = e_max + up

print_out(f'max Energy: {e_max:.4f} eV')

bs.plot(filename=f'{name}_band.png', show=False,emin=e_min, emax=e_max_rel)
bs.write(f'{name}_band.json') # ase reciprocal *.json

finish = time.time()
print_out(f'total time[s]: {(finish-start)}')
