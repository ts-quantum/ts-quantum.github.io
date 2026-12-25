import numpy as np
from gpaw import GPAW, PW, FermiDirac
from ase.parallel import parprint as print
import sys, time

#mpirun -np 8 gpaw python WO3_band.py >& WO3_band.log &

start = time.time()

# Input
name = 'WO3'
n_points = 100
up = 5.0 # space above highest band
buffer_bands = 30
e_min = -5.0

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

# GLLBSC Band Gap Analysis 
print_out("--- Start Band Gap Discontinuity Calculation ---")
calc_gap = GPAW(mode=PW(550),
            xc='GLLBSC',
            kpts={'size': (2,2,2), 'gamma': True},
            occupations=FermiDirac(0.01),
            txt=f'{name}_band_gllbsc.txt'
            )
atoms.calc = calc_gap
atoms.get_potential_energy()

# calculate Homo, Lumo calculate quasi-particle gap (QP_gap)
homo, lumo = calc_gap.get_homo_lumo()
response = calc_gap.hamiltonian.xc.response
dxc_pot = response.calculate_discontinuity_potential(homo, lumo)
KS_gap, dxc = response.calculate_discontinuity(dxc_pot)

QP_gap = KS_gap + dxc
print_out(f'Kohn-Sham band gap (GLLBSC): {KS_gap:.2f} eV')
print_out(f'Derivative Discontinuity   : {dxc:.2f} eV')
print_out(f'Fundamental band gap (QP)  : {QP_gap:.2f} eV')

finish = time.time()
print_out(f'total time[s]: {(finish-start):.3f}')
