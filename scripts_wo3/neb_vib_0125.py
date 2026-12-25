import numpy as np
from ase import io
from ase.vibrations import Vibrations
from gpaw import GPAW, PW
from gpaw.mpi import world
import sys, os

# Run via: mpirun -np 8 gpaw python neb_vib_0125.py > neb_vib_0125.log &

name = 'neb_vib_0125'
# saddle point image {img_idx} extracted from the NEB trajectory {traj_path}
traj_path = 'neb_ci_0125_conv.traj'
img_idx = 3
atoms = io.read(traj_path, index=img_idx)

if world.rank == 0:
    print(f"Finished reading image {img_idx} from {traj_path} for vibrational analysis...")

# Define highly accurate calculator (forces must be extremely precise for phonons!)
calc = GPAW(mode=PW(550),
            xc='PBE',
            kpts={'size': (2, 2, 2), 'gamma': True},
            txt=f'{name}_scf.txt')
atoms.calc = calc

# Initialize the Phonons module
# only calculate vibrations for the moving Na atom to save a massive amount of time.
# for the full system, remove the 'indices' argument (highly expensive!).
na_indices = [atom.index for atom in atoms if atom.symbol == 'Na']
moving_na = [na_indices[0]] # Just the diffusing Na atom

vib = Vibrations(atoms, indices=moving_na, name=name, delta=0.01)
vib.run()

# Read forces and solve the eigenvalue problem (Gamma point only)
frequencies = vib.get_frequencies() 

if world.rank == 0:
    print("\n" + "="*45)
    print(f"   VIBRATIONAL MODES FOR {name.upper()} IMAGE {img_idx}")
    print("="*45)
    for i, f in enumerate(frequencies):
        # Check if the frequency is complex or imaginary
        if np.iscomplex(f) or f.imag > 0:
            val = f.imag if f.imag > 0 else np.abs(f)
            print(f"Mode {i}: {val :.2f}i cm^-1 (IMAGINARY)")
        else:
            print(f"Mode {i}: {f.real :.2f} cm^-1")
    print("="*45)

    # --- FIX: Prevent the complex temperature division crash ---
    print("Writing animation files...")
    for i in range(len(frequencies)):
        try:
            # enforce a temperature of 0 K to bypass the division-by-zero/complex error
            # or simply let ASE use its fallback. If it fails, catch it safely.
            vib.write_mode(i)
        except Exception as msg:
            print(f"Could not write animation for Mode {i} due to complex numbers, but frequencies are saved!")

