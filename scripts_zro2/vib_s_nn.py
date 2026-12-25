import numpy as np
from ase import io
from ase.vibrations import Vibrations
from gpaw import GPAW, PW
from gpaw.mpi import world
import sys

# Run via: mpirun -np 8 gpaw python vib_s_nn.py > vib_s_nn.log &

name = 'vib_s_nn'
variant_name = 's_nn'  # Matches the corresponding NEB output naming convention
traj_path = f'neb_{variant_name}_conv.traj'

# Note: Verify which image corresponds to the highest energy state after the NEB calculation.
# For 6 images (0=initial, 5=final), the transition state is typically image 2, 3, or 4.
img_idx = 2 

# 1. Load images from the converged NEB trajectory
try:
    # Read the selected saddle-point image
    atoms = io.read(traj_path, index=img_idx)
    
    # Read image 0 (fully relaxed initial state) from the same trajectory
    initial_atoms = io.read(traj_path, index=0) 
except Exception as e:
    if world.rank == 0:
        print(f"Error loading trajectory {traj_path}: {e}")
    sys.exit()

# 2. Identify the diffusing oxygen atom
# Locate the atom with the largest displacement between the initial state and the saddle point
if world.rank == 0:
    distances = np.linalg.norm(atoms.positions - initial_atoms.positions, axis=1)
    # Filter for oxygen ('O') to exclude Zr and Y atoms
    o_indices = [atom.index for atom in atoms if atom.symbol == 'O']
    moving_o_idx = o_indices[np.argmax(distances[o_indices])]
    print(f"Identified diffusing O atom index: {moving_o_idx}")
else:
    moving_o_idx = None

# Broadcast the index to all MPI ranks
moving_o_idx = world.sum(moving_o_idx if moving_o_idx is not None else 0)
moving_o = [moving_o_idx]

# 3. Configure and attach the GPAW calculator
calc = GPAW(mode=PW(400),
            xc='PBE',
            kpts={'size': (1,1,1), 'gamma': True},
            txt=f'{name}_scf.txt')
atoms.calc = calc

# 4. Run vibrational analysis
# A displacement step (delta) of 0.01 to 0.02 Angstrom is standard for finite-difference phonons
vib = Vibrations(atoms, indices=moving_o, name=name, delta=0.01)
vib.run()

# 5. Compute and output vibrational frequencies
frequencies = vib.get_frequencies()

if world.rank == 0:
    print("\n" + "="*45)
    print(f" VIBRATIONAL MODES FOR {name.upper()} IMAGE {img_idx}")
    print("="*45)
    for i, f in enumerate(frequencies):
        # ASE returns imaginary frequencies as complex numbers with real=0 and imag>0
        if np.iscomplex(f) or f.imag > 0:
            val = f.imag if f.imag > 0 else np.abs(f)
            print(f"Mode {i}: {val :.2f}i cm^-1 (IMAGINARY / SADDLE POINT)")
        else:
            print(f"Mode {i}: {f.real :.2f} cm^-1")
    print("="*45)

    # 6. Export vibrational mode trajectories
    print("Writing animation files...")
    for i in range(len(frequencies)):
        try:
            # Exports .traj files for visualization in ASE GUI
            vib.write_mode(i)
        except Exception as msg:
            pass  # Ignore internal ASE formatting exceptions for complex numbers

world.barrier()