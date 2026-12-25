import numpy as np
from ase import io
from ase.io import Trajectory
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS
from gpaw import GPAW, PW
from gpaw.mpi import world
import matplotlib.pyplot as plt
import re
import sys
from pathlib import Path
from ase.calculators.singlepoint import SinglePointCalculator

# Run via: mpirun -np 8 gpaw python neb_s_nn.py > neb_s_nn.log &

# --- 1. Input Section ---
variant_name = 's_nn'
n_ima = 6  # Total number of images (Initial + 4 Middle Images + Final)

# --- 2. Load optimized endpoints and interpolate the path ---
if world.rank == 0:
    print(f"Loading relaxed endpoints for {variant_name}...")
    
# Read the fully relaxed initial and final states from your previous optimization
initial_state = GPAW(f'{variant_name}_initial_opt.gpw').get_atoms() # Ensure filename matches your log
final_state = GPAW(f'{variant_name}_final_opt.gpw').get_atoms()

# Create a list of 6 images. First and last are copies of our optimized endpoints
images = [initial_state.copy() for _ in range(n_ima)]
images[-1] = final_state.copy()

for img in images[1:-1]:
    img.calc = None

# Setup NEB and linearly interpolate the positions of the 4 middle images
neb = NEB(images, parallel=True, climb=True)
neb.interpolate(mic=True)

# --- 3. Parallel Calculator Assignment ---
n_middle_images = n_ima - 2 # 4 images need a calculator
n_cpus_per_image = world.size // n_middle_images # 8 CPUs // 4 images = 2 CPUs per image

for i in range(n_middle_images):
    rank_start = i * n_cpus_per_image
    rank_end = (i + 1) * n_cpus_per_image
    ranks_for_this_image = list(range(rank_start, rank_end))

    if world.rank in ranks_for_this_image:
        sub_communicator = world.new_communicator(np.array(ranks_for_this_image))

        # Optimized settings: PW(400) and (1,1,1) k-points for large supercells
        calc = GPAW(mode=PW(400),
                    xc='PBE',
                    kpts={'size': (1, 1, 1), 'gamma': True},
                    txt=f'neb_{variant_name}_image_{i+1}.txt',
                    communicator=sub_communicator)

        images[i + 1].calc = calc

# --- 4. Run the CI-NEB Optimization ---
opt = BFGS(neb, trajectory=f'neb_{variant_name}.traj', maxstep=0.03)
opt.run(fmax=0.03) ##!!!!!!!!!!

if world.rank == 0:
    print("CI-NEB successfully converged to the exact transition state!")


# WICHTIG / IMPORTANT: Force all cores to wait until the optimization is 
# fully completed and all text/trajectory files are flushed to the disk.
world.barrier()

