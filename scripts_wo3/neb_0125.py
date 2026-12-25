import numpy as np
import matplotlib.pyplot as plt
from ase import io
from ase.io import Trajectory
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS
from gpaw import GPAW, PW
from gpaw.mpi import world

# Run via: mpirun -np 8 gpaw python neb_0125.py > neb_0125.log &

# --- 1. Input Section ---
start = 'Na_0125_WO3.gpw'
final = 'Na_0125_displ.gpw'
n_ima = 6  # Total images: Start + 4 intermediate images + Final
name = 'neb_0125'

# --- 2. Load Geometries Only ---
init_atoms = GPAW(start).get_atoms()
final_atoms = GPAW(final).get_atoms()

# NEW: Align structures to prevent boundary jumping of oxygen atoms
from ase.build import minimize_rotation_and_translation
minimize_rotation_and_translation(init_atoms, final_atoms)

# Visual check (optional, write to traj to see if they are aligned)
# If an atom is still matching across the boundary, enforce same cell mapping:
final_atoms.set_pbc(True)
init_atoms.set_pbc(True)

# --- 3. Calculate Parallelization Scheme ---
n_middle_images = n_ima - 2  # 6 - 2 = 4 moving images
n_cpus_per_image = world.size // n_middle_images  # 8 cores / 4 images = 2 cores per image

# --- 4. Build the Image Chain ---
images = [init_atoms]
for i in range(n_middle_images):
    images.append(init_atoms.copy())
images.append(final_atoms)

# --- 5. Path Interpolation ---
neb = NEB(images, parallel=True)
neb.interpolate(method='idpp')

# --- 6. Assign Exclusive Calculators to Cores ---
for i in range(n_middle_images):
    rank_start = i * n_cpus_per_image
    rank_end = (i + 1) * n_cpus_per_image
    ranks_for_this_image = list(range(rank_start, rank_end))
    
    if world.rank in ranks_for_this_image:
        sub_communicator = world.new_communicator(np.array(ranks_for_this_image))
        
        calc = GPAW(mode=PW(550),
                    xc='PBE',
                    kpts={'size': (2, 2, 2), 'gamma': True},
                    txt=f'{name}_image_{i+1}.txt',
                    communicator=sub_communicator)
        
        images[i + 1].calc = calc

# --- 7. Run NEB Structure Optimization ---
opt = BFGS(neb, trajectory=f'{name}.traj', maxstep=0.04)
opt.run(fmax=0.1)

# --- 8. Output Section ---
# use neb_post_proc_2.py for NEB Analysis
