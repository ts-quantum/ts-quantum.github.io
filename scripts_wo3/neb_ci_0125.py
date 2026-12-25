import numpy as np
from ase import io
from ase.io import Trajectory, read
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS
from gpaw import GPAW, PW
from gpaw.mpi import world
import matplotlib.pyplot as plt

# Run via: mpirun -np 8 gpaw python neb_ci_0125.py > neb_ci_0125.log &

# --- 1. Input Section ---
name_old = 'neb_0125_conv'
name_new = 'neb_ci_0125'
n_ima = 6  # Must match the number of images from your previous run

# --- 2. Load the converged path from the previous NEB ---
# Read the last n_ima images from the old trajectory file
if world.rank == 0:
    print(f"Loading final {n_ima} images from {name_old}.traj...")
images = io.read(f'{name_old}.traj', index=f'-{n_ima}:')

# --- 3. Setup NEB with Climbing Image enabled ---
# parallel=True handles image-parallelization just like before
# climb=True tells ASE to drive the highest image precisely to the saddle point
neb = NEB(images, parallel=True, climb=True)

# --- 4. Re-assign Calculators (Identical to your original setup) ---
n_middle_images = n_ima - 2
n_cpus_per_image = world.size // n_middle_images

for i in range(n_middle_images):
    rank_start = i * n_cpus_per_image
    rank_end = (i + 1) * n_cpus_per_image
    ranks_for_this_image = list(range(rank_start, rank_end))
    
    if world.rank in ranks_for_this_image:
        sub_communicator = world.new_communicator(np.array(ranks_for_this_image))
        
        calc = GPAW(mode=PW(550),
                    xc='PBE',
                    kpts={'size': (2, 2, 2), 'gamma': True},
                    txt=f'{name_new}_image_{i+1}.txt',
                    communicator=sub_communicator)
        
        images[i + 1].calc = calc

# --- 5. Run the CI-NEB Optimization ---
# Use a strict fmax=0.03 eV/A because we want the exact saddle point 
# geometry for the upcoming vibrational (phonon) analysis!
opt = BFGS(neb, trajectory=f'{name_new}.traj', maxstep=0.03)
opt.run(fmax=0.03)

if world.rank == 0:
    print("CI-NEB successfully converged to the exact transition state!")

# --- 6. Output Section ---
# Synchronize cores, wait till optimization is complete
world.barrier()

# only Master-Rank is acitve
if world.rank == 0:

    # 6. Create Output with converged Trajectory
    with Trajectory(f'{name_new}.traj', 'r') as total_traj:
        conv_images = [total_traj[i] for i in range(-n_ima, 0)]

    with Trajectory(f'{name_new}_conv.traj', 'w') as out:
        for atoms in conv_images:
            out.write(atoms)

    # 7. Create nebplot 
    nebtools = NEBTools(conv_images)

    fig, ax = plt.subplots()

    nebtools.plot_band(ax=ax)

    #ax.set_ylabel("Energy / eV")
    ax.set_xlabel("Reaction Coordinate") # 

    fig.savefig(f'{name_new}_conv.pdf', bbox_inches='tight')
    fig.savefig(f'{name_new}_conv.png', dpi=150, bbox_inches='tight')
    plt.close(fig) # 
