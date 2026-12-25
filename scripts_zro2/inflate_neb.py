import numpy as np
from ase.io import read, write
from ase.io import Trajectory
from ase.calculators.singlepoint import SinglePointCalculator
from scipy.interpolate import CubicSpline
import sys, os

# Expected usage: python inflate_neb.py <trajectory_file> <number_of_inter_images>
# Example: python inflate_neb.py neb_s_nn_conv.traj 20
if len(sys.argv) < 2:
    print("Usage: python inflate_neb.py <trajectory_file> [number_of_intermediate_images]")
    sys.exit(1)

traj_path = sys.argv[1]
name = os.path.splitext(os.path.basename(traj_path))[0]
#name = name.replace('_conv', '') # Strip _conv from naming output if present

# Set number of intermediate images (default to 18 if not specified)
n_inter = 18
if len(sys.argv) >= 3:
    n_inter = int(sys.argv[2])

print(f"Reading base path from {traj_path}...")
# We expect the file to contain exactly the final converged image chain (e.g., 6 images)
base_images = read(traj_path, index=':')
n_base = len(base_images)

# --- FIX 1 & 2: Extract raw DFT energies directly and build a rock-solid CubicSpline ---
# This bypasses the deprecated NEBTools.get_fit() entirely
raw_x = np.arange(n_base) # [0, 1, 2, 3, 4, 5]
raw_energies = [atoms.get_potential_energy() for atoms in base_images]

# Initialize a standard SciPy cubic spline over the raw energy data points
energy_spline = CubicSpline(raw_x, raw_energies, bc_type='natural')

# 3. Interpolate geometries via IDPP and attach spline energies
infl_img = []
# Total steps inside one segment (including the endpoints)
segment_steps = n_inter + 1

for i in range(n_base - 1):
    init = base_images[i]
    final = base_images[i+1]
    
    # Set up the sub-segment chain for IDPP interpolation
    img = [init]
    for j in range(n_inter):
        img.append(init.copy())
    img.append(final)
    
    # Interpolate geometries locally (parallel=False for local terminal execution)
    from ase.mep import NEB
    neb = NEB(img, parallel=False)
    neb.interpolate(method='idpp')
    
    # Process each image in the segment and attach the spline energy
    for j, atoms in enumerate(img):
        # Skip the first image of subsequent segments to avoid duplicates
        if i > 0 and j == 0:
            continue
            
        # Calculate the exact fractional position on the reaction coordinate (0.0 to n_base-1)
        if i == 0 and j == 0:
            fractional_x = 0.0
        else:
            segment_fraction = j / segment_steps
            fractional_x = i + segment_fraction
            
        # Evaluate the exact energy from our SciPy spline curve
        interpolated_energy = float(energy_spline(fractional_x))
        
        # Create a clean copy and attach a SinglePointCalculator with the energy
        atoms_copy = atoms.copy()
        atoms_copy.calc = SinglePointCalculator(
            atoms_copy, 
            energy=interpolated_energy, 
            forces=np.zeros((len(atoms_copy), 3))
        )
        infl_img.append(atoms_copy)

print(f"Generated {len(infl_img)} frames with smooth spline energies (using {n_inter} inter-images).")

# 4. Output generation
out_traj = f'{name}_infl.traj'
with Trajectory(out_traj, 'w') as out:
    for atoms in infl_img:
        out.write(atoms)

# Writing to Extended XYZ stores energies into the comment line of each frame for Blender
write(f'{name}_infl.xyz', infl_img, format='extxyz')

print(f"Animation files successfully saved as {name}_infl.xyz and {out_traj}")
