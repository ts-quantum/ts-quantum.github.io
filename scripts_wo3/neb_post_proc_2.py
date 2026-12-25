import numpy as np
import matplotlib.pyplot as plt
from ase import io
from ase.mep import NEBTools
from ase.calculators.singlepoint import SinglePointCalculator
from gpaw import GPAW
import sys, os, re

# works with rank definitions according to e.g. neb_05.py
# energies are not written into *.traj

# Expected usage: python neb_post_proc_2.py <neb_name> <start.gpw> <final.gpw>
if len(sys.argv) < 4:
    print("Usage: python neb_post_proc_2.py <neb_name> <start.gpw> <final.gpw>")
    sys.exit(1)

name = os.path.splitext(sys.argv[1])[0]
start_file = sys.argv[2]
final_file = sys.argv[3]

print(f"Processing system: {name}")

# 1. Load endpoint energies directly from the gpw arguments
calc_start = GPAW(start_file)
calc_final = GPAW(final_file)
energies = [calc_start.get_potential_energy()]

# 2. Parse intermediate energies from your fixed text file structure
n_middle = 4
energy_pattern = re.compile(r"Free energy:\s+(-?\d+\.\d+)")

from pathlib import Path

for i in range(1, n_middle + 1):
    if Path(f'{name}_image_{i}.txt').exists():
        txt_file = f"{name}_image_{i}.txt"
    else:
        if Path(f'{name}_image_{i}_scf.txt').exists():
            txt_file = f"{name}_image_{i}_scf.txt"
        else:
            print("no middle image scf file found")
    last_energy = None
    
    with open(txt_file, 'r') as f:
        for line in f:
            match = energy_pattern.search(line)
            if match:
                last_energy = float(match.group(1))
                
    if last_energy is None:
        print(f"Error: No converged energy found in {txt_file}!")
        sys.exit(1)
    energies.append(last_energy)

# Append the final optimized endpoint energy
energies.append(calc_final.get_potential_energy())

# 3. Read the last 6 geometries from the trajectory
all_frames = io.read(f"{name}.traj", index=':')
conv_images = all_frames[-6:]

# 4. Attach SinglePointCalculators with the parsed energies to the images
clean_images = []
for i, atoms in enumerate(conv_images):
    if hasattr(atoms, 'calc'): atoms.calc = None
    atoms_copy = atoms.copy()
    # Forces are zeroed out as they are not strictly required for the energy band plot
    atoms_copy.calc = SinglePointCalculator(atoms_copy, energy=energies[i], forces=np.zeros((len(atoms), 3)))
    clean_images.append(atoms_copy)

# 5. Generate the final clean trajectory file and the NEB plot
out_traj = f"{name}_conv.traj"
with io.Trajectory(out_traj, 'w') as out:
    for atoms in clean_images:
        out.write(atoms)

nebtools = NEBTools(clean_images)
fig, ax = plt.subplots(figsize=(7, 5))
nebtools.plot_band(ax=ax)
ax.set_xlabel("Reaction Coordinate")
ax.set_ylabel("Energy (eV)")
ax.grid(True, linestyle='--', alpha=0.5)

fig.savefig(f"{name}_conv.png", dpi=150, bbox_inches='tight')
fig.savefig(f'{name}_conv.pdf', bbox_inches='tight')
print(f"Success! Plot saved as {name}_conv.png and trajectory as {out_traj}")

# Direct terminal output of the diffusion barriers
bf, bb = nebtools.get_barrier()
print(f"Forward barrier: {bf:.4f} eV | Reaction Energy: {bb:.4f} eV")

