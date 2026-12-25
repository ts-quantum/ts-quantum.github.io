import numpy as np
import math
from gpaw import GPAW
from ase.io import write

def generate_neb_images(gpw_filename, y_neighbor_order=0, o_vacancy_order=0):
    """
    Generates initial and final images for a Nudged Elastic Band (NEB) calculation
    by doping ZrO2 with two Yttrium atoms and creating an Oxygen vacancy diffusion path.
    
    Parameters:
    y_neighbor_order (int): 0 for the closest Zr neighbor, 1 for the second closest, etc.
    o_vacancy_order (int):  0 for the O vacancy closest to the Y-Y center, 1 for the next, etc.
    """
    # 1. Load the optimized structure from the GPAW file
    ipt = GPAW(gpw_filename)
    atoms = ipt.get_atoms()
    cell_vectors = atoms.get_cell()

    # 2. Identify indices of all Zirconium (Zr) atoms
    zr_idx = [atom.index for atom in atoms if atom.symbol == 'Zr']

    # Calculate the exact geometric center of the simulation box
    box_center = 0.5 * cell_vectors.sum(axis=0)

    # 3. Find the Zr atom closest to the box center using a temporary dummy atom
    atoms.append('X')
    dummy_idx = len(atoms) - 1
    atoms[dummy_idx].position = box_center

    # Measure periodic distances from dummy atom to all Zr atoms
    d_distances = atoms.get_distances(dummy_idx, zr_idx, mic=True)
    
    idx_min = np.argmin(d_distances)
    zr_center_idx = zr_idx[idx_min]
    
    # Remove the dummy atom immediately to keep the structure clean
    del atoms[dummy_idx]

    # 4. Find the second Zr atom based on the requested neighbor distance order
    x_distances = []
    for j in zr_idx:
        dist_to_zr1 = atoms.get_distance(j, zr_center_idx, mic=True)
        x_distances.append((dist_to_zr1, j))
    
    # Sort by distance (the entry at index 0 will be the self-distance 0.0)
    x_distances.sort()
    
    # Select the target Zr neighbor index based on the specified order
    zr_2_idx = x_distances[y_neighbor_order + 1][1]

    # 5. Replace both selected Zr atoms with Yttrium (Y)
    for u in [zr_center_idx, zr_2_idx]:
        atoms[u].symbol = 'Y'

    # 6. Identify indices of all Oxygen (O) atoms
    o_idx = [atom.index for atom in atoms if atom.symbol == 'O']

    # Calculate the barycenter (midpoint) between the two Yttrium dopants
    y_y_barycenter = (atoms[zr_center_idx].position + atoms[zr_2_idx].position) * 0.5

    # 7. Find the Oxygen atom chosen to be the initial vacancy using the dummy atom trick
    atoms.append('X')
    dummy_idx = len(atoms) - 1
    atoms[dummy_idx].position = y_y_barycenter

    y_distances = []
    for k in o_idx:
        dist_to_barycenter = atoms.get_distances(dummy_idx, [k], mic=True)[0]
        y_distances.append((dist_to_barycenter, k))
        
    y_distances.sort()
    del atoms[dummy_idx] # Remove the dummy atom

    # Select the specific Oxygen atom index to be removed for the initial state
    o_start_vacancy_idx = y_distances[o_vacancy_order][1]

    # 8. Find the nearest neighbor Oxygen atom that will hop into the vacancy
    o_neighbor_distances = []
    for k in o_idx:
        if k != o_start_vacancy_idx:
            dist_to_vac = atoms.get_distance(k, o_start_vacancy_idx, mic=True)
            o_neighbor_distances.append((dist_to_vac, k))
            
    o_neighbor_distances.sort()
    
    # The closest Oxygen atom defines the new vacancy position in the final state
    o_final_vacancy_idx = o_neighbor_distances[0][1]

    # 9. Create the INITIAL IMAGE (Remove the starting vacancy Oxygen)
    initial_image = atoms.copy()
    # safe absolute position of the target oxygen (empty lattice site)
    target_position = initial_image[o_start_vacancy_idx].position.copy()
    del initial_image[o_start_vacancy_idx]

    # 10. create FINAL IMAGE directly from INITIAL IMAGE (identical indices)
    final_image = initial_image.copy()

    # determine correct index of moving atom in new image
    if o_final_vacancy_idx > o_start_vacancy_idx:
        hopping_atom_new_idx = o_final_vacancy_idx - 1
    else:
        hopping_atom_new_idx = o_final_vacancy_idx

    # calculate vector from initial to target position (moving atom)
    raw_vector = target_position - final_image[hopping_atom_new_idx].position

    # --- NumPy-MIC (Minimum Image Convention) ---
    # Retrieve lattice vectors (cell matrix)
    cell_matrix = final_image.get_cell()

    # Transform the vector into fractional (lattice) coordinates
    fractional_vector = np.linalg.solve(cell_matrix.T, raw_vector)

    # Wrap to the nearest periodic image (shifts values into the [-0.5, 0.5] interval)
    fractional_vector -= np.round(fractional_vector)

    # Transform the corrected vector back into Cartesian coordinates
    displacement = np.dot(fractional_vector, cell_matrix)
    # ----------------------------------------------------

    # Move the hopping atom in the final image to the vacancy site
    final_image[hopping_atom_new_idx].position += displacement

    return initial_image, final_image
 

# --- Execution and File Output ---
if __name__ == "__main__":
    input_file = 'zro2_c_opt.gpw'

    #compact nn: y_n_o=0, o_v_o=0
    #stretched nn: y_n_o=1, o_v_o=0
    #compact nnn: y_n_o=0, o_v_o=1

    # 1. Define the parameters for the 3 variants
    names = ['c_nn', 's_nn', 'c_nnn']
    y_neighbor_orders = [0, 1, 0]  # 0=compact, 1=stretched, 0=compact
    o_vacancy_orders = [0, 0, 1]   # 0=closest vacancy (NN), 1=next vacancy (NNN)
   
    # 2. Loop through all lists simultaneously using zip()
    for name, y_no, o_vo in zip(names, y_neighbor_orders, o_vacancy_orders):
        print(f"\nGenerating variant: {name} (Y-neighbor: {y_no}, O-vacancy: {o_vo})...")

        # Pass the loop variables to the function
        initial_img, final_img = generate_neb_images(
                input_file,
                y_neighbor_order=y_no,
                o_vacancy_order=o_vo
                 )

        # Save structures to disk with the dynamic variant name
        write(f'{name}_initial.traj', initial_img)
        write(f'{name}_final.traj', final_img)

        print(f"-> {name} NEB images successfully generated and saved!")
        print(f"   Initial State Formula: {initial_img.get_chemical_formula()}")
        print(f"   Final State Formula:   {final_img.get_chemical_formula()}")

