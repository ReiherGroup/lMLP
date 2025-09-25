#!/usr/bin/python3

####################################################################################################

####################################################################################################

r'''
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                                                    /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/        Lifelong Machine Learning Potentials        \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                 Version 16-08-2024                 /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                 Dr. Marco Eckhoff                  \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                     ETH Zurich                     /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/  Department of Chemistry and Applied Biosciences   \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\  Vladimir-Prelog-Weg 2, 8093 Zurich, Switzerland   /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/           lifelong_ml@phys.chem.ethz.ch            \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                                                    /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\         Postprocessing of Active Learning          /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Input and output settings
# format of the episodic memory input files
# value: 'inputdata'
episodic_memory_format = 'inputdata'
# path/name of the episodic memory input files
# value: list of strings
episodic_memory_files = [f'input.data_AL_backward_{i:03}' for i in range(100)]
# path/name of the episodic memory output file
# value: string
episodic_memory_file_new = 'AL-1_model-complex_backward.data'

# Selection settings
# maximal number of active learning structures per episodic memory input file
# value: integer
max_structures_per_file = 8
# minimal difference for the number of steps between active learning structures
# value: integer
min_step_separation = 20
# enable to exclude always the first structure of an episodic memory input file
# value: bool
exclude_first = True
# chemical element types of QM atoms
# value: list of strings
element_types_sys = ['H', 'C', 'N', 'O', 'S', 'Cl']
# chemical element types of QM and MM atoms
# value: list of strings
element_types = ['H', 'C', 'N', 'O', 'Na', 'S', 'Cl']
# minimal interatomic distances for each QM element type to each QM and MM element type
# (same order as in element_types_sys and element_types is required)
# value: list of list of floats
min_atom_distances = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # H
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # C
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # N
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # O
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # S
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]  # Cl
#    QM and MM atoms   H    C    N    O    Na   S    Cl     # QM atoms
# enable that only the interatomic distances inside the original cell are checked
# value: bool
check_only_inside_cell = True
# enable shifting the geometric center to the origin
# value: bool
shift_center_to_origin = True

# Plot settings
# enable plotting of the minimal interatomic distances for each element combination
# value: boolean
plot = True
# resolution of the histogram in Angstrom
# value: float
resolution = 0.01
# limits of the histogram in Angstrom
# value: tuple of floats
x_lim = (0.5, 2.5)
# enable the use of latex
# value: boolean
latex = True
# enable saving the plots
# value: boolean
save = True
# path/base name of the plot file (full path/name: [output_name]_[ele_i]-[ele_j].[output_type])
# value: string
output_name = 'minimal_distances'
# type of the plot files
# value: 'pdf', 'png'
output_type = 'png'

####################################################################################################

####################################################################################################

from os import path
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams


####################################################################################################

####################################################################################################

# global settings of plots
medium_fontsize = 27.5
font = {'size': medium_fontsize}
rc('font', **font)
if latex:
    rcParams['text.usetex'] = True
    rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{upgreek}\usepackage{sansmath}\sansmath'
rcParams['axes.linewidth'] = 1.5
rcParams['xtick.major.width'] = 1.5
rcParams['ytick.major.width'] = 1.5

# global color definitions
violet = (95 / 255.0, 0.0, 100 / 255.0, 1.0)
blue = (50 / 255.0, 98 / 255.0, 150 / 255.0, 1.0)
green = (85 / 255.0, 173 / 255.0, 57 / 255.0, 1.0)
yellow = (250 / 255.0, 179 / 255.0, 0.0, 1.0)
red = (250 / 255.0, 0.0, 0.0, 1.0)
black = (0.0, 0.0, 0.0, 1.0)


####################################################################################################

####################################################################################################

def read_episodic_memory(episodic_memory_file, episodic_memory_format):
    '''
    Implementation: inputdata

    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms, step
    '''
    # implemented file formats
    episodic_memory_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(episodic_memory_file):
        sys.exit('ERROR: Episodic memory file {0} does not exist.'.format(episodic_memory_file))

    # read file format inputdata
    if episodic_memory_format == 'inputdata':
        elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
            n_structures, n_atoms, step = read_inputdata(episodic_memory_file)

    # not implemented file format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms, step


####################################################################################################

def read_inputdata(episodic_memory_file):
    '''
    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms, step
    '''
    # initialize lists
    elements = []
    positions = []
    lattices = []
    atomic_classes = []
    atomic_charges = []
    energy = []
    forces = []
    step = []
    element = []
    position = []
    lattice = []
    force = []
    atomic_class = []
    atomic_charge = []

    # read and order data
    E = None
    N = None
    with open(episodic_memory_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                line = line.split()
                # append preliminary lists of current structure
                if line[0] == 'atom':
                    element.append(line[4])
                    position.append(line[1:4])
                    atomic_class.append(line[5])
                    atomic_charge.append(line[6])
                    force.append(line[7:10])
                # append lattice list
                elif line[0] == 'lattice':
                    lattice.append(line[1:4])
                # get name, structure_id, and structure_label
                elif line[0] == 'comment':
                    if line[1] == 'number':
                        if N is None:
                            N = line[2]
                        else:
                            sys.exit('ERROR: Number is provided more than once for a single structure.')
                # get energy
                elif line[0] == 'energy':
                    if E is None:
                        E = float(line[1]) * Hartree2eV
                    else:
                        sys.exit('ERROR: Energy is provided more than once for a single structure.')
                # adjust types and units of current structure lists and append them to reference data lists
                elif line[0] == 'end':
                    elements.append(np.array(element).astype(str))
                    positions.append(np.array(position).astype(float) * Bohr2Angstrom)
                    lattices.append(np.array(lattice).astype(float) * Bohr2Angstrom)
                    atomic_classes.append((np.array(atomic_class).astype(float) + 1e-6).astype(int))
                    atomic_charges.append(np.array(atomic_charge).astype(float))
                    forces.append(np.array(force).astype(float) * Hartree2eV / Bohr2Angstrom)
                    energy.append(E)
                    if N is None:
                        sys.exit('ERROR: Numbers have to be provided for all structures.')
                    else:
                        step.append(N)
                    # empty structure lists and reset E and N to None
                    element = []
                    position = []
                    lattice = []
                    atomic_class = []
                    atomic_charge = []
                    force = []
                    E = None
                    N = None

    # adjust type of step
    step = np.array(step).astype(int)

    # get number of structures and atoms per structure
    n_structures = len(energy)
    n_atoms = np.array([len(structure) for structure in elements])

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms, step


###################################################################################################

def get_selection(step, n_structures, max_structures_per_file, min_step_separation, exclude_first):
    '''
    Return: selection
    '''
    # initialize selection
    selection = np.zeros(n_structures, dtype=bool)

    # check if structures are available and are requested
    if n_structures == 0 or max_structures_per_file <= 0:
        return selection

    # get first structure
    if exclude_first:
        selection[0] = True
    else:
        valid = step >= min_step_separation
        if np.any(valid):
            k = np.argmax(valid)
            selection[k] = True
        else:
            return selection

    # get second (last) structure
    N = min(n_structures, max_structures_per_file + int(exclude_first))
    if N > 1 and step[-1] >= min_step_separation:
        selection[-1] = True
        if step[-1] - step[0] < min_step_separation:
            selection[0] = False
        else:
            # get further (intermediate) structures
            j = 0
            for i in range(2, N):
                step_selection = step[selection]
                order = np.flip(np.argsort(step_selection[1:] - step_selection[:-1]))
                while j < i - 1:
                    target = (step_selection[order[j]] + step_selection[order[j] + 1] + 1) // 2
                    k = np.argmin(np.absolute(step - target))
                    accepted = (step[k] - min_step_separation >= step_selection[order[j]]
                                and step[k] + min_step_separation <= step_selection[order[j] + 1])
                    if accepted:
                        selection[k] = True
                        break
                    j += 1
                if j >= i - 1:
                    break

    # remove first structure if requested
    if exclude_first:
        selection[0] = False

    return selection


###################################################################################################

def check_distances(elements, positions, lattices, atomic_classes, n_structures, n_atoms,
                    selection, R_min, element_types, n_element_types, element_types_sys,
                    n_element_types_sys, min_atom_distances, check_only_inside_cell,
                    episodic_memory_file, step):
    '''
    Return: selection, R_min
    '''
    # order system and environment atoms
    for n in range(n_structures):
        if selection[n]:
            order = np.arange(n_atoms[n])[atomic_classes[n] == 1]
            n_atoms_sys = len(order)
            order = np.concatenate((order, np.arange(n_atoms[n])[atomic_classes[n] == 2]))
            element = elements[n][order]
            position = positions[n][order]

            # wrap atoms into cell and for QM/MM align center of system atoms and center of cell
            if len(lattices[n]) > 0:
                position = np.linalg.solve(lattices[n].T, position.T).T
                if n_atoms_sys < n_atoms[n]:
                    position -= (np.sum(position[:n_atoms_sys], axis=0) / n_atoms_sys - 0.5)
                position %= 1.0
                position = np.dot(position, lattices[n])

            # determine minimal neighbor distances for each element pair
            for i in range(n_element_types_sys):
                for j in range(n_element_types):
                    ele_i = element[:n_atoms_sys] == element_types_sys[i]
                    ele_j = element == element_types[j]
                    if np.any(ele_i) and np.any(ele_j):
                        pos_i = position[:n_atoms_sys][ele_i]
                        pos_j = position[ele_j]
                        if len(lattices[n]) > 0 and not check_only_inside_cell:
                            pos_j = get_periodic_images(pos_j, lattices[n], len(pos_j))
                        for k in range(len(pos_i)):
                            R = np.sqrt(((pos_j - pos_i[k])**2).sum(axis=1))
                            if element_types_sys[i] == element_types[j]:
                                R[k] = np.inf
                            R = np.min(R)
                            if np.isfinite(R):
                                if R < min_atom_distances[i][j]:
                                    print('WARNING: Distance {0}-{1} is too small with {2} Angstrom'
                                          .format(element_types_sys[i], element_types[j], R),
                                          '(file: {0}, number: {1}).'
                                          .format(episodic_memory_file, step[n]))
                                    selection[n] = False
                                R_min[i][j].append(R)

    return selection, R_min


####################################################################################################

def get_periodic_images(positions, lattice, n_atoms):
    '''
    Return: positions_all
    '''
    # get adjacent periodic images (3x3x3 supercell)
    positions_all = (np.ones((27, n_atoms, 3)) * positions).reshape((27 * n_atoms, 3))
    positions_all[1 * n_atoms:10 * n_atoms] -= lattice[0]
    positions_all[18 * n_atoms:27 * n_atoms] += lattice[0]
    positions_all[1 * n_atoms:4 * n_atoms] -= lattice[1]
    positions_all[7 * n_atoms:10 * n_atoms] += lattice[1]
    positions_all[10 * n_atoms:13 * n_atoms] -= lattice[1]
    positions_all[15 * n_atoms:18 * n_atoms] += lattice[1]
    positions_all[18 * n_atoms:21 * n_atoms] -= lattice[1]
    positions_all[24 * n_atoms:27 * n_atoms] += lattice[1]
    for i in range(1, 13, 3):
        positions_all[i * n_atoms:(i + 1) * n_atoms] -= lattice[2]
        positions_all[(i + 2) * n_atoms:(i + 3) * n_atoms] += lattice[2]
    positions_all[13 * n_atoms:14 * n_atoms] -= lattice[2]
    positions_all[14 * n_atoms:15 * n_atoms] += lattice[2]
    for i in range(15, 27, 3):
        positions_all[i * n_atoms:(i + 1) * n_atoms] -= lattice[2]
        positions_all[(i + 2) * n_atoms:(i + 3) * n_atoms] += lattice[2]

    return positions_all


###################################################################################################

def write_prediction(prediction_file, prediction_format, elements, positions, lattices,
                     atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms,
                     selection, mode, counter, shift_center_to_origin):
    '''
    Implementation: inputdata

    Output: Prediction file including energies and forces
    '''
    # implemented prediction formats
    prediction_format_list = ['inputdata']

    # create prediction directory if it does not exist
    Path(prediction_file).parent.mkdir(parents=True, exist_ok=True)

    # write inputdata file
    if prediction_format == 'inputdata':
        write_inputdata(prediction_file, elements, positions, lattices, atomic_classes,
                        atomic_charges, energy, forces, n_structures, n_atoms, selection, mode,
                        counter, shift_center_to_origin)

    # not implemented prediction format
    else:
        print('ERROR: Prediction format {0} is not yet implemented.'.format(prediction_format),
              '\nPlease use one of the following formats:')
        for pre_format in prediction_format_list:
            print('{0}'.format(pre_format))
        sys.exit()


####################################################################################################

def write_inputdata(inputdata_file, elements, positions, lattices, atomic_classes, atomic_charges,
                    energy, forces, n_structures, n_atoms, selection, mode='w', counter=1,
                    shift_center_to_origin=False):
    '''
    Output: inputdata file
    '''
    # write inputdata file
    with open(inputdata_file, mode, encoding='utf-8') as f:
        for n in range(n_structures):
            if selection[n]:
                f.write('begin\n')
                f.write('comment number {0}\n'.format(counter))
                if len(lattices[n]) > 0:
                    for i in range(3):
                        f.write('lattice {0:>10.6f} {1:>10.6f} {2:>10.6f}\n'
                                .format(round(lattices[n][i][0] / Bohr2Angstrom, 6),
                                        round(lattices[n][i][1] / Bohr2Angstrom, 6),
                                        round(lattices[n][i][2] / Bohr2Angstrom, 6)))
                element = elements[n]
                position = positions[n] / Bohr2Angstrom
                if shift_center_to_origin:
                    position -= np.mean(position, axis=0)
                atomic_class = atomic_classes[n].astype(float)
                atomic_charge = atomic_charges[n]
                force = forces[n] / Hartree2eV * Bohr2Angstrom
                for i in range(n_atoms[n]):
                    f.write('atom {0:>10.6f} {1:>10.6f} {2:>10.6f} {3:2} {4:3.1f} {5:>6.3f} '
                            .format(round(position[i][0], 6), round(position[i][1], 6),
                                    round(position[i][2], 6), element[i], atomic_class[i],
                                    round(atomic_charge[i], 3)))
                    f.write('{0:>10.6f} {1:>10.6f} {2:>10.6f}\n'.format(
                        round(force[i][0], 6), round(force[i][1], 6), round(force[i][2], 6)))
                f.write('energy {0:.8f}\ncharge 0.0\nend\n'.format(
                    round(energy[n] / Hartree2eV, 8)))
                counter += 1


####################################################################################################

def plot_atom_distances(R_min, element_types, n_element_types, element_types_sys,
                        n_element_types_sys, resolution, x_lim, latex, save, output_name,
                        output_type):
    '''
    Output: plot of the minimal interatomic distances for each element combination
    '''
    # get minimal and maximal R_min
    R_min_min = []
    R_min_max = []
    for i in range(n_element_types_sys):
        for j in range(n_element_types):
            if len(R_min[i][j]) > 0:
                R_min_min.append(np.min(np.array(R_min[i][j])))
                R_min_max.append(np.max(np.array(R_min[i][j])))
    R_min_min = np.min(np.array(R_min_min))
    R_min_max = np.max(np.array(R_min_max))
    bins = int((R_min_max - R_min_min) / resolution + 0.999999)

    # get labels
    if latex:
        labels = [r'$R_{ij}^\mathrm{min}\,/\,\mathrm{\AA}$', r'$N$']
    else:
        labels = ['R_ij^min / Ang', 'N']

    # create figure
    for i in range(n_element_types_sys):
        for j in range(n_element_types):
            if len(R_min[i][j]) > 0:
                fig = plt.figure(figsize=(10, 6), facecolor='white')
                ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

                # get label
                if latex:
                    label = r'$\mathrm{' + element_types_sys[i] + '-' + element_types[j] + r'}$'
                else:
                    label = element_types_sys[i] + '-' + element_types[j]

                # plot histogram
                hist, bin_edges = np.histogram(np.array(R_min[i][j]), bins=bins,
                                               range=(R_min_min, R_min_max))
                ax.stairs(hist, bin_edges, color=red, label=label)

                # set axis properties
                ax.set_xlabel(labels[0], fontsize=medium_fontsize)
                ax.set_ylabel(labels[1], fontsize=medium_fontsize)
#                ax.set_xlim(0.0, 1.01 * R_min_max)
                ax.set_xlim(x_lim[0], x_lim[1])
                ax.set_ylim(0.0, 1.01 * np.max(hist))
                ax.grid(linewidth=1.5)
                ax.legend(loc=1, ncol=1, columnspacing=0.75, numpoints=1, handlelength=1,
                          handletextpad=0.5, fancybox=False, fontsize=medium_fontsize)
                fig.tight_layout(rect=(-0.0375, -0.06, 1.0375, 1.06))

                # save figure
                if save:
                    if output_type == 'pdf':
                        fig.savefig(output_name + '_' + element_types_sys[i] + '-' + element_types[j]
                                    + '.' + output_type)
                    elif output_type == 'png':
                        fig.savefig(output_name + '_' + element_types_sys[i] + '-' + element_types[j]
                                    + '.' + output_type, dpi=300)
                    else:
                        print(f'WARNING: Output type {output_type} is not implemented.\n'
                              "Please use output types 'pdf' or 'png'.\n"
                              'No file has been written.\n')


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018

# Create postprocessed active learning output file
with open(episodic_memory_file_new, 'w', encoding='utf-8') as f:
    f.write('')

# Initialize R_min
n_element_types = len(element_types)
n_element_types_sys = len(element_types_sys)
R_min = []
for i in range(n_element_types_sys):
    R_min.append([])
    for j in range(n_element_types):
        R_min[-1].append([])

# Read active learning input files
counter = 1
for episodic_memory_file in episodic_memory_files:
    elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, n_structures, \
        n_atoms, step = read_episodic_memory(episodic_memory_file, episodic_memory_format)

# Get selection based on steps
    selection = get_selection(step, n_structures, max_structures_per_file, min_step_separation,
                              exclude_first)

# Check interatomic distances
    selection, R_min = check_distances(
        elements, positions, lattices, atomic_classes, n_structures, n_atoms, selection, R_min,
        element_types, n_element_types, element_types_sys, n_element_types_sys, min_atom_distances,
        check_only_inside_cell, episodic_memory_file, step)
    print('File {0}: {1}.'.format(episodic_memory_file, step[selection]))

# Write active learning output file
    write_prediction(
        episodic_memory_file_new, episodic_memory_format, elements, positions, lattices,
        atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms, selection, 'a',
        counter, shift_center_to_origin)
    counter += np.sum(selection.astype(int))

# Plot R_min
if plot:
    plot_atom_distances(
        R_min, element_types, n_element_types, element_types_sys, n_element_types_sys, resolution,
        x_lim, latex, save, output_name, output_type)
    plt.show()
