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
|\/\/\/\/\/\/\/\/\/\/\/\          Preparation of Transfer Learning          /\/\/\/\/\/\/\/\/\/\/\/|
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
# path/name of the episodic memory input file
# value: string
episodic_memory_file = 'input.data_accurate_raw'
# path/name of the reference episodic memory input file
# value: string
episodic_memory_file_ref = 'input.data_ref'
# type of the supplemental potential
# value: 'element_energy'
supplemental_potential_type = 'element_energy'
# path/name of the supplemental potential input file
# value: string
supplemental_potential_file = 'element_energy-ref.dat'
# path/name of the episodic memory output file
# value: string
episodic_memory_file_new = 'input.data_accurate'
# path/name of the supplemental potential output file
# value: string
supplemental_potential_file_new = 'element_energy-accurate.dat'

# Selection settings
# enable using of reference forces
# value: boolean
old_forces = True

####################################################################################################

####################################################################################################

from os import path
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np
from scipy.stats import rankdata   # type: ignore


####################################################################################################

####################################################################################################

def read_episodic_memory(episodic_memory_file, episodic_memory_format):
    '''
    Implementation: inputdata

    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms, name, structure_id, structure_label
    '''
    # implemented file formats
    episodic_memory_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(episodic_memory_file):
        sys.exit('ERROR: Episodic memory file {0} does not exist.'.format(episodic_memory_file))

    # read file format inputdata
    if episodic_memory_format == 'inputdata':
        elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
            n_structures, n_atoms, name, structure_id, structure_label = read_inputdata(
                episodic_memory_file)

    # not implemented file format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms, name, structure_id, structure_label


####################################################################################################

def read_inputdata(episodic_memory_file):
    '''
    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms, name, structure_id, structure_label
    '''
    # initialize lists
    elements = []
    positions = []
    lattices = []
    atomic_classes = []
    atomic_charges = []
    energy = []
    forces = []
    name = []
    structure_id = []
    structure_label = []
    element = []
    position = []
    lattice = []
    force = []
    atomic_class = []
    atomic_charge = []

    # read data
    with open(episodic_memory_file, encoding='utf-8') as f:
        data = [line.strip().split() for line in f.readlines() if line.strip() and not line.startswith('#')]

    # order data
    E = None
    N = None
    I = None
    L = None
    for line in data:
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
            if line[1] == 'name':
                if N is None:
                    N = line[2]
                else:
                    sys.exit('ERROR: Name is provided more than once for a single structure.')
            elif line[1] == 'structure_id':
                if I is None:
                    I = line[2]
                else:
                    sys.exit('ERROR: Structure ID is provided more than once for a single structure.')
            elif line[1] == 'structure_label':
                if L is None:
                    L = line[2]
                else:
                    sys.exit('ERROR: Structure label is provided more than once for a single structure.')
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
            if N is not None:
                name.append(N)
            if I is not None:
                structure_id.append(I)
            if L is not None:
                structure_label.append(L)
            # empty structure lists and reset E, N, I, and L to None
            element = []
            position = []
            lattice = []
            atomic_class = []
            atomic_charge = []
            force = []
            E = None
            N = None
            I = None
            L = None

    # get number of structures and atoms per structure
    n_structures = len(energy)
    n_atoms = np.array([len(structure) for structure in elements])

    # check if name, structure_id, and structure_label are provided for all or zero structures
    n_names = len(name)
    n_structure_ids = len(structure_id)
    n_structure_labels = len(structure_label)
    if n_names not in (0, n_structures):
        sys.exit('ERROR: Names have to be provided for all or zero structures.')
    if n_structure_ids not in (0, n_structures):
        sys.exit('ERROR: Structure IDs have to be provided for all or zero structures.')
    if n_structure_labels not in (0, n_structures):
        sys.exit('ERROR: Structure labels have to be provided for all or zero structures.')

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms, name, structure_id, structure_label


###################################################################################################

def read_supplemental_potential(supplemental_potential_file, supplemental_potential_type):
    '''
    Implementation: element_energy

    Return: element_energy
    '''
    # implemented file formats
    supplemental_potential_type_list = ['element_energy']

    # check existance of file
    if not path.isfile(supplemental_potential_file):
        sys.exit('ERROR: Supplemental potential file {0} does not exist.'.format(
            supplemental_potential_file))

    # read file format element_energy
    if supplemental_potential_type == 'element_energy':
        element_energy = read_element_energy(supplemental_potential_file)

    # not implemented file format
    else:
        print('ERROR: Reading of supplemental potential type {0} is not yet implemented.'
              .format(supplemental_potential_type),
              '\nPlease use one of the following types:')
        for sup_pot_type in supplemental_potential_type_list:
            print('{0}'.format(sup_pot_type))
        sys.exit()

    return element_energy


####################################################################################################

def read_element_energy(supplemental_potential_file):
    '''
    File format: [element] [E_atomic in E_h]

    Return: element_energy
    '''
    # read data
    with open(supplemental_potential_file, encoding='utf-8') as f:
        data = [line.strip().split() for line in f.readlines() if line.strip() and not line.startswith('#')]

    # order data
    element_energy = {atom[0]: float(atom[1]) * Hartree2eV for atom in data}

    return element_energy


####################################################################################################

def calculate_atomic_contributions(operator, element_energy, elements, atomic_classes, energy,
                                   n_structures, n_atoms):
    '''
    Implementation: Addition ('+')
                    Subtraction ('-')

    Return: energy
    '''
    # implemented operators
    operator_list = ['+', '-']

    # prepare calculation according to operator +
    if operator == '+':
        factor = 1

    # prepare calculation according to operator -
    elif operator == '-':
        factor = -1

    # not implemented operator
    else:
        print('ERROR: Operator {0} is not yet implemented'.format(operator),
              'for handling of atomic contributions.',
              '\nPlease use one of the following operators:')
        for op in operator_list:
            print('{0}'.format(op))
        sys.exit()

    # calculate atomic contributions and apply the operation on the energy data
    for n in range(n_structures):
        energy[n] += (
            factor * np.sum(np.array([element_energy[elements[n][i]] for i in range(n_atoms[n])
                                      if atomic_classes[n][i] < 1.5])))

    return energy


####################################################################################################

def prepare_energy_forces(energy, energy_ref, forces, forces_ref, structure_id, structure_id_ref,
                          n_structures, n_structures_ref, old_forces):
    '''
    Return: energy_diff, forces, complete
    '''
    # check structure ids
    structure_id = np.array(structure_id)
    structure_id_ref = np.array(structure_id_ref)
    n_structure_ids = len(structure_id)
    n_structure_ids_ref = len(structure_id_ref)
    if n_structure_ids != n_structures or n_structure_ids_ref != n_structures_ref:
        sys.exit('ERROR: Structure IDs have to be provided for all structures.')
    if n_structure_ids != len(np.unique(structure_id)) or n_structure_ids_ref != len(np.unique(structure_id_ref)):
        sys.exit('ERROR: Structure IDs have to be unique for all structures.')

    # get energy differences and selected forces for structures with new and reference data
    energy_diff = deepcopy(energy)
    complete = []
    for n in range(n_structures):
        if structure_id[n] in structure_id_ref:
            j = np.argwhere(structure_id_ref == structure_id[n])[0][0]
            energy_diff[n] -= energy_ref[j]
            if old_forces:
                forces[n] = forces_ref[j]
            complete.append(True)
        else:
            print(f'Structure {structure_id[n]} is disregarded as it does not occur in',
                  f'{episodic_memory_file_ref}.')
            complete.append(False)

    return energy_diff, forces, complete


####################################################################################################

def calculate_transfer_element_energy(elements, atomic_classes, energy_diff, n_structures,
                                      complete):
    '''
    Return: element_energy_new
    '''
    # get system elements and element types for structures with new and reference data
    elements_sys = [elements[n][atomic_classes[n] < 1.5] for n in range(n_structures) if complete[n]]
    n_structures = len(elements_sys)
    n_atoms_sys = np.array([len(structure) for structure in elements_sys])
    element_types = np.unique([element for structure in elements_sys for element in structure])
    n_element_types = len(element_types)

    # create integer arrays for the elements of every structure
    elements_int_sys = []
    for n in range(n_structures):
        elements_int_sys.append(np.zeros(n_atoms_sys[n], dtype=int))
        for i in range(1, n_element_types):
            elements_int_sys[n][elements_sys[n] == element_types[i]] = i

    # determine stoichiometry
    if n_structures >= n_element_types:
        stoichiometry = np.zeros((n_structures, n_element_types), dtype=int)
        # determine unique stoichiometries
        for n in range(n_structures):
            indices, counts = np.unique(elements_int_sys[n], return_counts=True)
            stoichiometry[n][indices] = counts
        assignments = np.arange(n_element_types)
        # determine varied stoichiometries
        for ele_1 in range(n_element_types - 1):
            if assignments[ele_1] == ele_1:
                for ele_2 in range(ele_1 + 1, n_element_types):
                    if assignments[ele_2] == ele_2:
                        with np.errstate(divide='ignore'):
                            indices = np.unique((stoichiometry[:, [ele_1, ele_2]].T // np.gcd(
                                stoichiometry[:, ele_1], stoichiometry[:, ele_2])).T, axis=0)
                        if len(indices) == 1:
                            stoichiometry[:, ele_1] += stoichiometry[:, ele_2]
                            assignments[ele_2] = ele_1
        n_stoichiometry = n_element_types
        for ele in range(-1, -n_element_types - 1, -1):
            if assignments[ele] != n_element_types + ele:
                stoichiometry = np.delete(stoichiometry, n_element_types + ele, axis=1)
                n_stoichiometry -= 1
        assignments = rankdata(assignments, method='dense') - 1
    else:
        n_stoichiometry = 1

    # determine mean energy per atom
    energy_diff = np.array(energy_diff)[np.array(complete)]
    if n_stoichiometry > 1:
        energy_per_atom_mean = np.linalg.lstsq(stoichiometry, energy_diff, rcond=None)[0]
        energy_per_atom_mean = [energy_per_atom_mean[assignments[ele]] for ele in range(n_element_types)]
    else:
        energy_per_atom_mean = np.mean(energy_diff / n_atoms_sys)
        energy_per_atom_mean = [energy_per_atom_mean for ele in range(n_element_types)]

    # calculate transfer learning element energies
    element_energy_new = {element_types[i]: energy_per_atom_mean[i] for i in range(n_element_types)}

    return element_energy_new


####################################################################################################

def write_supplemental_potential(supplemental_potential_file, supplemental_potential_type,
                                 element_energy):
    '''
    Implementation: element_energy

    Output: Supplemental potential file including element energies
    '''
    # implemented supplemental potential types
    supplemental_potential_type_list = ['element_energy']

    # create supplemental potential directory if it does not exist
    Path(supplemental_potential_file).parent.mkdir(parents=True, exist_ok=True)

    # write element energy file
    if supplemental_potential_type == 'element_energy':
        write_element_energy(supplemental_potential_file, element_energy)

    # not implemented supplemental potential type
    else:
        print('ERROR: Supplemental potential type {0} is not yet implemented.'
              .format(supplemental_potential_type),
              '\nPlease use one of the following types:')
        for sup_pot_type in supplemental_potential_type_list:
            print('{0}'.format(sup_pot_type))
        sys.exit()


####################################################################################################

def write_element_energy(supplemental_potential_file, element_energy):
    '''
    Output: element energy file
    '''
    # write element energy file
    with open(supplemental_potential_file, 'w', encoding='utf-8') as f:
        for ele, E_atomic in element_energy.items():
            f.write('{0:2} {1:14.8f}\n'.format(ele, round(E_atomic / Hartree2eV, 8)))


####################################################################################################

def write_prediction(prediction_file, prediction_format, elements, positions, lattices,
                     atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms, name,
                     structure_id, structure_label, complete):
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
                        atomic_charges, energy, forces, n_structures, n_atoms, name, structure_id,
                        structure_label, complete)

    # not implemented prediction format
    else:
        print('ERROR: Prediction format {0} is not yet implemented.'.format(prediction_format),
              '\nPlease use one of the following formats:')
        for pre_format in prediction_format_list:
            print('{0}'.format(pre_format))
        sys.exit()


####################################################################################################

def write_inputdata(inputdata_file, elements, positions, lattices, atomic_classes, atomic_charges,
                    energy, forces, n_structures, n_atoms, name, structure_id, structure_label,
                    complete, counter=1):
    '''
    Output: inputdata file
    '''
    # write inputdata file
    with open(inputdata_file, 'w', encoding='utf-8') as f:
        for n in range(n_structures):
            if complete[n]:
                f.write('begin\n')
                f.write('comment number {0}\n'.format(counter))
                if name:
                    f.write('comment name {0}\n'.format(name[n]))
                if len(structure_id) > 0:
                    f.write('comment structure_id transfer_learning_{0}\n'.format(structure_id[n]))
                if structure_label:
                    f.write('comment structure_label {0}\n'.format(structure_label[n]))
                if len(lattices[n]) > 0:
                    for i in range(3):
                        f.write('lattice {0:>10.6f} {1:>10.6f} {2:>10.6f}\n'
                                .format(round(lattices[n][i][0] / Bohr2Angstrom, 6),
                                        round(lattices[n][i][1] / Bohr2Angstrom, 6),
                                        round(lattices[n][i][2] / Bohr2Angstrom, 6)))
                element = elements[n]
                position = positions[n] / Bohr2Angstrom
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

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018

# Read episodic memories
elements_ref, positions, lattices, atomic_classes_ref, atomic_charges, energy_ref, forces_ref, \
    n_structures_ref, n_atoms_ref, name, structure_id_ref, structure_label = read_episodic_memory(
        episodic_memory_file_ref, episodic_memory_format)
elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
    n_structures, n_atoms, name, structure_id, structure_label = read_episodic_memory(
        episodic_memory_file, episodic_memory_format)

# Read supplemental potential
element_energy = read_supplemental_potential(
    supplemental_potential_file, supplemental_potential_type)

# Subtract atomic energies in episodic memory reference data
energy_ref = calculate_atomic_contributions(
    '-', element_energy, elements_ref, atomic_classes_ref, energy_ref, n_structures_ref,
    n_atoms_ref)

# Get energy difference, selected forces, and structures with new and reference data
energy_diff, forces, complete = prepare_energy_forces(
    energy, energy_ref, forces, forces_ref, structure_id, structure_id_ref, n_structures,
    n_structures_ref, old_forces)

# Calculate transfer learning element energies
element_energy_new = calculate_transfer_element_energy(
    elements, atomic_classes, energy_diff, n_structures, complete)

# Write supplemental potential
write_supplemental_potential(supplemental_potential_file_new, supplemental_potential_type,
                             element_energy_new)

# Write prediction
write_prediction(
    episodic_memory_file_new, episodic_memory_format, elements, positions, lattices,
    atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms, name, structure_id,
    structure_label, complete)
