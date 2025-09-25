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
|\/\/\/\/\/\/\/\/\/\/\/\  Conversion of Scine Database to RuNNer inputdata  /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# The current implementation works only for non-periodic systems.

# Input and output settings
# IP address of the Mongo database
# value: string
database_ip = '172.31.55.181'
# port of the Mongo database
# value: integer
database_port = 27017
# name of the Mongo database
# value: string
database_name = 'SN2_B'
# format of the episodic memory output file
# value: 'inputdata'
episodic_memory_format = 'inputdata'
# path/name of the episodic memory output file
# value: string
episodic_memory_file = 'input.data_B'

# Selection settings
# mode of reading either pure QM, QM/MM, QM/QM/MM, MM electrostatics between QM and MM data, or MM/MM data
# value: 'QM', 'QMMM', 'QMQMMM', 'MM_elec', 'MMMM'
mode = 'QM'
# method of calculations
# value: string
method = 'PBE'
# total charge of the structures/QM region
# value: integer
charge = -1
# multiplicity of the structures/QM region
# value: integer
multiplicity = 1
# labels of the structures
# value: list of strings
structure_labels = ['user_optimized',
                    'minimum_optimized',
                    'complex_optimized',
                    'ts_optimized',
                    'minimum_guess',
                    'ts_guess',
                    'elementary_step_optimized',
                    'reactive_complex_scanned']
# structure_labels = ['user_guess']
# substring in the comment of the structure
# value: string
comment = ''
# cutoff radius for MM environment (no cutoff is applied for R_c <= 0.0)
# value: float
R_c = 0.0
# screening radius of MM electrostatic interactions (no cutoff is applied for R_s <= 0.0)
# value: float
R_s = 0.0
# screening bump function parameter
# value: float
eta = 1.0
# enable appending the episodic memory file instead of (over)writing this file
# value: bool
append_episodic_memory = False

####################################################################################################

####################################################################################################

from os import path
from pathlib import Path
import json
import sys
import numpy as np
import scine_database as db


####################################################################################################

####################################################################################################

def check_settings():
    '''
    Implementation: bool: append_episodic_memory
                    int: database_port, charge, multiplicity
                    float: R_c, R_s, eta
                    string: database_ip, database_name, episodic_memory_file, method, comment
                    list: structure_labels
    '''
    # check boolean settings
    if not isinstance(append_episodic_memory, bool):
        sys.exit('ERROR: append_episodic_memory has to be of type int instead of {0}.'.format(
            append_episodic_memory.__class__.__name__))

    # check integer settings
    if not isinstance(database_port, int):
        sys.exit('ERROR: database_port has to be of type int instead of {0}.'.format(
            database_port.__class__.__name__))

    if not isinstance(charge, int):
        sys.exit('ERROR: charge has to be of type int instead of {0}.'.format(
            charge.__class__.__name__))

    if not isinstance(multiplicity, int):
        sys.exit('ERROR: multiplicity has to be of type int instead of {0}.'.format(
            multiplicity.__class__.__name__))

    # check string settings
    if not isinstance(database_ip, str):
        sys.exit('ERROR: database_ip has to be of type str instead of {0}.'.format(
            database_ip.__class__.__name__))

    if not isinstance(database_name, str):
        sys.exit('ERROR: database_name has to be of type str instead of {0}.'.format(
            database_name.__class__.__name__))

    if not isinstance(episodic_memory_file, str):
        sys.exit('ERROR: episodic_memory_file has to be of type str instead of {0}.'.format(
            episodic_memory_file.__class__.__name__))

    if not isinstance(method, str):
        sys.exit('ERROR: method has to be of type str instead of {0}.'.format(
            method.__class__.__name__))

    if not isinstance(comment, str):
        sys.exit('ERROR: comment has to be of type str instead of {0}.'.format(
            comment.__class__.__name__))

    # check float settings
    if not isinstance(R_c, float):
        sys.exit('ERROR: R_c has to be of type float instead of {0}.'.format(
            R_c.__class__.__name__))

    if not isinstance(R_s, float):
        sys.exit('ERROR: R_s has to be of type float instead of {0}.'.format(
            R_s.__class__.__name__))

    if not isinstance(eta, float):
        sys.exit('ERROR: eta has to be of type float instead of {0}.'.format(
            eta.__class__.__name__))

    # check list settings
    if not isinstance(structure_labels, list):
        sys.exit('ERROR: structure_labels has to be of type list instead of {0}.'.format(
            structure_labels.__class__.__name__))
    else:
        for i in structure_labels:
            if not isinstance(i, str):
                sys.exit('ERROR: List entries of structure_labels have to be of type str '
                         'instead of {0}.'.format(i.__class__.__name__))


####################################################################################################

def get_structure_id(episodic_memory_format, episodic_memory_file):
    '''
    Implementation: inputdata

    Return: structure_id
    '''
    # implemented file formats
    episodic_memory_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(episodic_memory_file):
        sys.exit('ERROR: Episodic memory file {0} does not exist.'.format(episodic_memory_file)
                 + '\nEither episodic_memory_file or append_episodic_memory is set incorrectly.')

    # read file format inputdata
    if episodic_memory_format == 'inputdata':
        structure_id = read_structure_id(episodic_memory_file)

    # not implemented file format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()

    return structure_id


####################################################################################################

def read_structure_id(episodic_memory_file):
    '''
    Return: structure_id
    '''
    # initialize variables
    structure_id = []
    n_structures = 0
    N = None

    # read and order data
    with open(episodic_memory_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                line = line.split()
                # get structure ID
                if line[0] == 'comment':
                    if line[1] == 'structure_id':
                        if N is None:
                            N = line[2]
                        else:
                            sys.exit('ERROR: Structure ID is provided more than once for a single '
                                     'structure.')
                # append structure ID
                elif line[0] == 'end':
                    if N is not None:
                        structure_id.append(N)
                    n_structures += 1
                    N = None

    # check of structure IDs are provided for all structures
    if len(structure_id) != n_structures:
        sys.exit('ERROR: Structure IDs are not provided for all structures.')

    return structure_id


####################################################################################################

def read_scine_database(database_ip, database_port, database_name, mode, method, charge,
                        multiplicity, structure_labels, comment, R_c, R_s, eta, structure_id_old):
    '''
    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, positions, atomic_classes, atomic_charges, energy, forces, n_structures,
            n_atoms, structure_id, structure_label
    '''

    # connect to the database
    manager = db.Manager()
    credentials = db.Credentials(database_ip, database_port, database_name)
    manager.set_credentials(credentials)
    manager.connect()

    # check if structures collection is available
    if not manager.has_collection('structures'):
        sys.exit('ERROR: Structures collection is not available in database {0} (IP: {1}, Port: {2}).'.format(
            database_name, database_ip, database_port))

    # get collections
    collection_structures = manager.get_collection('structures')
    collection_properties = manager.get_collection('properties')

    # initialize lists
    structure_id = []
    structure_label = []
    elements = []
    positions = []
    energy = []
    forces = []
    atomic_classes = []
    atomic_charges = []
    n_atoms = []
    if mode != 'QM':
        n_atoms_sys = []

    # get property strings
    if mode == 'QM':
        energy_str = 'electronic_energy'
        gradients_str = 'gradients'
    elif mode == 'QMMM':
        energy_str = 'qm_energy'
        gradients_str = 'qm_gradients'
    elif mode == 'QMQMMM':
        energy_str = 'qm_energy'
    elif mode == 'MMMM':
        energy_str = 'electronic_energy'
        gradients_str = 'gradients'
    elif mode == 'MM_elec':
        energy_str = 'qm_energy'
    else:
        print('ERROR: Mode {0} is not yet implemented.'.format(mode),
              '\nPlease use one of the following modes:')
        for m in ('QM', 'QMMM', 'QMQMMM', 'MM_elec', 'MMMM'):
            print('{0}'.format(m))
        sys.exit()

    # get MM atomic charges
    if mode != 'QM':
        selection = {'label': 'user_guess'}
        structure = collection_structures.get_one_structure(json.dumps(selection))
        atomic_charges_id = structure.get_property('mm_charges')
        q = db.VectorProperty(atomic_charges_id, collection_properties)

    # get structures and their properties
    if len(structure_labels) == 1:
        selection = {'$and': [{'charge': charge},
                              {'multiplicity': multiplicity},
                              {'label': structure_labels[0]}]}
    else:
        selection = {'$and': [{'charge': charge},
                              {'multiplicity': multiplicity}]}
    for structure in collection_structures.iterate_structures(json.dumps(selection)):
        structure.link(collection_structures)

        # check structure id
        if structure.has_original():
            original_id = structure.get_original()
            if original_id in structure_id:
                continue
        else:
            original_id = structure.get_id()
        if original_id in structure_id_old:
            continue

        # check structure label
        label = structure.get_label().name.lower()
        if label not in structure_labels:
            continue

        # check structure comment
        structure_comment = structure.get_comment()
        if comment not in structure_comment:
            continue

        # check energy
        energy_ids = structure.get_properties(energy_str)
        if len(energy_ids) <= 0:
            print('WARNING: Structure {0} has been omitted due to missing energy.'.format(
                structure.get_id()))
            continue
        if mode != 'MM_elec':
            for energy_id in energy_ids:
                E = db.NumberProperty(energy_id, collection_properties)
                E_method = E.get_model().method
                if E_method == method:
                    break
            if E_method != method:
                print('WARNING: Structure {0} has been omitted due to missing energy of method {1}.'.format(
                    structure.get_id(), method))
                continue

        # check forces
        if mode not in ('QMQMMM', 'MM_elec'):
            gradients_ids = structure.get_properties(gradients_str)
            if len(gradients_ids) <= 0:
                print('WARNING: Structure {0} has been omitted due to missing gradients.'.format(
                    structure.get_id()))
                continue
            for gradients_id in gradients_ids:
                g = db.DenseMatrixProperty(gradients_id, collection_properties)
                g_method = g.get_model().method
                if g_method == method:
                    break
            if g_method != method:
                print('WARNING: Structure {0} has been omitted due to missing gradients of method {1}.'.format(
                    structure.get_id(), method))
                continue

        # check atomic charges
        if mode == 'QM':
            atomic_charges_ids = structure.get_properties('atomic_charges')
            if len(atomic_charges_ids) <= 0:
                print('WARNING: Structure {0} has been omitted due to missing atomic charges.'.format(
                    structure.get_id()))
                continue
            for atomic_charges_id in atomic_charges_ids:
                q = db.VectorProperty(atomic_charges_id, collection_properties)
                q_method = q.get_model().method
                if q_method == method:
                    break
            if q_method != method:
                print('WARNING: Structure {0} has been omitted due to missing atomic charges of method {1}.'.format(
                    structure.get_id(), method))
                continue

        # get structure id and label
        structure_id.append(original_id)
        structure_label.append(label)

        # get elements, positions, and number of atoms
        if mode == 'MMMM':
            structure = collection_structures.get_structure(original_id)
        atoms = structure.get_atoms()
        elements.append(np.array(atoms.elements).astype(str))
        positions.append(atoms.positions * Bohr2Angstrom)
        n_atoms.append(len(elements[-1]))

        # get energy and forces
        if mode != 'MM_elec':
            energy.append(E.get_data() * Hartree2eV)
        else:
            energy.append(0.0)
        if mode in ('QM', 'QMMM'):
            forces.append(-g.get_data() * Hartree2eV / Bohr2Angstrom)
        else:
            forces.append(np.zeros((n_atoms[-1], 3)))

        # get atomic classes and charges
        if mode != 'QM':
            qm_atoms_id = structure.get_property('qm_atoms')
            indices = db.VectorProperty(qm_atoms_id, collection_properties)
            atomic_class = 2 * np.ones(n_atoms[-1], dtype=int)
            atomic_class[(indices.get_data() + 1e-6).astype(int)] = 1
            atomic_classes.append(atomic_class)
        else:
            atomic_classes.append(np.ones(n_atoms[-1], dtype=int))
        atomic_charges.append(q.get_data())

        # order atoms by atomic type
        if mode != 'QM':
            order_QM = np.arange(n_atoms[-1])[atomic_classes[-1] == 1]
            order = np.concatenate((order_QM, np.arange(n_atoms[-1])[atomic_classes[-1] == 2]))
            elements[-1] = elements[-1][order]
            positions[-1] = positions[-1][order]
            atomic_classes[-1] = atomic_classes[-1][order]
            atomic_charges[-1] = atomic_charges[-1][order]
            forces[-1] = forces[-1][order]
            n_atoms_sys.append(len(order_QM))

            # get forces
            if mode == 'MMMM':
                forces[-1][:n_atoms_sys[-1]] = -g.get_data() * Hartree2eV / Bohr2Angstrom

            # calculate MM electrostatic interaction between mixed QM-MM pairs
            if mode == 'MM_elec':
                for i in range(n_atoms_sys[-1]):
                    R_ = positions[-1][n_atoms_sys[-1]:] - positions[-1][i]
                    R = np.sqrt((R_**2).sum(axis=1))
                    x = atomic_charges[-1][n_atoms_sys[-1]:] * atomic_charges[-1][i] / R
                    y = -(x / R**2) * R_.T
                    if R_s > 0.0:
                        R = np.clip(R, None, R_s - 1e-12)
                        z = 1.0 - (R / R_s)**2
                        screening = -np.exp(eta - eta / z)
                        dscreening = screening * ((-2.0 * eta / R_s**2) * R / z**2)
                        screening += 1.0
                        y = y * screening + x * dscreening * R_.T / R
                        energy[-1] += (x * screening).sum()
                    else:
                        energy[-1] += x.sum()
                    y = y.T
                    forces[-1][n_atoms_sys[-1]:] -= y
                    forces[-1][i] += y.sum(axis=0)
                energy[-1] *= Hartree2eV * Bohr2Angstrom
                forces[-1] *= Hartree2eV * Bohr2Angstrom

            # reduce MM region
            if R_c > 0.0:
                active_atom = np.zeros(n_atoms[-1], dtype=int)
                active_atom[:n_atoms_sys[-1]] = 1
                for i in range(n_atoms_sys[-1]):
                    active_atom[n_atoms_sys[-1]:] += 1 * np.less(np.sqrt(((
                        positions[-1][n_atoms_sys[-1]:] - positions[-1][i])**2).sum(axis=1)), R_c)
                active_atom = np.greater(active_atom, 0)
                elements[-1] = elements[-1][active_atom]
                positions[-1] = positions[-1][active_atom]
                atomic_classes[-1] = atomic_classes[-1][active_atom]
                atomic_charges[-1] = atomic_charges[-1][active_atom]
                forces[-1] = forces[-1][active_atom]
                n_atoms[-1] = len(elements[-1])

    # get number of structures
    n_structures = len(energy)

    return elements, positions, atomic_classes, atomic_charges, energy, forces, n_structures, \
        n_atoms, structure_id, structure_label


####################################################################################################

def write_episodic_memory(episodic_memory_file, episodic_memory_format, elements, positions,
                          atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms,
                          structure_id, structure_label, charge, multiplicity, counter):
    '''
    Implementation: inputdata

    Output: Episodic memory file including energies and forces
    '''
    # implemented episodic memory formats
    episodic_memory_format_list = ['inputdata']

    # get mode and create episodic memory directory if it does not exist
    if counter > 0:
        mode = 'a'
    else:
        Path(episodic_memory_file).parent.mkdir(parents=True, exist_ok=True)
        mode = 'w'

    # write inputdata file
    if episodic_memory_format == 'inputdata':
        write_inputdata(episodic_memory_file, elements, positions, atomic_classes, atomic_charges,
                        energy, forces, n_structures, n_atoms, structure_id, structure_label, charge,
                        multiplicity, mode, counter + 1)

    # not implemented episodic memory format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()


####################################################################################################

def write_inputdata(inputdata_file, elements, positions, atomic_classes, atomic_charges, energy,
                    forces, n_structures, n_atoms, structure_id, structure_label, charge,
                    multiplicity, mode='w', counter=1):
    '''
    Output: inputdata file
    '''
    # write inputdata file
    with open(inputdata_file, mode, encoding='utf-8') as f:
        for n in range(n_structures):
            f.write('begin\n')
            f.write('comment number {0}\n'.format(counter))
            if structure_id:
                f.write('comment structure_id {0}\n'.format(structure_id[n]))
            if structure_label:
                f.write('comment structure_label {0}\n'.format(structure_label[n]))
            f.write('comment global {0} {1}\n'.format(charge, multiplicity))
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
            f.write('energy {0:.8f}\ncharge {1}\nend\n'.format(
                round(energy[n] / Hartree2eV, 8), round(float(charge), 4)))
            counter += 1


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018

# Check settings
check_settings()

# Get previous structure IDs if episodic memory file shall be appended
if append_episodic_memory:
    structure_id_old = get_structure_id(episodic_memory_format, episodic_memory_file)
else:
    structure_id_old = []

# Read Scine database
elements, positions, atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms, \
    structure_id, structure_label = read_scine_database(
        database_ip, database_port, database_name, mode, method, charge, multiplicity,
        structure_labels, comment, R_c, R_s, eta, structure_id_old)

# Write episodic memory
write_episodic_memory(
    episodic_memory_file, episodic_memory_format, elements, positions, atomic_classes,
    atomic_charges, energy, forces, n_structures, n_atoms, structure_id, structure_label, charge,
    multiplicity, len(structure_id_old))
