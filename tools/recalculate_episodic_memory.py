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
|\/\/\/\/\/\/\/\/\/\/\/\          Recalculation of Episodic Memory          /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# The current implementation includes the following methods:
# ...lMLP... (name of generalization setting file, which has to include the substring 'lMLP'),
# ANI2x, ANI1ccx, ANI1x,
# M3GNet-MP-2021.2.8-PES, M3GNet-MP-2021.2.8-DIRECT-PES,
# MACE-MP_large, MACE-MP_medium, MACE-MP_small, MACE-OFF_large, MACE-OFF_medium, MACE-OFF_small.

# Input and output settings
# format of the episodic memory input file
# value: 'inputdata'
episodic_memory_format = 'inputdata'
# path/name of the episodic memory input file
# value: string
episodic_memory_file = '../examples/episodic_memory/input.data_B'
# format of the prediction output file
# value: 'inputdata'
prediction_format = 'inputdata'
# path/name of the prediction output file
# value: string
prediction_file = 'input.data_M3GNet-MP-2021.2.8-PES'

# Method and comparison settings
# method used for recalculation
# value: '...lMLP...', 'ANI...', 'M3GNet...', 'MACE...'
method = 'M3GNet-MP-2021.2.8-PES'
# enable comparison of energy and forces with reference
# value: boolean (recommended: True)
comparison = True

####################################################################################################

####################################################################################################

from os import path
from pathlib import Path
import sys
import warnings
import numpy as np
import torch
from scipy.stats import rankdata
from ase import Atoms
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='cuaev not installed')
    warnings.filterwarnings(
        'ignore', message='Dependency not satisfied, torchani.data will not be available')
    from torchani.models import ANI2x, ANI1x, ANI1ccx
import matgl
from matgl.ext.ase import M3GNetCalculator
from mace.calculators import mace_mp, mace_off
import lmlp


####################################################################################################

####################################################################################################

def get_atomic_numbers():
    '''
    Implementation: H to Xe

    Return: atomic_numbers
    '''
    # implemented chemical elements
    atomic_numbers = {'H':   1, 'He':  2, 'Li':  3, 'Be':  4, 'B':   5, 'C':   6,
                      'N':   7, 'O':   8, 'F':   9, 'Ne': 10, 'Na': 11, 'Mg': 12,
                      'Al': 13, 'Si': 14, 'P':  15, 'S':  16, 'Cl': 17, 'Ar': 18,
                      'K':  19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V':  23, 'Cr': 24,
                      'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30,
                      'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
                      'Rb': 37, 'Sr': 38, 'Y':  39, 'Zr': 40, 'Nb': 41, 'Mo': 42,
                      'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48,
                      'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I':  53, 'Xe': 54}

    return atomic_numbers


####################################################################################################

def check_settings():
    '''
    Implementation: string: episodic_memory_file, prediction_file
                    boolean: comparison
    '''
    # check string settings
    if not isinstance(episodic_memory_file, str):
        sys.exit('ERROR: episodic_memory_file has to be of type str instead of {0}.'.format(
            episodic_memory_file.__class__.__name__))

    if not isinstance(prediction_file, str):
        sys.exit('ERROR: prediction_file has to be of type str instead of {0}.'.format(
            prediction_file.__class__.__name__))

    # check boolean settings
    if not isinstance(comparison, bool):
        sys.exit('ERROR: comparison has to be of type bool instead of {0}.'.format(
            comparison.__class__.__name__))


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
            # empty structure lists and reset E and N to None
            if I is not None:
                structure_id.append(I)
            if L is not None:
                structure_label.append(L)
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


####################################################################################################

def calculate_energy_and_forces(method, elements, positions, lattices, atomic_classes,
                                atomic_charges, n_structures):
    '''
    Implementation: ...lMLP... (name of generalization setting file, which has to include the substring 'lMLP'),
                    ANI2x, ANI1ccx, ANI1x,
                    M3GNet-MP-2021.2.8-PES, M3GNet-MP-2021.2.8-DIRECT-PES,
                    MACE-MP_large, MACE-MP_medium, MACE-MP_small, MACE-OFF_large, MACE-OFF_medium,
                    MACE-OFF_small

    Return: energy, forces
    '''
    # implemented methods
    method_list = ['...lMLP...', 'ANI2x', 'ANI1ccx', 'ANI1x', 'M3GNet-MP-2021.2.8-PES',
                   'M3GNet-MP-2021.2.8-DIRECT-PES', 'MACE-MP_large', 'MACE-MP_medium',
                   'MACE-MP_small', 'MACE-OFF_large', 'MACE-OFF_medium', 'MACE-OFF_small']

    # lMLP calculation
    if 'lMLP' in method:
        energy, forces = calculator_lMLP(method, elements, positions, lattices, atomic_classes,
                                         atomic_charges, n_structures)

    # ANI machine learning potential calculation
    elif method in ['ANI2x', 'ANI1ccx', 'ANI1x']:
        energy, forces = calculator_ANI(method, elements, positions, n_structures)

    # M3GNet machine learning potential calculation
    elif method in ['M3GNet-MP-2021.2.8-PES', 'M3GNet-MP-2021.2.8-DIRECT-PES']:
        energy, forces = calculator_M3GNet(method, elements, positions, lattices, n_structures)

    # MACE machine learning potential calculation
    elif method in ['MACE-MP_large', 'MACE-MP_medium', 'MACE-MP_small', 'MACE-OFF_large',
                    'MACE-OFF_medium', 'MACE-OFF_small']:
        energy, forces = calculator_MACE(method, elements, positions, lattices, n_structures)

    # not implemented method
    else:
        print('ERROR: Method {0} is not yet implemented.'.format(method),
              '\nPlease use one of the following methods:')
        for met in method_list:
            print('{0}'.format(met))
        sys.exit()

    return energy, forces


####################################################################################################

def calculator_lMLP(method, elements, positions, lattices, atomic_classes, atomic_charges,
                    n_structures):
    '''
    Output unit: Energy: eV
                 Length: Angstrom

    Return: energy, forces
    '''
    # get model
    lMLP = lmlp.lMLP_calculator(method)

    # initialize lists
    energy = [None] * n_structures
    forces = [None] * n_structures

    # get energy and forces
    for n in range(n_structures):
        energy[n], forces[n] = lMLP.predict(elements[n], positions[n], lattices[n],
                                            atomic_classes[n], atomic_charges[n])

    return energy, forces


####################################################################################################

def calculator_ANI(method, elements, positions, n_structures):
    '''
    Output unit: Energy: eV
                 Length: Angstrom

    Return: energy, forces
    '''
    # get model
    if method == 'ANI2x':
        ANI = ANI2x(periodic_table_index=True)
    elif method == 'ANI1ccx':
        ANI = ANI1ccx(periodic_table_index=True)
    elif method == 'ANI1x':
        ANI = ANI1x(periodic_table_index=True)

    # get atomic numbers dictionary
    atomic_numbers = get_atomic_numbers()

    # initialize lists
    energy = []
    forces = []

    # get energy and forces
    for n in range(n_structures):
        # prepare model input
        atomic_number_torch = torch.tensor([[atomic_numbers[ele] for ele in elements[n]]])
        position_torch = torch.tensor(
            np.array([positions[n]]), requires_grad=True, dtype=torch.float32)
        # model evaluation
        energies = ANI((atomic_number_torch, position_torch)).energies
        energy.append(energies.item() * Hartree2eV)
        forces.append(-torch.autograd.grad(
            energies.sum(), position_torch)[0].squeeze().detach().numpy() * Hartree2eV)

    return energy, forces


####################################################################################################

def calculator_M3GNet(method, elements, positions, lattices, n_structures):
    '''
    Output unit: Energy: eV
                 Length: Angstrom

    Return: energy, forces
    '''
    # get model
    if method == 'M3GNet-MP-2021.2.8-PES':
        for fn in ('model.pt', 'state.pt', 'model.json'):
            matgl.utils.io.RemoteFile(
                f'https://github.com/materialsvirtuallab/matgl/raw/v{matgl.__version__}/'
                + f'pretrained_models/M3GNet-MP-2021.2.8-PES/{fn}')
        M3GNet = M3GNetCalculator(matgl.load_model(method))
    elif method == 'M3GNet-MP-2021.2.8-DIRECT-PES':
        for fn in ('model.pt', 'state.pt', 'model.json'):
            matgl.utils.io.RemoteFile(
                f'https://github.com/materialsvirtuallab/matgl/raw/v{matgl.__version__}'
                + f'/pretrained_models/M3GNet-MP-2021.2.8-DIRECT-PES/{fn}')
        M3GNet = M3GNetCalculator(matgl.load_model(method))

    # initialize lists
    energy = []
    forces = []

    # get energy and forces
    for n in range(n_structures):
        # prepare model input
        if len(lattices[n]) > 0:
            atoms = Atoms(elements[n], positions[n], cell=lattices[n], pbc=True)
        else:
            atoms = Atoms(elements[n], positions[n])
        atoms.calc = M3GNet
        # model evaluation
        energy.append(np.squeeze(atoms.get_potential_energy()))
        forces.append(atoms.get_forces())

    return energy, forces


####################################################################################################

def calculator_MACE(method, elements, positions, lattices, n_structures):
    '''
    Output unit: Energy: eV
                 Length: Angstrom

    Return: energy, forces
    '''
    # get model
    if method == 'MACE-MP_large':
        MACE = mace_mp(model='large', default_dtype='float32')
    elif method == 'MACE-MP_medium':
        MACE = mace_mp(model='medium', default_dtype='float32')
    elif method == 'MACE-MP_small':
        MACE = mace_mp(model='small', default_dtype='float32')
    elif method == 'MACE-OFF_large':
        MACE = mace_off(model='large', default_dtype='float32')
    elif method == 'MACE-OFF_medium':
        MACE = mace_off(model='medium', default_dtype='float32')
    elif method == 'MACE-OFF_small':
        MACE = mace_off(model='small', default_dtype='float32')

    # initialize lists
    energy = []
    forces = []

    # get energy and forces
    for n in range(n_structures):
        # prepare model input
        if len(lattices[n]) > 0:
            atoms = Atoms(elements[n], positions[n], cell=lattices[n], pbc=True)
        else:
            atoms = Atoms(elements[n], positions[n])
        atoms.calc = MACE
        # model evaluation
        energy.append(atoms.get_potential_energy())
        forces.append(atoms.get_forces())

    return energy, forces


####################################################################################################

def write_prediction(prediction_file, prediction_format, elements, positions, lattices,
                     atomic_classes, atomic_charges, energy, forces, n_structures, n_atoms, name,
                     structure_id, structure_label):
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
                        structure_label)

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
                    counter=1):
    '''
    Output: inputdata file
    '''
    # write inputdata file
    with open(inputdata_file, 'w', encoding='utf-8') as f:
        for n in range(n_structures):
            f.write('begin\n')
            f.write('comment number {0}\n'.format(counter))
            if name:
                f.write('comment name {0}\n'.format(name[n]))
            if structure_id:
                f.write('comment structure_id {0}\n'.format(structure_id[n]))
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
            f.write('energy {0:.8f}\ncharge 0.0\nend\n'.format(round(energy[n] / Hartree2eV, 8)))
            counter += 1


####################################################################################################

def convert_element_names(element_types, n_element_types, elements, n_structures, n_atoms):
    '''
    Return: elements_int
    '''
    # initialize list
    elements_int = []

    # create integer arrays for the elements of every structure
    for n in range(n_structures):
        elements_int.append(np.zeros(n_atoms[n], dtype=int))
        # set correct indices for all element types
        for i in range(1, n_element_types):
            elements_int[n][elements[n] == element_types[i]] = i

    return elements_int


####################################################################################################

def compare_energy_and_forces(energy, forces, energy_ref, forces_ref, n_element_types,
                              elements_int, n_structures, n_atoms):
    '''
    Output: E_RMSE, F_RMSE
    '''
    # calculate energy RMSE
    E_RMSE = calc_E_RMSE(energy, energy_ref, n_structures, n_atoms)
    print('Absolute energy RMSE:          {0:.6f} eV/atom'.format(round(E_RMSE, 6)))

    # calculate energy RMSE whereby the mean energy difference per atom is subtracted
    if n_element_types <= n_structures:
        energy_per_atom_mean_diff = get_mean_energy_per_atom(
            energy - energy_ref, n_element_types, elements_int, n_structures, n_atoms)
        energy_shift_diff = np.array([np.sum(np.array([
            energy_per_atom_mean_diff[ele] for ele in elements_int[n]])) for n in range(n_structures)])
        E_RMSE_rel = calc_E_RMSE(energy - energy_shift_diff, energy_ref, n_structures, n_atoms)
        print('Relative energy RMSE:          {0:.6f} eV/atom'.format(round(E_RMSE_rel, 6)))

    # calculate force component RMSE
    F_RMSE = calc_F_RMSE(forces, forces_ref, n_structures, n_atoms)
    print('Force component RMSE:          {0:.6f} eV/Angstrom\n'.format(round(F_RMSE, 6)))


####################################################################################################

def calc_E_RMSE(energy, energy_ref, n_structures, n_atoms):
    '''
    Return: E_RMSE
    '''
    # calculate energy RMSE
    E_RMSE = np.sqrt(np.sum(((energy - energy_ref) / n_atoms)**2) / n_structures)

    return E_RMSE


####################################################################################################

def calc_F_RMSE(forces, forces_ref, n_structures, n_atoms):
    '''
    Return: F_RMSE
    '''
    # calculate force component RMSE
    F_RMSE = 0.0
    for n in range(n_structures):
        F_RMSE += np.sum((forces[n] - forces_ref[n]).flatten()**2)
    F_RMSE = np.sqrt(F_RMSE / (3.0 * n_atoms.sum()))

    return F_RMSE


####################################################################################################

def get_mean_energy_per_atom(energy, n_element_types, elements_int, n_structures, n_atoms):
    '''
    Return: energy_per_atom_mean
    '''
    # determine stoichiometry
    if n_structures >= n_element_types:
        stoichiometry = np.zeros((n_structures, n_element_types), dtype=int)
        # determine unique stoichiometries
        for n in range(n_structures):
            indices, counts = np.unique(elements_int[n], return_counts=True)
            stoichiometry[n][indices] = counts
        assignments = list(range(n_element_types))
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
    if n_stoichiometry > 1:
        energy_per_atom_mean = np.linalg.lstsq(stoichiometry, energy, rcond=None)[0]
        energy_per_atom_mean = [energy_per_atom_mean[assignments[ele]]
                                for ele in range(n_element_types)]
    else:
        energy_per_atom_mean = np.mean(energy / n_atoms)
        energy_per_atom_mean = [energy_per_atom_mean for ele in range(n_element_types)]

    return energy_per_atom_mean


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018

# Check settings
check_settings()

# Read episodic memory
elements, positions, lattices, atomic_classes, atomic_charges, energy_ref, forces_ref, \
    n_structures, n_atoms, name, structure_id, structure_label = read_episodic_memory(
        episodic_memory_file, episodic_memory_format)

# Recalculate energy and forces
energy, forces = calculate_energy_and_forces(method, elements, positions, lattices, atomic_classes,
                                             atomic_charges, n_structures)

# Write prediction
write_prediction(prediction_file, prediction_format, elements, positions, lattices, atomic_classes,
                 atomic_charges, energy, forces, n_structures, n_atoms, name, structure_id,
                 structure_label)

# Compare energy and forces with reference
if comparison:
    # Convert lists to NumPy arrays
    energy = np.array(energy)
    energy_ref = np.array(energy_ref)
    structure_label = np.array(structure_label)

    # Determine unique element types
    element_types = np.unique(np.array([ele for structure in elements for ele in structure]))
    n_element_types = len(element_types)

    # Determine element integer list
    elements_int = convert_element_names(element_types, n_element_types, elements, n_structures,
                                         n_atoms)

    # Comparison for all structures
    print('all')
    compare_energy_and_forces(energy, forces, energy_ref, forces_ref, n_element_types,
                              elements_int, n_structures, n_atoms)

    # Comparison for structures with same structure label
    structure_label_types = np.unique(structure_label)
    if len(structure_label_types) > 1:
        for label in structure_label_types:
            # Extract structures with same structure label
            selection = np.arange(n_structures)[structure_label == label]
            energy_label = energy[selection]
            forces_label = [forces[i] for i in selection]
            energy_ref_label = energy_ref[selection]
            forces_ref_label = [forces_ref[i] for i in selection]
            elements_label = [elements[i] for i in selection]
            n_structures_label = len(energy_label)
            n_atoms_label = n_atoms[selection]

            # Determine unique element types for structures with same structure label
            element_types_label = np.unique(np.array(
                [ele for structure in elements_label for ele in structure]))
            n_element_types_label = len(element_types_label)

            # Determine element integer list for structures with same structure label
            elements_int_label = convert_element_names(element_types_label, n_element_types_label,
                                                       elements_label, n_structures_label,
                                                       n_atoms_label)

            # Comparison for structures with same structure label
            print('{0}'.format(label))
            compare_energy_and_forces(energy_label, forces_label, energy_ref_label,
                                      forces_ref_label, n_element_types_label, elements_int_label,
                                      n_structures_label, n_atoms_label)
