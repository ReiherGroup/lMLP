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
|\/\/\/\/\/\/\/\/\/\/\/\          Plotting of Ensemble Properties           /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Input settings
# format of the episodic memory input files
# value: 'inputdata'
episodic_memory_format = 'inputdata'
# path/names of the episodic memory input files
# value: list of strings
episodic_memory_files = ['../examples/episodic_memory/input.data_B']
# string: path/name of the generalization setting file,
# list of strings: path/names of the generalization setting files which are applied for the
# respective episodic memory files
# value: string or list of strings
generalization_setting_files = '../examples/generalization/lMLP_setting.ini'
# type of the supplemental potentials
# value: 'element_energy'
supplemental_potential_type = 'element_energy'
# string: path/name of the supplemental potential file,
# list of strings: path/names of the supplemental potential files which are applied for the
# respective episodic memory files
# value: string or list of strings
supplemental_potential_files = '../examples/supplemental_potential/element_energy-PBED3_def2TZVP.dat'

# Plot settings
# fraction of data to be calculated
# value: float (0 < calc_fraction <= 1)
calc_fraction = 1.0
# seed of the random number generator to select randomly the structures to be calculated
# value: int
seed = 1
# uncertainty scaling factor
# value: float (uncertainty_scaling > 0.0)
uncertainty_scaling = 2.0
# maximal reference atomic force length in eV/Angstrom (structures are disregarded otherwise)
# value: float (atomic_force_max > 0)
atomic_force_max = 20.0
# enable subtraction of supplemental potential contributions
# value: boolean
supplemental_potential = True
# enable QM/MM reference data (electrostatic embedding)
# value: bool
QMMM = False
# energy unit in the plots
# value: 'eV', 'meV', 'kJ/mol'
energy_unit = 'meV'
# list of tuples of floats: prediction limits of energy, forces/forces_sys, and forces_env plots,
# respectively, in the chosen energy unit,
# list of Nones: usage of minimum and maximum values
# value: list of tuples of floats and/or Nones
prediction_limits = [(-10.0, 10.0), (-2.0, 2.0), (-0.2, 0.2)]
# enable the use of latex
# value: boolean
latex = True
# enable saving the plots
# value: boolean
save = True
# path/base names of the plot files (full path/name: [output_name]_[quantity].[output_type])
# value: tuple of strings
output_names = ('prediction', 'uncertainty')
# type of the plot files
# value: 'pdf', 'png'
output_type = 'png'

####################################################################################################

####################################################################################################

from os import path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from lmlp import lMLP_calculator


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

def read_episodic_memory(episodic_memory_format, episodic_memory_file, rng, calc_fraction,
                         atomic_force_max, elements, positions, lattices, atomic_classes,
                         atomic_charges, energy, forces):
    '''
    Implementation: inputdata

    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms
    '''
    # implemented file formats
    episodic_memory_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(episodic_memory_file):
        sys.exit('ERROR: Episodic memory file {0} does not exist.'.format(episodic_memory_file))

    # read file format inputdata
    if episodic_memory_format == 'inputdata':
        elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
            n_structures, n_atoms = read_inputdata(
                episodic_memory_file, rng, calc_fraction, atomic_force_max, elements, positions,
                lattices, atomic_classes, atomic_charges, energy, forces)

    # not implemented file format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms


####################################################################################################

def read_inputdata(episodic_memory_file, rng, calc_fraction, atomic_force_max, elements, positions,
                   lattices, atomic_classes, atomic_charges, energy, forces):
    '''
    Return: elements, positions, lattices, atomic_classes, atomic_charges, energy, forces,
            n_structures, n_atoms
    '''
    # initialize lists
    element = []
    position = []
    lattice = []
    force = []
    atomic_class = []
    atomic_charge = []

    # read and order data
    E = None
    selected = rng.random() < calc_fraction
    with open(episodic_memory_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                line = line.strip().split()
                if selected:
                    # append preliminary lists of current structure
                    if line[0] == 'atom':
                        element.append(line[4])
                        position.append(line[1:4])
                        atomic_class.append(line[5])
                        atomic_charge.append(line[6])
                        force.append(line[7:10])
                    # append lattice list
                    if line[0] == 'lattice':
                        lattice.append(line[1:4])
                    # get energy
                    elif line[0] == 'energy':
                        if E is None:
                            E = float(line[1]) * Hartree2eV
                        else:
                            sys.exit('ERROR: Energy is provided more than once for a single structure.')
                    # adjust types and units of current structure lists and append them to reference data lists
                    elif line[0] == 'end':
                        force = np.array(force).astype(float) * Hartree2eV / Bohr2Angstrom
                        if np.max(np.sqrt(np.sum(force**2, axis=1))) < atomic_force_max:
                            element = np.array(element).astype(str)
                            position = np.array(position).astype(float) * Bohr2Angstrom
                            lattice = np.array(lattice).astype(float) * Bohr2Angstrom
                            atomic_class = (np.array(atomic_class).astype(float) + 1e-6).astype(int)
                            atomic_charge = np.array(atomic_charge).astype(float)
                            elements.append(element)
                            positions.append(position)
                            lattices.append(lattice)
                            atomic_classes.append(atomic_class)
                            atomic_charges.append(atomic_charge)
                            energy.append(E)
                            forces.append(force)
                            selected = rng.random() < calc_fraction
                        # empty structure lists and reset E to None
                        element = []
                        position = []
                        lattice = []
                        atomic_class = []
                        atomic_charge = []
                        force = []
                        E = None
                else:
                    if line[0] == 'end':
                        selected = rng.random() < calc_fraction

    # get number of structures and atoms per structure
    n_structures = len(energy)
    n_atoms = np.array([len(structure) for structure in elements])

    return elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms


####################################################################################################

def read_supplemental_potential(supplemental_potential_file, supplemental_potential_type):
    '''
    Implementation: element_energy

    Return: element_energy
    '''
    # implemented file formats
    supplemental_potential_type_list = ['element_energy']

    # check existance of file
    if not path.isfile(supplemental_potential_file):
        sys.exit('ERROR: Supplemental potential file {0} does not exist.'.format(supplemental_potential_file))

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

def calculate_atomic_contributions(operator, element_energy, elements, energy, n_structures):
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
              'for handling of atomic and pair contributions.\n'
              'Please use one of the following operators:')
        for op in operator_list:
            print('{0}'.format(op))
        sys.exit()

    # calculate atomic contributions and apply the operation on the energy data
    for n in range(n_structures):
        energy[n] += factor * np.sum(np.array([element_energy[ele] for ele in elements[n]]))

    return energy


####################################################################################################

def plot_prediction_error(x, y, ylim, energy_unit, latex, save, output_name, output_type):
    '''
    Output: plot of the prediction error as a function of the actual value
    '''
    # get labels
    if latex:
        if energy_unit == 'eV':
            units = [r'\,/\,\mathrm{eV\,atom}^{-1}$', r'\,/\,\mathrm{eV\,\AA}^{-1}$']
        elif energy_unit == 'meV':
            units = [r'\,/\,\mathrm{meV\,atom}^{-1}$', r'\,/\,\mathrm{meV\,\AA}^{-1}$']
        elif energy_unit == 'kJ/mol':
            units = [r'\,/\,\mathrm{kJ\,mol}^{-1}\,\mathrm{atom}^{-1}$',
                     r'\,/\,\mathrm{kJ\,mol}^{-1}\,\mathrm{\AA}^{-1}$']
        else:
            sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
                     "Please use units 'eV', 'meV', or 'kJ/mol'.")
        if output_name.endswith('energy'):
            labels = [r'$E^\mathrm{ref}' + units[0], r'$\Delta\overline{E}' + units[0]]
        elif output_name.endswith('forces'):
            labels = [r'$F_{\alpha,n}^\mathrm{ref}' + units[1],
                      r'$\Delta\overline{F}_{\alpha,n}' + units[1]]
        elif output_name.endswith('forces_sys'):
            labels = [r'$F_{\alpha,n}^\mathrm{sys,ref}' + units[1],
                      r'$\Delta\overline{F}_{\alpha,n}^\mathrm{sys}' + units[1]]
        elif output_name.endswith('forces_env'):
            labels = [r'$F_{\alpha,n}^\mathrm{env,ref}' + units[1],
                      r'$\Delta\overline{F}_{\alpha,n}^\mathrm{env}' + units[1]]
        else:
            sys.exit('ERROR: Labels are not implemented for {0}.'.format(output_name))
    else:
        if energy_unit == 'eV':
            units = [' / eV atom^-1', ' / eV Ang^-1']
        elif energy_unit == 'meV':
            units = [' / meV atom^-1', ' / meV Ang^-1']
        elif energy_unit == 'kJ/mol':
            units = [' / kJ mol^-1 atom^-1', ' / kJ mol^-1 Ang^-1']
        else:
            sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
                     "Please use units 'eV', 'meV', or 'kJ/mol'.")
        if output_name.endswith('energy'):
            labels = ['E^ref' + units[0], 'Delta E' + units[0]]
        elif output_name.endswith('forces'):
            labels = ['F_alpha,n^ref' + units[1], 'Delta F_alpha,n' + units[1]]
        elif output_name.endswith('forces_sys'):
            labels = ['F_alpha,n^sys,ref' + units[1], 'Delta F_alpha,n^sys' + units[1]]
        elif output_name.endswith('forces_env'):
            labels = ['F_alpha,n^env,ref' + units[1], 'Delta F_alpha,n^env' + units[1]]
        else:
            sys.exit('ERROR: Labels are not implemented for {0}.'.format(output_name))

    # create figure and axis
    fig = plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    # plot data
    x *= energy_conversion
    y *= energy_conversion
    if output_name.endswith('energy'):
        gridsize = 50
    else:
        gridsize = 200
    if ylim is None:
        xlim = [x.min(), x.max()]
        xlim = [xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0])]
        ylim = [y.min(), y.max()]
        ylim = [ylim[0] - 0.01 * (ylim[1] - ylim[0]), ylim[1] + 0.01 * (ylim[1] - ylim[0])]
    else:
        outliers = np.logical_or(y < ylim[0], y > ylim[1])
        x_visible = x[np.invert(outliers)]
        xlim = [x_visible.min(), x_visible.max()]
        xlim = [xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0])]
        outliers = np.arange(len(y))[outliers]
        n_outliers = len(outliers)
        if n_outliers > 0:
            if energy_unit == 'eV':
                units = ['eV atom^-1', 'eV Ang^-1']
            elif energy_unit == 'meV':
                units = ['meV atom^-1', 'meV Ang^-1']
            elif energy_unit == 'kJ/mol':
                units = ['kJ mol^-1 atom^-1', 'kJ mol^-1 Ang^-1']
            else:
                sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
                         "Please use units 'eV', 'meV', or 'kJ/mol'.")
            if output_name.endswith('energy'):
                print(f'{n_outliers} outliers for energy prediction '
                      f'(E < {ylim[0]} {units[0]} or E > {ylim[1]} {units[0]}).\n{y[outliers]}\n')
            elif output_name.endswith('forces'):
                print(f'{n_outliers} outliers for forces prediction '
                      f'(F < {ylim[0]} {units[1]} or F > {ylim[1]} {units[1]}).\n{y[outliers]}\n')
            elif output_name.endswith('forces_sys'):
                print(f'{n_outliers} outliers for system forces prediction '
                      f'(F^sys < {ylim[0]} {units[1]} or F^sys > {ylim[1]} {units[1]}).\n{y[outliers]}\n')
            elif output_name.endswith('forces_env'):
                print(f'{n_outliers} outliers for environment forces prediction '
                      f'(F^env < {ylim[0]} {units[1]} or F^env > {ylim[1]} {units[1]}).\n{y[outliers]}\n')
    im = ax.hexbin(x, y, gridsize=gridsize, extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                   bins='log', cmap='inferno')
    x /= energy_conversion
    y /= energy_conversion

    # set axis and figure properties
    ax.set_xlabel(labels[0], fontsize=medium_fontsize)
    ax.set_ylabel(labels[1], fontsize=medium_fontsize)
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax.grid(linewidth=1.5)
    fig.colorbar(im, ax=ax, fraction=0.1, shrink=1.0, aspect=15, pad=0.01)
    fig.tight_layout(rect=(-0.0375, -0.0625, 1.0475, 1.0575))

    # save figure
    if save:
        if output_type == 'pdf':
            fig.savefig(f'{output_name}.{output_type}')
        elif output_type == 'png':
            fig.savefig(f'{output_name}.{output_type}', dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')


####################################################################################################

def plot_uncertainty(y, y_ref, n_structures, energy_unit, latex, save, output_name, output_type):
    '''
    Output: plot of the uncertainty quantification and the actual error
    '''
    # get labels
    if latex:
        if energy_unit == 'eV':
            units = [r'\,/\,\mathrm{eV\,atom}^{-1}$', r'\,/\,\mathrm{eV\,\AA}^{-1}$']
        elif energy_unit == 'meV':
            units = [r'\,/\,\mathrm{meV\,atom}^{-1}$', r'\,/\,\mathrm{meV\,\AA}^{-1}$']
        elif energy_unit == 'kJ/mol':
            units = [r'\,/\,\mathrm{kJ\,mol}^{-1}\,\mathrm{atom}^{-1}$',
                     r'\,/\,\mathrm{kJ\,mol}^{-1}\,\mathrm{\AA}^{-1}$']
        else:
            sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
                     "Please use units 'eV', 'meV', or 'kJ/mol'.")
        if output_name.endswith('energy'):
            y_label = r'$|\Delta\overline{E}|' + units[0]
        elif output_name.endswith('forces'):
            y_label = r'$|\Delta\overline{F}_{\alpha,n}|' + units[1]
        elif output_name.endswith('forces_sys'):
            y_label = r'$|\Delta\overline{F}_{\alpha,n}^\mathrm{sys}|' + units[1]
        elif output_name.endswith('forces_env'):
            y_label = r'$|\Delta\overline{F}_{\alpha,n}^\mathrm{env}|' + units[1]
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        labels = [r'$x$', y_label, r'$\mathrm{Error}$', r'$\mathrm{Uncertainty\ Quantification}$']
    else:
        if energy_unit == 'eV':
            units = [' / eV atom^-1', ' / eV Ang^-1']
        elif energy_unit == 'meV':
            units = [' / meV atom^-1', ' / meV Ang^-1']
        elif energy_unit == 'kJ/mol':
            units = [' / kJ mol^-1 atom^-1', ' / kJ mol^-1 Ang^-1']
        else:
            sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
                     "Please use units 'eV', 'meV', or 'kJ/mol'.")
        if output_name.endswith('energy'):
            y_label = '|Delta E|' + units[0]
        elif output_name.endswith('forces'):
            y_label = '|Delta F_alpha,n|' + units[1]
        elif output_name.endswith('forces_sys'):
            y_label = '|Delta F_alpha,n^sys|' + units[1]
        elif output_name.endswith('forces_env'):
            y_label = '|Delta F_alpha,n^env|' + units[1]
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        labels = ['x', y_label, 'Error', 'Uncertainty Quantification']

    # create figure and axis
    fig = plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    # plot data
    x = np.arange(n_structures)
    order = np.argsort(y)
    y_ordered = y[order]
    y_ref_ordered = y_ref[order]
    y_ordered *= energy_conversion
    y_ref_ordered *= energy_conversion
    ax.scatter(x, y_ref_ordered, s=25, color=violet, marker='.')
    ax.scatter(x, y_ordered, s=25, color=yellow, marker='.')
    ax.scatter([-100], [-100], s=250, color=violet, marker='.', label=labels[2])
    ax.scatter([-100], [-100], s=250, color=yellow, marker='.', label=labels[3])

    # set axis and figure properties
    ax.set_xlabel(labels[0], fontsize=medium_fontsize)
    ax.set_ylabel(labels[1], fontsize=medium_fontsize)
    ax.set_xlim(0, n_structures)
    ax.set_ylim(0.0, max(y_ordered[-1], np.max(y_ref_ordered)))
    ax.grid(linewidth=1.5)
    fig.tight_layout(rect=(-0.0375, -0.065, 1.0375, 1.06))

    # save figure
    if save:
        if output_type == 'pdf':
            fig.savefig(f'{output_name}.{output_type}')
        elif output_type == 'png':
            fig.savefig(f'{output_name}.{output_type}', dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018
if energy_unit == 'eV':
    energy_conversion = 1.0
elif energy_unit == 'meV':
    energy_conversion = 1000.0
elif energy_unit == 'kJ/mol':
    energy_conversion = 1.602176634 * 60.2214076   # CODATA 2018
else:
    sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
             "Please use units 'eV', 'meV', or 'kJ/mol'.")

# Construct a NumPy random number generator for the selection of structures to be calculated
rng = np.random.default_rng(seed)

# Read episodic memory, predict energies and forces and their uncertainties, and subtract
# supplemental potential contributions
n_data = len(episodic_memory_files)
if isinstance(generalization_setting_files, list):
    if len(generalization_setting_files) != n_data:
        sys.exit('ERROR: Number of episodic memory files and generalization setting files does not match.')
else:
    lmlp = lMLP_calculator(generalization_setting_files, uncertainty_scaling=uncertainty_scaling)
if supplemental_potential:
    if isinstance(supplemental_potential_files, list):
        if len(supplemental_potential_files) != n_data:
            sys.exit('ERROR: Number of episodic memory files and supplemental potential files does not match.')
    else:
        element_energy = read_supplemental_potential(
            supplemental_potential_files, supplemental_potential_type)
elements = []
positions = []
lattices = []
atomic_classes = []
atomic_charges = []
energy = []
forces = []
energy_prediction = []
forces_prediction = []
energy_uncertainty = []
forces_uncertainty = []
n_structures_old = 0
for i in range(n_data):
    # read episodic memory
    elements, positions, lattices, atomic_classes, atomic_charges, energy, forces, \
        n_structures, n_atoms = read_episodic_memory(
            episodic_memory_format, episodic_memory_files[i], rng, calc_fraction, atomic_force_max,
            elements, positions, lattices, atomic_classes, atomic_charges, energy, forces)
    n_structures -= n_structures_old

    # predict energies and forces and their uncertainties
    if isinstance(generalization_setting_files, list):
        lmlp = lMLP_calculator(
            generalization_setting_files[i], uncertainty_scaling=uncertainty_scaling)
    print(f'Calculation progress file {i + 1}:   0.0%')
    for n in range(n_structures_old, n_structures_old + n_structures):
        energy_prediction.append([])
        forces_prediction.append([])
        energy_uncertainty.append([])
        forces_uncertainty.append([])
        energy_prediction[n], forces_prediction[n], energy_uncertainty[n], forces_uncertainty[n] \
            = lmlp.predict(
                elements[n], positions[n], lattice=lattices[n], atomic_classes=atomic_classes[n],
                atomic_charges=atomic_charges[n], calc_uncertainty=True)
        if (n - n_structures_old + 1) % 10 == 0:
            p = round((n - n_structures_old + 1) * 100.0 / n_structures, 1)
            print(f'Calculation progress file {i + 1}: {p:5.1f}%')
    if (n - n_structures_old + 1) % 10 != 0:
        print(f'Calculation progress file {i + 1}: 100.0%')
    print('')
    # subtract supplemental potential contributions if requested
    if supplemental_potential:
        if isinstance(supplemental_potential_files, list):
            element_energy = read_supplemental_potential(
                supplemental_potential_files[i], supplemental_potential_type)
        if QMMM:
            elements_sys = [elements[n][atomic_classes[n] == 1] for n in
                            range(n_structures_old, n_structures_old + n_structures)]
        else:
            elements_sys = elements[n_structures_old:]
        energy[n_structures_old:] = calculate_atomic_contributions(
            '-', element_energy, elements_sys, energy[n_structures_old:], n_structures)
        energy_prediction[n_structures_old:] = calculate_atomic_contributions(
            '-', element_energy, elements_sys, energy_prediction[n_structures_old:], n_structures)
    n_structures_old += n_structures
n_structures = n_structures_old

# Plot and print ensemble properties
if QMMM:
    n_atoms_sys = np.array([2 * n_atoms[n] - np.sum(atomic_classes[n]) for n in range(n_structures)])
else:
    n_atoms_sys = n_atoms
# print and plot energy prediction error
if energy_unit == 'eV':
    units = ['eV atom^-1', 'eV Ang^-1']
elif energy_unit == 'meV':
    units = ['meV atom^-1', 'meV Ang^-1']
elif energy_unit == 'kJ/mol':
    units = ['kJ mol^-1 atom^-1', 'kJ mol^-1 Ang^-1']
else:
    sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
             "Please use units 'eV', 'meV', or 'kJ/mol'.")
energy_per_atom = np.array(energy) / n_atoms_sys
energy_error_per_atom = np.array(energy_prediction) / n_atoms_sys - np.array(energy_per_atom)
print(f'min(E) = {round(energy_conversion * np.min(energy_per_atom), 4):.4f} {units[0]}')
print(f'max(E) = {round(energy_conversion * np.max(energy_per_atom), 4):.4f} {units[0]}')
print(f'range(E) = {round(energy_conversion * (np.max(energy_per_atom) - np.min(energy_per_atom)), 4):.4f} '
      f'{units[0]}')
print(f'mean(E) = {round(energy_conversion * np.mean(energy_per_atom), 4):.4f} {units[0]}')
print(f'std(E) = {round(energy_conversion * np.std(energy_per_atom), 4):.4f} {units[0]}\n')
print(f'RMSE(E_prediction) = {round(energy_conversion * np.sqrt(np.mean(energy_error_per_atom**2)), 4):.4f} '
      f'{units[0]}\n')
plot_prediction_error(energy_per_atom, energy_error_per_atom, prediction_limits[0], energy_unit,
                      latex, save, output_names[0] + '_energy', output_type)
# plot energy uncertainty
energy_abs_error_per_atom = np.absolute(energy_error_per_atom)
energy_uncertainty_per_atom = np.array(energy_uncertainty) / n_atoms_sys
plot_uncertainty(energy_uncertainty_per_atom, energy_abs_error_per_atom, n_structures, energy_unit,
                 latex, save, output_names[1] + '_energy', output_type)
# print and plot forces prediction error
forces_flatten = np.array([atom for structure in forces for atom in structure]).flatten()
forces_error_flatten = np.array([atom for structure in forces_prediction
                                 for atom in structure]).flatten() - forces_flatten
print(f'min(F) = {round(energy_conversion * np.min(forces_flatten), 3):.3f} {units[1]}')
print(f'max(F) = {round(energy_conversion * np.max(forces_flatten), 3):.3f} {units[1]}')
print(f'range(F) = {round(energy_conversion * (np.max(forces_flatten) - np.min(forces_flatten)), 3):.3f} '
      f'{units[1]}')
print(f'mean(F) = {round(energy_conversion * np.mean(forces_flatten), 3):.3f} {units[1]}')
print(f'std(F) = {round(energy_conversion * np.std(forces_flatten), 3):.3f} {units[1]}')
print(f'mean(abs(F)) = {round(energy_conversion * np.mean(np.abs(forces_flatten)), 3):.3f} {units[1]}\n')
print(f'RMSE(F_prediction) = {round(energy_conversion * np.sqrt(np.mean(forces_error_flatten**2)), 3):.3f} '
      f'{units[1]}\n')
plot_prediction_error(forces_flatten, forces_error_flatten, prediction_limits[1], energy_unit,
                      latex, save, output_names[0] + '_forces', output_type)
# plot forces uncertainty
forces_abs_error = np.empty(n_structures)
forces_uncertainty_max = np.empty(n_structures)
for n in range(n_structures):
    force_uncertainty_flatten = (forces_uncertainty[n]).flatten()
    index = np.argmax(force_uncertainty_flatten)
    forces_abs_error[n] = np.absolute(
        (forces_prediction[n]).flatten()[index] - (forces[n]).flatten()[index])
    forces_uncertainty_max[n] = force_uncertainty_flatten[index]
plot_uncertainty(forces_uncertainty_max, forces_abs_error, n_structures, energy_unit,
                 latex, save, output_names[1] + '_forces', output_type)
if QMMM:
    # print and plot system forces prediction error
    forces_flatten_sys = np.array([forces[n][i] for n in range(n_structures) for i in range(n_atoms[n])
                                   if atomic_classes[n][i] == 1]).flatten()
    forces_error_flatten_sys = np.array([forces_prediction[n][i] for n in range(n_structures)
                                         for i in range(n_atoms[n]) if atomic_classes[n][i]
                                         == 1]).flatten() - forces_flatten_sys
    print(f'min(F^sys) = {round(energy_conversion * np.min(forces_flatten_sys), 3):.3f} {units[1]}')
    print(f'max(F^sys) = {round(energy_conversion * np.max(forces_flatten_sys), 3):.3f} {units[1]}')
    print('range(F^sys) = '
          f'{round(energy_conversion * (np.max(forces_flatten_sys) - np.min(forces_flatten_sys)), 3):.3f} '
          f'{units[1]}')
    print(f'mean(F^sys) = {round(energy_conversion * np.mean(forces_flatten_sys), 3):.3f} {units[1]}')
    print(f'std(F^sys) = {round(energy_conversion * np.std(forces_flatten_sys), 3):.3f} {units[1]}')
    print(f'mean(abs(F^sys)) = {round(energy_conversion * np.mean(np.abs(forces_flatten_sys)), 3):.3f} {units[1]}\n')
    print('RMSE(F^sys_prediction) = '
          f'{round(energy_conversion * np.sqrt(np.mean(forces_error_flatten_sys**2)), 3):.3f} '
          f'{units[1]}\n')
    plot_prediction_error(forces_flatten_sys, forces_error_flatten_sys, prediction_limits[1],
                          energy_unit, latex, save, output_names[0] + '_forces_sys', output_type)
    # plot system forces uncertainty
    forces_abs_error_sys = np.empty(n_structures)
    forces_uncertainty_max_sys = np.empty(n_structures)
    for n in range(n_structures):
        force_uncertainty_sys_flatten = (forces_uncertainty[n][atomic_classes[n] == 1]).flatten()
        index = np.argmax(force_uncertainty_sys_flatten)
        forces_abs_error_sys[n] = np.absolute(
            (forces_prediction[n][atomic_classes[n] == 1]).flatten()[index]
            - (forces[n][atomic_classes[n] == 1]).flatten()[index])
        forces_uncertainty_max_sys[n] = force_uncertainty_sys_flatten[index]
    plot_uncertainty(forces_uncertainty_max_sys, forces_abs_error_sys, n_structures, energy_unit,
                     latex, save, output_names[1] + '_forces_sys', output_type)
    # print and plot environment forces prediction error
    forces_flatten_env = np.array([forces[n][i] for n in range(n_structures) for i in range(n_atoms[n])
                                   if atomic_classes[n][i] == 2]).flatten()
    forces_error_flatten_env = np.array([forces_prediction[n][i] for n in range(n_structures)
                                         for i in range(n_atoms[n]) if atomic_classes[n][i]
                                         == 2]).flatten() - forces_flatten_env
    print(f'min(F^env) = {round(energy_conversion * np.min(forces_flatten_env), 3):.3f} {units[1]}')
    print(f'max(F^env) = {round(energy_conversion * np.max(forces_flatten_env), 3):.3f} {units[1]}')
    print('range(F^env) = '
          f'{round(energy_conversion * (np.max(forces_flatten_env) - np.min(forces_flatten_env)), 3):.3f} '
          f'{units[1]}')
    print(f'mean(F^env) = {round(energy_conversion * np.mean(forces_flatten_env), 3):.3f} {units[1]}')
    print(f'std(F^env) = {round(energy_conversion * np.std(forces_flatten_env), 3):.3f} {units[1]}')
    print(f'mean(abs(F^env)) = {round(energy_conversion * np.mean(np.abs(forces_flatten_env)), 3):.3f} {units[1]}\n')
    print('RMSE(F^env_prediction) = '
          f'{round(energy_conversion * np.sqrt(np.mean(forces_error_flatten_env**2)), 3):.3f} '
          f'{units[1]}\n')
    plot_prediction_error(forces_flatten_env, forces_error_flatten_env, prediction_limits[2],
                          energy_unit, latex, save, output_names[0] + '_forces_env', output_type)
    # plot environment forces uncertainty
    forces_abs_error_env = np.empty(n_structures)
    forces_uncertainty_max_env = np.empty(n_structures)
    for n in range(n_structures):
        force_uncertainty_env_flatten = (forces_uncertainty[n][atomic_classes[n] == 2]).flatten()
        index = np.argmax(force_uncertainty_env_flatten)
        forces_abs_error_env[n] = np.absolute(
            (forces_prediction[n][atomic_classes[n] == 2]).flatten()[index]
            - (forces[n][atomic_classes[n] == 2]).flatten()[index])
        forces_uncertainty_max_env[n] = force_uncertainty_env_flatten[index]
    plot_uncertainty(forces_uncertainty_max_env, forces_abs_error_env, n_structures, energy_unit,
                     latex, save, output_names[1] + '_forces_env', output_type)

# Show plots
plt.show()
