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
|\/\/\/\/\/\/\/\/\/\/\/\ Plotting of Energy and Maximum Force Distributions /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Input and output settings
# format of the episodic memory file
# value: 'inputdata'
episodic_memory_format = 'inputdata'
# path/name of the episodic memory file
# value: string
episodic_memory_file = '../examples/episodic_memory/input.data_B'
# type of the supplemental potential
# value: 'element_energy'
supplemental_potential_type = 'element_energy'
# path/name of the supplemental potential file
# value: string
supplemental_potential_file = '../examples/supplemental_potential/element_energy-PBED3_def2TZVP.dat'

# Plot settings
# maximal atomic force length in eV/Angstrom
# value: float
atomic_force_max = 20.0
# enables to plot only QM atoms
# value: boolean
QMMM = False
# all structures or selected range of structures (first index and last index plus 1, i.e. Python numbering)
# value: ['all'] or list of integers
structure_selection = ['all']
# enable supplemental potential contributions
# value: boolean
supplemental_potential = True
# enable the use of latex
# value: boolean
latex = True
# enable saving the plots
# value: boolean
save = True
# path/base name of the plot files (full path/name: [output_name]_[quantity].[output_type])
# value: string
output_name = 'distribution'
# type of the plot files
# value: 'pdf', 'png'
output_type = 'png'

####################################################################################################

####################################################################################################

import sys
from os import path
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

def read_episodic_memory(episodic_memory_file, episodic_memory_format, atomic_force_max, QMMM,
                         structure_selection):
    '''
    Implementation: inputdata

    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, energy, forces
    '''
    # implemented file formats
    episodic_memory_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(episodic_memory_file):
        sys.exit('ERROR: Episodic memory file {0} does not exist.'.format(episodic_memory_file))

    # read file format inputdata
    if episodic_memory_format == 'inputdata':
        elements, energy, forces = read_inputdata(
            episodic_memory_file, atomic_force_max, QMMM, structure_selection)

    # not implemented file format
    else:
        print('ERROR: Episodic memory format {0} is not yet implemented.'
              .format(episodic_memory_format),
              '\nPlease use one of the following formats:')
        for epi_mem_format in episodic_memory_format_list:
            print('{0}'.format(epi_mem_format))
        sys.exit()

    return elements, energy, forces


####################################################################################################

def read_inputdata(inputdata_file, atomic_force_max, QMMM, structure_selection):
    '''
    Return: elements, energy, forces
    '''
    # initialize lists
    elements = []
    energy = []
    forces = []
    element = []
    force = []

    # read data
    with open(inputdata_file, encoding='utf-8') as f:
        data = [line.strip().split() for line in f.readlines() if line.strip() and not line.startswith('#')]

    # order data
    E = None
    i_structure = 0
    for line in data:
        if structure_selection[0] == 'all' or (structure_selection[0] <= i_structure < structure_selection[1]):
            # append preliminary lists of current structure
            if line[0] == 'atom':
                if QMMM:
                    if float(line[5]) < 1.5:
                        element.append(line[4])
                        force.append(line[7:10])
                else:
                    element.append(line[4])
                    force.append(line[7:10])
            # get energy
            elif line[0] == 'energy':
                E = line[1]
            # adjust types and units of current structure lists, append them to final lists,
            # and empty preliminary lists
            elif line[0] == 'end':
                force = (np.sqrt(np.sum(np.array(force).astype(float)**2, axis=1))
                         * Hartree2eV / Bohr2Angstrom)
                if np.max(force) < atomic_force_max:
                    elements.append(np.array(element).astype(str))
                    forces.append(force)
                    energy.append(E)
                element = []
                force = []
                E = None
                i_structure += 1
        else:
            if line[0] == 'end':
                i_structure += 1
    energy = np.array(energy).astype(float) * Hartree2eV

    return elements, energy, forces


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
              'for handling of atomic contributions.\n'
              'Please use one of the following operators:')
        for op in operator_list:
            print('{0}'.format(op))
        sys.exit()

    # calculate atomic contributions and apply the operation on the energy data
    for n in range(n_structures):
        energy[n] += factor * np.sum(np.array([element_energy[ele] for ele in elements[n]]))

    return energy


####################################################################################################

def plot_E_F_distribution(energy, forces, atomic_force_max, n_structures, n_atoms, latex, save,
                          output_name, output_type):
    '''
    Output: plots of energy and force distribution
    '''
    bins = 100

    energy /= n_atoms
    energy_restricted = np.array([energy[n] for n in range(n_structures) if np.max(forces[n]) < atomic_force_max])
    forces_flatten = np.array([force for structure in forces for force in structure])
    forces_restricted = [force for force in forces if np.max(force) < atomic_force_max]
    forces_restricted_flatten = np.array([force for structure in forces_restricted for force in structure])

    min_E = np.min(energy)
    max_E = np.max(energy)
    min_F = 0.0
    max_F = np.max(forces_flatten)

    counts_E, bins_E = np.histogram(energy, bins=bins, range=(min_E, max_E))
    counts_E_res, bins_E_res = np.histogram(energy_restricted, bins=bins, range=(min_E, max_E))
    counts_F, bins_F = np.histogram(forces_flatten, bins=bins, range=(min_F, max_F))
    counts_F_res, bins_F_res = np.histogram(forces_restricted_flatten, bins=bins, range=(min_F, max_F))

    if latex:
        labels_E = [r'$E\,/\,\mathrm{eV\,atom}^{-1}$', r'$N$']
        labels_F = [r'$F_{\alpha,n}\,/\,\mathrm{eV\,\AA}^{-1}$', r'$N$']
    else:
        labels_E = ['E / eV atom^-1', 'N']
        labels_F = ['F / eV Ang^-1', 'N']

    fig_E = plt.figure(figsize=(10, 6), facecolor='white')
    ax_E = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    ax_E.stairs(counts_E, bins_E, fill=True, color=blue)
    ax_E.stairs(counts_E_res, bins_E_res, fill=True, color=yellow)

    ax_E.set_xlabel(labels_E[0], fontsize=medium_fontsize)
    ax_E.set_ylabel(labels_E[1], fontsize=medium_fontsize)
    ax_E.set_xlim(min_E, max_E)
    ax_E.set_ylim(0.0, np.max(counts_E))
    ax_E.grid(linewidth=1.5)
    fig_E.tight_layout(rect=(-0.0375, -0.06, 1.0375, 1.06))

    if save:
        if output_type == 'pdf':
            fig_E.savefig(output_name + '_E.' + output_type)
        elif output_type == 'png':
            fig_E.savefig(output_name + '_E.' + output_type, dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')

    fig_F = plt.figure(figsize=(10, 6), facecolor='white')
    ax_F = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    ax_F.stairs(counts_F, bins_F, fill=True, color=blue)
    ax_F.stairs(counts_F_res, bins_F_res, fill=True, color=yellow)

    ax_F.set_xlabel(labels_F[0], fontsize=medium_fontsize)
    ax_F.set_ylabel(labels_F[1], fontsize=medium_fontsize)
    ax_F.set_xlim(min_F, max_F)
    ax_F.set_ylim(0.0, np.max(counts_F))
    ax_F.grid(linewidth=1.5)
    fig_F.tight_layout(rect=(-0.0375, -0.06, 1.0375, 1.06))

    if save:
        if output_type == 'pdf':
            fig_F.savefig(output_name + '_F.' + output_type)
        elif output_type == 'png':
            fig_F.savefig(output_name + '_F.' + output_type, dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018
Hartree2eV = 27.211386245988   # CODATA 2018

# Read episodic memory for reference
elements, energy, forces = read_episodic_memory(
    episodic_memory_file, episodic_memory_format, atomic_force_max, QMMM, structure_selection)
n_structures = len(energy)
n_atoms = np.array([len(structure) for structure in elements])

# Read supplemental potential
if supplemental_potential:
    element_energy = read_supplemental_potential(
        supplemental_potential_file, supplemental_potential_type)

# Subtract atomic energies in episodic memory reference data
    energy = calculate_atomic_contributions('-', element_energy, elements, energy, n_structures)

# Plot energy and force distribution
plot_E_F_distribution(
    energy, forces, atomic_force_max, n_structures, n_atoms, latex, save, output_name, output_type)

# Show plots
plt.show()
