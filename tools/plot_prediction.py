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
|\/\/\/\/\/\/\/\/\/\/\/\              Plotting of Predictions               /\/\/\/\/\/\/\/\/\/\/\/|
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
# format of the prediction file
# value: 'inputdata'
prediction_format = 'inputdata'
# path/name of the prediction files
# value: list of strings
prediction_files = ['../examples/output_001.data']
# type of the supplemental potential
# value: 'element_energy'
supplemental_potential_type = 'element_energy'
# path/name of the supplemental potential file
# value: string
supplemental_potential_file = '../examples/supplemental_potential/element_energy-PBED3_def2TZVP.dat'

# Plot settings
# maximal atomic force length in eV/Angstrom in the episodic memory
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
# enables E_ref-Delta E and F_ref-Delta F plots
# value: boolean
error = True
# enables E_ref-Delta E_ensemble and F_ref-Delta F_ensemble plots
# value: boolean
ensemble_error = True
# path/base name of the plot files (full path/name: [output_name]_[quantity]_[plot_type].[output_type])
# value: string
output_name = 'prediction'
# type of the plot files
# value: 'pdf', 'png'
output_type = 'png'

####################################################################################################

####################################################################################################

import sys
from os import path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps, rc, rcParams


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

def read_prediction(prediction_file, prediction_format, file_name, atomic_force_max, QMMM,
                    structure_selection):
    '''
    Implementation: inputdata

    Output unit: Energy: eV
                 Length: Angstrom

    Return: elements, positions, energy, forces, train, test
    '''
    # implemented file formats
    prediction_format_list = ['inputdata']

    # check existance of file
    if not path.isfile(prediction_file):
        sys.exit('ERROR: {0} file {1} does not exist.'.format(file_name, prediction_file))

    # read file format inputdata
    if prediction_format == 'inputdata':
        elements, positions, energy, forces, train, test = read_inputdata(
            prediction_file, atomic_force_max, QMMM, structure_selection)

    # not implemented file format
    else:
        print('ERROR: {0} format {1} is not yet implemented.'
              .format(file_name, prediction_format),
              '\nPlease use one of the following formats:')
        for pre_format in prediction_format_list:
            print('{0}'.format(pre_format))
        sys.exit()

    return elements, positions, energy, forces, train, test


####################################################################################################

def read_inputdata(inputdata_file, atomic_force_max, QMMM, structure_selection):
    '''
    Return: elements, positions, energy, forces, train, test
    '''
    # initialize lists
    elements = []
    positions = []
    energy = []
    forces = []
    train = []
    test = []
    element = []
    position = []
    force = []

    # read and order data
    E = None
    T = None
    i_structure = 0
    with open(inputdata_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                line = line.split()
                if structure_selection[0] == 'all' or (structure_selection[0] <= i_structure
                                                       < structure_selection[1]):
                    # append preliminary lists of current structure
                    if line[0] == 'atom':
                        if QMMM:
                            if float(line[5]) < 1.5:
                                element.append(line[4])
                                position.append(line[1:4])
                                force.append(line[7:10])
                        else:
                            element.append(line[4])
                            position.append(line[1:4])
                            force.append(line[7:10])
                    # get energy
                    elif line[0] == 'energy':
                        E = line[1]
                    # get train/test assignment
                    elif line[0] == 'comment':
                        if line[1] == 'data':
                            if line[2] == 'train':
                                T = True
                            elif line[2] == 'test':
                                T = False
                    # adjust types and units of current structure lists, append them to final lists,
                    # and empty preliminary lists
                    elif line[0] == 'end':
                        force = np.array(force).astype(float) * Hartree2eV / Bohr2Angstrom
                        if np.max(np.sqrt(np.sum(force**2, axis=1))) < atomic_force_max:
                            elements.append(np.array(element).astype(str))
                            positions.append(np.array(position).astype(float) * Bohr2Angstrom)
                            forces.append(force)
                            energy.append(E)
                            if T is not None:
                                if T:
                                    train.append(i_structure)
                                else:
                                    test.append(i_structure)
                        element = []
                        position = []
                        force = []
                        E = None
                        T = None
                        i_structure += 1
                else:
                    if line[0] == 'end':
                        i_structure += 1
    energy = np.array(energy).astype(float) * Hartree2eV

    if not train:
        train = np.arange(len(energy))

    return elements, positions, energy, forces, train, test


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
        data = [line.strip().split() for line in f.readlines() if line.strip() and not
                line.startswith('#')]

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

def plot_E_F_prediction_errors(energy, forces, energy_prediction, forces_prediction, n_atoms, train,
                               test, latex, save, output_name, output_type):
    '''
    Output: plots of energy and force prediction errors
    '''
    energy_train = np.array([energy[i] / n_atoms[i] for i in train])
    energy_prediction_train = np.array([energy_prediction[i] / n_atoms[i] for i in train])
    energy_test = np.array([energy[i] / n_atoms[i] for i in test])
    energy_prediction_test = np.array([energy_prediction[i] / n_atoms[i] for i in test])
    forces_train_flat = np.array([atom for structure in list([
        forces[i] for i in train]) for atom in structure])
    forces_prediction_train_flat = np.array([atom for structure in list([
        forces_prediction[i] for i in train]) for atom in structure])
    forces_test_flat = np.array([atom for structure in list([
        forces[i] for i in test]) for atom in structure])
    forces_prediction_test_flat = np.array([atom for structure in list([
        forces_prediction[i] for i in test]) for atom in structure])

    print('min(E_train) = {0} eV atom^-1'.format(round(np.min(energy_train), 4)))
    print('max(E_train) = {0} eV atom^-1'.format(round(np.max(energy_train), 4)))
    print('range(E_train) = {0} eV atom^-1'.format(
        round(np.max(energy_train) - np.min(energy_train), 4)))
    print('mean(E_train) = {0} eV atom^-1'.format(round(np.mean(energy_train), 4)))
    print('std(E_train) = {0} eV atom^-1'.format(round(np.std(energy_train), 4)))
    if len(energy_test) > 0:
        print('min(E_test) = {0} eV atom^-1'.format(round(np.min(energy_test), 4)))
        print('max(E_test) = {0} eV atom^-1'.format(round(np.max(energy_test), 4)))
        print('range(E_test) = {0} eV atom^-1'.format(
            round(np.max(energy_test) - np.min(energy_test), 4)))
        print('mean(E_test) = {0} eV atom^-1'.format(round(np.mean(energy_test), 4)))
        print('std(E_test) = {0} eV atom^-1'.format(round(np.std(energy_test), 4)))
    print('min(F_train) = {0} eV Ang^-1'.format(round(np.min(forces_train_flat), 3)))
    print('max(F_train) = {0} eV Ang^-1'.format(round(np.max(forces_train_flat), 3)))
    print('range(F_train) = {0} eV Ang^-1'.format(
        round(np.max(forces_train_flat) - np.min(forces_train_flat), 3)))
    print('mean(F_train) = {0} eV Ang^-1'.format(round(np.mean(forces_train_flat), 3)))
    print('std(F_train) = {0} eV Ang^-1'.format(round(np.std(forces_train_flat), 3)))
    print('mean(abs(F_train)) = {0} eV Ang^-1'.format(
        round(np.mean(np.absolute(forces_train_flat)), 3)))
    if len(energy_test) > 0:
        print('min(F_test) = {0} eV Ang^-1'.format(round(np.min(forces_test_flat), 3)))
        print('max(F_test) = {0} eV Ang^-1'.format(round(np.max(forces_test_flat), 3)))
        print('range(F_test) = {0} eV Ang^-1'.format(
            round(np.max(forces_test_flat) - np.min(forces_test_flat), 3)))
        print('mean(F_test) = {0} eV Ang^-1'.format(round(np.mean(forces_test_flat), 3)))
        print('std(F_test) = {0} eV Ang^-1'.format(round(np.std(forces_test_flat), 3)))
        print('mean(abs(F_test)) = {0} eV Ang^-1'.format(
            round(np.mean(np.absolute(forces_test_flat)), 3)))
    print('')
    RMSE = []
    RMSE.append(np.sqrt(np.mean((energy_prediction_train - energy_train)**2)))
    print('RMSE(E_train) = {0} eV atom^-1'.format(round(RMSE[-1], 5)))
    if len(energy_test) > 0:
        RMSE.append(np.sqrt(np.mean((energy_prediction_test - energy_test)**2)))
        print('RMSE(E_test) = {0} eV atom^-1'.format(round(RMSE[-1], 5)))
    RMSE.append(np.sqrt(np.mean((forces_prediction_train_flat - forces_train_flat)**2)))
    print('RMSE(F_train) = {0} eV Ang^-1'.format(round(RMSE[-1], 4)))
    if len(energy_test) > 0:
        RMSE.append(np.sqrt(np.mean((forces_prediction_test_flat - forces_test_flat)**2)))
        print('RMSE(F_test) = {0} eV Ang^-1'.format(round(RMSE[-1], 4)))
    print('')

    if latex:
        labels_E = [r'$E^\mathrm{ref}\,/\,\mathrm{meV\,atom}^{-1}$',
                    r'$\Delta E\,/\,\mathrm{meV\,atom}^{-1}$']
        labels_F = [r'$F_{\alpha,n}^\mathrm{ref}\,/\,\mathrm{eV\,\AA}^{-1}$',
                    r'$\Delta F_{\alpha,n}\,/\,\mathrm{eV\,\AA}^{-1}$']
    else:
        labels_E = ['E_ref / meV atom^-1', 'Delta E / meV atom^-1']
        labels_F = ['F_ref / eV Ang^-1', 'Delta F / eV Ang^-1']

    fig_E = plt.figure(figsize=(10, 6), facecolor='white')
    ax_E = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    ax_E.scatter(1000 * energy_train, 1000 * (energy_prediction_train - energy_train),
                 s=25, color=blue, marker='.')
    if len(energy_test) > 0:
        ax_E.scatter(1000 * energy_test, 1000 * (energy_prediction_test - energy_test),
                     s=25, color=yellow, marker='.')

        xlim = [1000 * min(energy_train.min(), energy_test.min()),
                1000 * max(energy_train.max(), energy_test.max())]
        ylim = [1000 * min((energy_prediction_train - energy_train).min(),
                           (energy_prediction_test - energy_test).min()),
                1000 * max((energy_prediction_train - energy_train).max(),
                           (energy_prediction_test - energy_test).max())]
    else:
        xlim = [1000 * energy_train.min(), 1000 * energy_train.max()]
        ylim = [1000 * (energy_prediction_train - energy_train).min(),
                1000 * (energy_prediction_train - energy_train).max()]

    ax_E.set_xlabel(labels_E[0], fontsize=medium_fontsize)
    ax_E.set_ylabel(labels_E[1], fontsize=medium_fontsize)
    ax_E.set_xlim(xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0]))
    ax_E.set_ylim(ylim[0] - 0.01 * (ylim[1] - ylim[0]), ylim[1] + 0.01 * (ylim[1] - ylim[0]))
    ax_E.grid(linewidth=1.5)
    fig_E.tight_layout(rect=(-0.0375, -0.06, 1.0375, 1.06))

    if save:
        if output_type == 'pdf':
            fig_E.savefig(output_name + '_E_error.' + output_type)
        elif output_type == 'png':
            fig_E.savefig(output_name + '_E_error.' + output_type, dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')

    fig_F = plt.figure(figsize=(10, 6), facecolor='white')
    ax_F = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    ax_F.scatter(forces_train_flat[:, 0], forces_prediction_train_flat[:, 0] - forces_train_flat[:, 0],
                 s=25, color=blue, marker='.')
    ax_F.scatter(forces_train_flat[:, 1], forces_prediction_train_flat[:, 1] - forces_train_flat[:, 1],
                 s=25, color=blue, marker='.')
    ax_F.scatter(forces_train_flat[:, 2], forces_prediction_train_flat[:, 2] - forces_train_flat[:, 2],
                 s=25, color=blue, marker='.')
    if len(forces_test_flat) > 0:
        ax_F.scatter(forces_test_flat[:, 0], forces_prediction_test_flat[:, 0] - forces_test_flat[:, 0],
                     s=25, color=yellow, marker='.')
        ax_F.scatter(forces_test_flat[:, 1], forces_prediction_test_flat[:, 1] - forces_test_flat[:, 1],
                     s=25, color=yellow, marker='.')
        ax_F.scatter(forces_test_flat[:, 2], forces_prediction_test_flat[:, 2] - forces_test_flat[:, 2],
                     s=25, color=yellow, marker='.')

        forces_test_flat = forces_test_flat.flatten()
        forces_prediction_test_flat = forces_prediction_test_flat.flatten()
        xlim = [min(forces_train_flat.min(), forces_test_flat.min()),
                max(forces_train_flat.max(), forces_test_flat.max())]
        ylim = [min((forces_prediction_train_flat - forces_train_flat).min(),
                    (forces_prediction_test_flat - forces_test_flat).min()),
                max((forces_prediction_train_flat - forces_train_flat).max(),
                    (forces_prediction_test_flat - forces_test_flat).max())]
    else:
        xlim = [forces_train_flat.min(), forces_train_flat.max()]
        ylim = [(forces_prediction_train_flat - forces_train_flat).min(),
                (forces_prediction_train_flat - forces_train_flat).max()]

    ax_F.set_xlabel(labels_F[0], fontsize=medium_fontsize)
    ax_F.set_ylabel(labels_F[1], fontsize=medium_fontsize)
    ax_F.set_xlim(xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0]))
    ax_F.set_ylim(ylim[0] - 0.01 * (ylim[1] - ylim[0]), ylim[1] + 0.01 * (ylim[1] - ylim[0]))
    ax_F.grid(linewidth=1.5)
    fig_F.tight_layout(rect=(-0.0375, -0.06, 1.0375, 1.06))

    if save:
        if output_type == 'pdf':
            fig_E.savefig(output_name + '_E_error.' + output_type)
            fig_F.savefig(output_name + '_F_error.' + output_type)
        elif output_type == 'png':
            fig_E.savefig(output_name + '_E_error.' + output_type, dpi=300)
            fig_F.savefig(output_name + '_F_error.' + output_type, dpi=300)
        else:
            print(f'WARNING: Output type {output_type} is not implemented.\n'
                  "Please use output types 'pdf' or 'png'.\n"
                  'No file has been written.\n')

    return RMSE


####################################################################################################

def plot_ensemble_E_F_prediction_errors(energy, forces, energy_prediction, forces_prediction,
                                        n_atoms, latex, save, output_name, output_type):
    '''
    Output: plots of ensemble energy and force prediction errors
    '''
    energy_ref = energy / n_atoms
    energy_prediction_ensemble = np.mean(np.array(energy_prediction) / n_atoms, axis=0)
    energy_prediction_error = energy_prediction_ensemble - energy_ref
    forces_ref = np.array([atom for structure in forces for atom in structure]).flatten()
    forces_prediction_ensemble = np.mean(np.array([
        np.array([atom for structure in force for atom in structure]).flatten()
        for force in forces_prediction]), axis=0)
    forces_prediction_error = forces_prediction_ensemble - forces_ref

    RMSE_E = np.sqrt(np.mean((energy_prediction_ensemble - energy_ref)**2))
    print('RMSE(E_ensemble) = {0} eV atom^-1'.format(round(RMSE_E, 5)))
    RMSE_F = np.sqrt(np.mean((forces_prediction_ensemble - forces_ref)**2))
    print('RMSE(F_ensemble) = {0} eV Ang^-1'.format(round(RMSE_F, 4)))
    print('')

    if latex:
        labels_E = [r'$E^\mathrm{ref}\,/\,\mathrm{meV\,atom}^{-1}$',
                    r'$\Delta \overline{E}\,/\,\mathrm{meV\,atom}^{-1}$']
        labels_F = [r'$F_{\alpha,n}^\mathrm{ref}\,/\,\mathrm{eV\,\AA}^{-1}$',
                    r'$\Delta \overline{F}_{\alpha,n}\,/\,\mathrm{eV\,\AA}^{-1}$']
    else:
        labels_E = ['E^ref / meV atom^-1', 'Delta E / meV atom^-1']
        labels_F = ['F^ref / eV Ang^-1', 'Delta F / eV Ang^-1']

    fig_E = plt.figure(figsize=(10, 6), facecolor='white')
    ax_E = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    x = 1000 * energy_ref
    y = 1000 * energy_prediction_error
    xlim = [x.min(), x.max()]
    ylim = [y.min(), y.max()]
    xlim = [xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0])]
    ylim = [ylim[0] - 0.01 * (ylim[1] - ylim[0]), ylim[1] + 0.01 * (ylim[1] - ylim[0])]

    N, xedges, yedges = np.histogram2d(x, y, bins=[200, 133], range=[xlim, ylim])
    xidx = np.argmax(np.less(np.tile(x, (len(xedges), 1)).T, np.tile(xedges, (len(x), 1))), axis=1) - 1
    yidx = np.argmax(np.less(np.tile(y, (len(yedges), 1)).T, np.tile(yedges, (len(y), 1))), axis=1) - 1
    c = N[xidx, yidx]
    sort = c.argsort()
    x = x[sort]
    y = y[sort]
    c = np.log10(c[sort])
    cmap = colormaps['inferno'].resampled(256)
    im = ax_E.scatter(x, y, s=50, c=c, marker='.', linewidths=0, cmap=cmap)

    ax_E.set_xlabel(labels_E[0], fontsize=medium_fontsize)
    ax_E.set_ylabel(labels_E[1], fontsize=medium_fontsize)
    ax_E.set_xlim(xlim[0], xlim[1])
    ax_E.set_ylim(ylim[0], ylim[1])
    ax_E.grid(linewidth=1.5)

    ticks = np.arange(0, np.ceil(c.max()), 0.5)
    yticklabels = []
    for i in ticks:
        yticklabels.append('$10^{' + str(i) + '}$')
    cbar = fig_E.colorbar(im, ax=ax_E, ticks=ticks, fraction=0.1, shrink=1.0, aspect=15, pad=0.01)
    cbar.ax.set_yticklabels(yticklabels)
    fig_E.tight_layout(rect=(-0.0375, -0.0625, 1.0475, 1.0625))

    fig_F = plt.figure(figsize=(10, 6), facecolor='white')
    ax_F = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    x = forces_ref
    y = forces_prediction_error
    xlim = [x.min(), x.max()]
    ylim = [y.min(), y.max()]
    xlim = [xlim[0] - 0.01 * (xlim[1] - xlim[0]), xlim[1] + 0.01 * (xlim[1] - xlim[0])]
    ylim = [ylim[0] - 0.01 * (ylim[1] - ylim[0]), ylim[1] + 0.01 * (ylim[1] - ylim[0])]

    N, xedges, yedges = np.histogram2d(x, y, bins=[200, 133], range=[xlim, ylim])
    xidx = np.argmax(np.less(np.tile(x, (len(xedges), 1)).T, np.tile(xedges, (len(x), 1))), axis=1) - 1
    yidx = np.argmax(np.less(np.tile(y, (len(yedges), 1)).T, np.tile(yedges, (len(y), 1))), axis=1) - 1
    c = N[xidx, yidx]
    sort = c.argsort()
    x = x[sort]
    y = y[sort]
    c = np.log10(c[sort])
    cmap = colormaps['inferno'].resampled(256)
    im = ax_F.scatter(x, y, s=50, c=c, marker='.', linewidths=0, cmap=cmap)

    ax_F.set_xlabel(labels_F[0], fontsize=medium_fontsize)
    ax_F.set_ylabel(labels_F[1], fontsize=medium_fontsize)
    ax_F.set_xlim(xlim[0], xlim[1])
    ax_F.set_ylim(ylim[0], ylim[1])
    ax_F.grid(linewidth=1.5)

    ticks = np.arange(0, np.ceil(c.max())).astype(int)
    yticklabels = []
    for i in ticks:
        yticklabels.append('$10^{' + str(i) + '}$')
    cbar = fig_F.colorbar(im, ax=ax_F, ticks=ticks, fraction=0.1, shrink=1.0, aspect=15, pad=0.01)
    cbar.ax.set_yticklabels(yticklabels)
    fig_F.tight_layout(rect=(-0.0375, -0.0625, 1.0475, 1.0625))

    if save:
        if output_type == 'pdf':
            fig_E.savefig(output_name + '_E_ensemble_error.' + output_type)
            fig_F.savefig(output_name + '_F_ensemble_error.' + output_type)
        elif output_type == 'png':
            fig_E.savefig(output_name + '_E_ensemble_error.' + output_type, dpi=300)
            fig_F.savefig(output_name + '_F_ensemble_error.' + output_type, dpi=300)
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
elements, positions, energy, forces, train, test = read_prediction(
    episodic_memory_file, episodic_memory_format, 'Episodic memory', atomic_force_max, QMMM,
    structure_selection)
n_structures = len(energy)
n_atoms = np.array([len(structure) for structure in elements])

# Initialize prediction lists
n_prediction_files = len(prediction_files)
energy_prediction = [None for i in range(n_prediction_files)]
forces_prediction = [None for i in range(n_prediction_files)]
train = [None for i in range(n_prediction_files)]
test = [None for i in range(n_prediction_files)]

# Read predictions
for n in range(n_prediction_files):
    elements_prediction, positions_prediction, energy_prediction[n], forces_prediction[n], \
        train[n], test[n] = read_prediction(
            prediction_files[n], prediction_format, 'Prediction', np.inf, QMMM, structure_selection)

# Check agreement of reference and prediction data
    if n_structures != len(energy_prediction[n]):
        sys.exit('ERROR: The number of structures in the episodic memory file '
                 '({0}) and the prediction file ({1}) are not equal.'.format(
                     n_structures, len(energy_prediction[n])))
    if not np.array_equal(n_atoms, np.array([len(structure) for structure in elements_prediction])):
        sys.exit('ERROR: The number of atoms per structure in the episodic memory file and\n'
                 'the prediction file are not equal for the respective structure pairs.')

if supplemental_potential:
    # Read supplemental potential
    element_energy = read_supplemental_potential(
        supplemental_potential_file, supplemental_potential_type)

    # Subtract atomic energies in episodic memory reference data
    energy = calculate_atomic_contributions('-', element_energy, elements, energy, n_structures)

    # Subtract atomic energies in prediction data
    for n in range(n_prediction_files):
        energy_prediction[n] = calculate_atomic_contributions(
            '-', element_energy, elements, energy_prediction[n], n_structures)

# Plot energy and force prediction errors
if error:
    RMSEs = []
    for n in range(n_prediction_files):
        RMSEs.append(plot_E_F_prediction_errors(
            energy, forces, energy_prediction[n], forces_prediction[n], n_atoms, train[n], test[n],
            latex, save, output_name, output_type))
    RMSEs = np.array(RMSEs)
    RMSEs_mean = np.mean(RMSEs, axis=0)
    RMSEs_std = np.std(RMSEs, axis=0)
    if len(RMSEs_mean) == 4:
        print('mean(RMSE(E_train)) = {0} eV atom^-1'.format(round(RMSEs_mean[0], 5)))
        print('std(RMSE(E_train)) = {0} eV atom^-1'.format(round(RMSEs_std[0], 5)))
        print('mean(RMSE(E_test)) = {0} eV atom^-1'.format(round(RMSEs_mean[1], 5)))
        print('std(RMSE(E_test)) = {0} eV atom^-1'.format(round(RMSEs_std[1], 5)))
        print('mean(RMSE(F_train)) = {0} eV Ang^-1'.format(round(RMSEs_mean[2], 5)))
        print('std(RMSE(F_train)) = {0} eV Ang^-1'.format(round(RMSEs_std[2], 5)))
        print('mean(RMSE(F_test)) = {0} eV Ang^-1'.format(round(RMSEs_mean[3], 5)))
        print('std(RMSE(F_test)) = {0} eV Ang^-1'.format(round(RMSEs_std[3], 5)))
    else:
        print('mean(RMSE(E_train)) = {0} eV atom^-1'.format(round(RMSEs_mean[0], 5)))
        print('std(RMSE(E_train)) = {0} eV atom^-1'.format(round(RMSEs_std[0], 5)))
        print('mean(RMSE(F_train)) = {0} eV Ang^-1'.format(round(RMSEs_mean[1], 5)))
        print('std(RMSE(F_train)) = {0} eV Ang^-1'.format(round(RMSEs_std[1], 5)))
    print('')

# Plot ensemble energy and force prediction errors
if ensemble_error:
    plot_ensemble_E_F_prediction_errors(
        energy, forces, energy_prediction, forces_prediction, n_atoms, latex, save, output_name,
        output_type)

# Show plots
plt.show()
