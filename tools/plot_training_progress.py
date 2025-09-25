#!/usr/bin/python3

####################################################################################################

####################################################################################################

r'''
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                                                    /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/        Lifelong Machine Learning Potentials        \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                 Version 21-08-2024                 /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                 Dr. Marco Eckhoff                  \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                     ETH Zurich                     /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/  Department of Chemistry and Applied Biosciences   \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\  Vladimir-Prelog-Weg 2, 8093 Zurich, Switzerland   /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/           lifelong_ml@phys.chem.ethz.ch            \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\                                                    /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\           Plotting of Training Progress            /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Input settings
# path/names of the output files
# value: list of lists of lists of strings
output_files = [[[f'output_05{100 + 20 * j + i}.dat' for j in range(16)] for i in range(20)],
                [[f'output_10{100 + 20 * j + i}.dat' for j in range(16)] for i in range(20)],
                [[f'output_15{100 + 20 * j + i}.dat' for j in range(16)] for i in range(20)]]

# Plot settings
# labels of the lMLP ensembles
# value: list of strings
label_ensembles = ['full', 'constant', 'adapting']
# number of reference conformers for each output file in each ensemble
# value: list of lists of integers
n_conformers = 3 * [[14100 * i for i in range(1, 16)] + [225595]]
# fraction of reference structures used for training
# value: float (0 < training_fraction <= 1)
training_fraction = 0.9
# list of floats: fractions of training structures used in each training epoch for each ensemble,
# list of integers: number of training structures used in each training epoch for each ensemble
# value: list of floats (0 < fit_fraction <= 1) and/or integers (fit_fraction >= 1)
fit_fractions = [1.0 / 30.0, 750, 1.0 / 30.0]
# application of adjustment of the number of fit structures according to the number of available
# training structures for each ensemble
# value: list of booleans
adjust_fit_fractions = [False, False, True]
# enable to use the relative number of epochs instead of the absolute number in the plots
# value: bool
relative_training_progress = False
# list of ints: tick positions for the number of epochs in 1000 or the relative number of epochs,
# None: automatic adjustment
# value: list of ints or None
epoch_ticks = [0, 4, 8, 12, 16]
# energy unit in the plots
# value: 'eV', 'meV', 'kJ/mol'
energy_unit = 'meV'
# list of tuples of floats: RMSE limits of energy, forces/forces_sys, and forces_env plots,
# respectively, in the chosen energy unit,
# list of Nones: usage of minimum and maximum values
# value: list of tuples of floats and/or Nones
RMSE_limits = [(2.5, 14.0), (85.0, 215.0)]
# enable plotting of raw data for test RMSEs and lADS properties
# value: tuple of booleans
raw_data = (True, False)
# enable fill-between style plot for lADS properties
# value: boolean
fill_between = True
# enable to plot intermediate final test RMSEs separately
# value: boolean
plot_final = True
# list of tuples of floats: final RMSE limits of energy, forces/forces_sys, and forces_env plots,
# respectively, in the chosen energy unit,
# list of Nones: usage of minimum and maximum values
# value: list of tuples of floats and/or Nones
final_RMSE_limits = [(2.5, 6.75), (85.0, 145.0)]
# enable to highlight initial training results in final RMSE plots
# value: boolean
highlight_from_scratch = False
# mode of legend in RMSE plots
# value: 'all', 'energy', 'forces', 'forces_sys', 'forces_env', 'none'
mode_legend = 'all'
# enable the use of latex
# value: boolean
latex = True
# enable saving the plots
# value: boolean
save = True
# path/base name of the plot files (full path/name: [output_name]_[quantity].[output_type])
# value: string
output_name = 'training'
# type of the plot files
# value: 'pdf', 'png'
output_type = 'png'

####################################################################################################

####################################################################################################

from os import path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps, rc, rcParams
from matplotlib.legend_handler import HandlerTuple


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


####################################################################################################

####################################################################################################

def read_output(output_files, n_conformers, training_fraction, fit_fraction, adjust_fit_fraction,
                RMSEs, lADSs, RMSEs_training, n_fits, final_epochs):
    '''
    Return: RMSEs, lADSs, RMSEs_training, n_fits, final_epochs
    '''
    # check settings for adjustment of fit fraction
    if adjust_fit_fraction and not isinstance(fit_fraction, float):
        sys.exit('ERROR: Adjustment of fit fraction requires fit fraction to be a float.')

    # initialize variables
    RMSE = []
    lADS = []
    n_fit = 0
    final_epoch = []

    # check existance of file
    n_structures = 0
    n_structures_train = 0
    n_trainings = len(output_files)
    for i_training in range(n_trainings):
        if not path.isfile(output_files[i_training]):
            sys.exit('ERROR: Output file {0} does not exist.'.format(output_files[i_training]))

        # read data
        with open(output_files[i_training], encoding='utf-8') as f:
            data = [line.strip().split() for line in f if line.strip() and not
                    line.startswith('WARNING')]

        # order data
        n_data = len(data)
        n_disregarded = 0
        found = False
        finished = False
        for i in range(n_data):
            if data[i][0] == 'Disregarded':
                n_disregarded = int(data[i][3])
            elif data[i][0] == 'Epoch':
                found = True
                break
        if found:
            if data[i + 3][0] == 'Redundant:':
                n_structures_train += int(training_fraction * (
                    n_conformers[i_training] - n_disregarded - n_structures))
                n_structures = n_conformers[i_training] - n_disregarded
                n_training_start = len(lADS)
                if isinstance(fit_fraction, float):
                    n_structures_fit = max(int(fit_fraction * n_structures_train), 1)
                else:
                    n_structures_fit = min(fit_fraction, n_structures_train)
                for j in range(i + 3, n_data, 2):
                    n_structures_fit_max = (n_structures_train - int(data[j][1][:-1])
                                            - int(data[j][3][:-1]) - int(data[j][5][:-1]))
                    if n_structures_fit > n_structures_fit_max or (adjust_fit_fraction
                                                                   and n_structures_fit > 1):
                        if adjust_fit_fraction:
                            n_structures_fit = max(int(fit_fraction * n_structures_fit_max), 1)
                        n_structures_fit = min(n_structures_fit, n_structures_fit_max)
                    if data[j + 1][0] == 'Final':
                        final_epoch.append(len(RMSE))
                        epoch = int(data[j - 1][0]) + 1
                        n_fit += np.sum(np.array(lADS)[n_training_start:, 3].astype(int))
                        lADS.append([epoch, n_structures, n_structures_train, n_structures_fit,
                                     data[j][1][:-1], data[j][3][:-1], data[j][5][:-1]])
                        if len(data[j + 1]) == 15:
                            RMSE.append([epoch, data[j + 1][10], data[j + 1][14]])
                        elif len(data[j + 1]) == 19:
                            RMSE.append([epoch, data[j + 1][10], data[j + 1][14], data[j + 1][18]])
                        if i_training == n_trainings - 1:
                            if len(data[j + 1]) == 15:
                                RMSEs_training[-1].append([data[j + 1][8], data[j + 1][12]])
                            elif len(data[j + 1]) == 19:
                                RMSEs_training[-1].append([data[j + 1][8], data[j + 1][12],
                                                           data[j + 1][16]])
                        finished = True
                        break
                    lADS.append([data[j + 1][0], n_structures, n_structures_train, n_structures_fit,
                                 data[j][1][:-1], data[j][3][:-1], data[j][5][:-1]])
                    if len(data[j + 1]) == 15:
                        RMSE.append([data[j + 1][0], data[j + 1][10], data[j + 1][14]])
                    elif len(data[j + 1]) == 19:
                        RMSE.append([data[j + 1][0], data[j + 1][10], data[j + 1][14],
                                     data[j + 1][18]])
            else:
                if i_training > 0:
                    n_previous_epochs = RMSE[-1][0]
                else:
                    n_previous_epochs = 0
                for j in range(i + 3, n_data):
                    if data[j][0] == 'Final':
                        final_epoch.append(len(RMSE))
                        epoch = int(data[j - 1][0]) + 1 + n_previous_epochs
                        if len(data[j]) == 15:
                            RMSE.append([epoch, data[j][10], data[j][14]])
                        elif len(data[j]) == 19:
                            RMSE.append([epoch, data[j][10], data[j][14], data[j][18]])
                        if i_training == n_trainings - 1:
                            if len(data[j]) == 15:
                                RMSEs_training[-1].append([data[j][8], data[j][12]])
                            elif len(data[j]) == 19:
                                RMSEs_training[-1].append([data[j][8], data[j][12], data[j][16]])
                        finished = True
                        break
                    if len(data[j]) == 15:
                        RMSE.append([int(data[j][0]) + n_previous_epochs, data[j][10], data[j][14]])
                    elif len(data[j]) == 19:
                        RMSE.append([int(data[j][0]) + n_previous_epochs, data[j][10], data[j][14],
                                     data[j][18]])
        if not finished:
            sys.exit('ERROR: Output file {0} is not complete.'.format(output_files[i_training]))

    # append lists
    RMSEs[-1].append(RMSE)
    lADSs[-1].append(lADS)
    n_fits[-1].append(n_fit)
    final_epochs[-1] = final_epoch

    return RMSEs, lADSs, RMSEs_training, n_fits, final_epochs


####################################################################################################

def plot_RMSE(RMSEs, label_ensembles, relative_training_progress, epoch_ticks, RMSE_limits,
              energy_unit, raw_data, mode_legend, latex, save, output_name, output_type):
    '''
    Output: plot of training progress monitored by the test RMSE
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
            y_label = r'$\mathrm{RMSE}(E^\mathrm{test})' + units[0]
            index = 1
        elif output_name.endswith('forces'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{test})' + units[1]
            index = 2
        elif output_name.endswith('forces_sys'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{sys,test})' + units[1]
            index = 2
        elif output_name.endswith('forces_env'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{env,test})' + units[1]
            index = 3
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        if relative_training_progress:
            axis_labels = [r'$n_\mathrm{epoch}\,N_\mathrm{epochs}^{-1}$', y_label]
        else:
            axis_labels = [r'$n_\mathrm{epoch}\,/\,10^3$', y_label]
        ensemble_labels = [r'$\mathrm{' + i + r'}$' for i in label_ensembles]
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
            y_label = 'RMSE(E^test)' + units[0]
            index = 1
        elif output_name.endswith('forces'):
            y_label = 'RMSE(F_alpha,n^test)' + units[1]
            index = 2
        elif output_name.endswith('forces_sys'):
            y_label = 'RMSE(F_alpha,n^sys,test)' + units[1]
            index = 2
        elif output_name.endswith('forces_env'):
            y_label = 'RMSE(F_alpha,n^env,test)' + units[1]
            index = 3
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        if relative_training_progress:
            axis_labels = ['n_epoch N_epochs^-1', y_label]
        else:
            axis_labels = ['n_epoch / 10^3', y_label]
        ensemble_labels = label_ensembles

    # get colors
    n_colors = len(RMSEs)
    cmap = colormaps['inferno'].resampled(5 * n_colors + 1)
    colors_1 = [cmap(5 * i + 3) for i in range(n_colors)]
    colors_2 = [cmap(5 * i + 2) for i in range(n_colors)]

    # create figure and axis
    fig = plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    # plot data
    legend_symbols = []
    legend_texts = []
    xmax = []
    ymin = []
    ymax = []
    for i_ensemble in range(len(RMSEs)):
        RMSEs[i_ensemble][:, :, index] *= energy_conversion
        if relative_training_progress:
            x = RMSEs[i_ensemble][0, :, 0] / RMSEs[i_ensemble][0, -1, 0]
        else:
            x = RMSEs[i_ensemble][0, :, 0] / 1000.0
        legend_symbols.append([])
        if raw_data:
            for i_member in range(len(RMSEs[i_ensemble])):
                ax.plot(x, RMSEs[i_ensemble][i_member, :, index], linestyle='None', marker='.',
                        markersize=5, markeredgewidth=0, color=colors_1[i_ensemble], alpha=0.333)
            plot, = ax.plot([-100], [-100], linestyle='None', marker='.', markersize=10,
                            markeredgewidth=0, color=colors_1[i_ensemble], alpha=0.333)
            legend_symbols[i_ensemble].append(plot)
        xmax.append(x[-1])
        ymin.append(np.min(RMSEs[i_ensemble][:, :, index]))
        ymax.append(np.max(RMSEs[i_ensemble][:, :, index]))
    for i_ensemble in range(len(RMSEs)):
        RMSEs_mean = np.mean(RMSEs[i_ensemble][:, :, index], axis=0)
        if relative_training_progress:
            x = RMSEs[i_ensemble][0, :, 0] / RMSEs[i_ensemble][0, -1, 0]
        else:
            x = RMSEs[i_ensemble][0, :, 0] / 1000.0
        plot, = ax.plot(x, RMSEs_mean, linewidth=3, color=colors_2[i_ensemble],
                        label=ensemble_labels[i_ensemble])
        legend_symbols[i_ensemble].append(plot)
        legend_symbols[i_ensemble] = tuple(legend_symbols[i_ensemble])
        legend_texts.append(ensemble_labels[i_ensemble])
        RMSEs[i_ensemble][:, :, index] /= energy_conversion

    # set axis and figure properties
    ax.set_xlabel(axis_labels[0], fontsize=medium_fontsize)
    ax.set_ylabel(axis_labels[1], fontsize=medium_fontsize)
    if relative_training_progress:
        ax.set_xlim(0, 1)
    else:
        ax.set_xlim(0, np.max(np.array(xmax)))
    if RMSE_limits[index - 1] is None:
        ymin = np.min(np.array(ymin))
        ymax = np.max(np.array(ymax))
        yrange = ymax - ymin
        ax.set_ylim(max(0.0, ymin - 0.01 * yrange), ymax + 0.01 * yrange)
    else:
        ax.set_ylim(RMSE_limits[index - 1][0], RMSE_limits[index - 1][1])
    if epoch_ticks is not None:
        ax.set_xticks(epoch_ticks)
    ax.grid(linewidth=1.5)
    ax.legend(legend_symbols, legend_texts, handler_map={tuple: HandlerTuple(ndivide=None)},
              loc=0, ncol=1, columnspacing=0.75, numpoints=1, handlelength=1, handletextpad=0.5,
              fontsize=medium_fontsize)
    fig.tight_layout(rect=(-0.0375, -0.065, 1.04125, 1.06))
    if mode_legend not in ('all', 'energy', 'forces', 'forces_sys', 'forces_env', 'none'):
        print(f'WARNING: Mode for legend {mode_legend} is not implemented.\n'
              "Please use modes 'all', 'energy', 'forces', 'forces_sys', 'forces_env', or 'none'.\n"
              'All legends are shown.\n')
    if not (mode_legend == 'all' or output_name.endswith(mode_legend)):
        ax.legend((), frameon=False)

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

def plot_final_RMSE(RMSEs, final_RMSEs, label_ensembles, RMSE_limits, energy_unit, raw_data,
                    highlight_from_scratch, mode_legend, latex, save, output_name, output_type):
    '''
    Output: plot of training progress monitored by the intermediate final test RMSE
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
            y_label = r'$\mathrm{RMSE}(E^\mathrm{test})' + units[0]
            index = 1
        elif output_name.endswith('forces'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{test})' + units[1]
            index = 2
        elif output_name.endswith('forces_sys'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{sys,test})' + units[1]
            index = 2
        elif output_name.endswith('forces_env'):
            y_label = r'$\mathrm{RMSE}(F_{\alpha,n}^\mathrm{env,test})' + units[1]
            index = 3
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        axis_labels = [r'$n_\mathrm{epoch}\,N_\mathrm{epochs}^{-1}$', y_label]
        ensemble_labels = [r'$\mathrm{' + i + r'}$' for i in label_ensembles]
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
            y_label = 'RMSE(E^test)' + units[0]
            index = 1
        elif output_name.endswith('forces'):
            y_label = 'RMSE(F_alpha,n^test)' + units[1]
            index = 2
        elif output_name.endswith('forces_sys'):
            y_label = 'RMSE(F_alpha,n^sys,test)' + units[1]
            index = 2
        elif output_name.endswith('forces_env'):
            y_label = 'RMSE(F_alpha,n^env,test)' + units[1]
            index = 3
        else:
            sys.exit('ERROR: y-label is not implemented for {0}.'.format(output_name))
        axis_labels = ['n_epoch N_epochs^-1', y_label]
        ensemble_labels = label_ensembles

    # get colors
    n_colors = len(RMSEs)
    cmap = colormaps['inferno'].resampled(5 * n_colors + 1)
    colors_1 = [cmap(5 * i + 3) for i in range(n_colors)]
    colors_2 = [cmap(5 * i + 2) for i in range(n_colors)]

    # create figure and axis
    fig = plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    # plot data
    legend_symbols = []
    legend_texts = []
    xmax = []
    ymin = []
    ymax = []
    for i_ensemble in range(len(RMSEs)):
        RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index] *= energy_conversion
        x = RMSEs[i_ensemble][0, final_RMSEs[i_ensemble], 0] / RMSEs[i_ensemble][0, -1, 0]
        legend_symbols.append([])
        if raw_data:
            ax.fill_between(
                x, np.max(RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index], axis=0),
                np.min(RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index], axis=0),
                linewidth=0, color=colors_1[i_ensemble], alpha=0.25)
            for i_member in range(len(RMSEs[i_ensemble])):
                ax.plot(x, RMSEs[i_ensemble][i_member, final_RMSEs[i_ensemble], index],
                        linestyle='None', marker='.', markersize=10, markeredgewidth=0,
                        color=colors_1[i_ensemble], alpha=0.333)
            plot, = ax.plot([-100], [-100], linestyle='None', marker='.', markersize=10,
                            markeredgewidth=0, color=colors_1[i_ensemble], alpha=0.5)
            legend_symbols[i_ensemble].append(plot)
        xmax.append(x[-1])
        ymin.append(np.min(RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index]))
        ymax.append(np.max(RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index]))
    initial = []
    for i_ensemble in range(len(RMSEs)):
        RMSEs_mean = np.mean(RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index], axis=0)
        x = RMSEs[i_ensemble][0, final_RMSEs[i_ensemble], 0] / RMSEs[i_ensemble][0, -1, 0]
        initial.append([x[0], RMSEs_mean[0]])
        plot, = ax.plot(x, RMSEs_mean, linewidth=3, color=colors_2[i_ensemble],
                        label=ensemble_labels[i_ensemble])
        legend_symbols[i_ensemble].append(plot)
        legend_symbols[i_ensemble] = tuple(legend_symbols[i_ensemble])
        legend_texts.append(ensemble_labels[i_ensemble])
        RMSEs[i_ensemble][:, final_RMSEs[i_ensemble], index] /= energy_conversion
    initial = np.array(initial)
    if highlight_from_scratch:
        plot, = ax.plot(initial[:, 0], initial[:, 1], linestyle='dashed', linewidth=3,
                        color=(0.0, 0.0, 0.0, 1.0), label=ensemble_labels[i_ensemble])
        legend_symbols.append(tuple([plot]))
        if latex:
            legend_texts.append(r'$\mathrm{from\ scratch}$')
        else:
            legend_texts.append('from scratch')

    # set axis and figure properties
    ax.set_xlabel(axis_labels[0], fontsize=medium_fontsize)
    ax.set_ylabel(axis_labels[1], fontsize=medium_fontsize)
    xmin = np.min(initial[:, 0])
    ax.set_xlim(xmin - 0.01 * (1.0 - xmin), 1.01)
    if RMSE_limits[index - 1] is None:
        ymin = np.min(np.array(ymin))
        ymax = np.max(np.array(ymax))
        yrange = ymax - ymin
        ax.set_ylim(max(0.0, ymin - 0.01 * yrange), ymax + 0.01 * yrange)
    else:
        ax.set_ylim(RMSE_limits[index - 1][0], RMSE_limits[index - 1][1])
    ax.grid(linewidth=1.5)
    ax.legend(legend_symbols, legend_texts, handler_map={tuple: HandlerTuple(ndivide=None)},
              loc=0, ncol=1, columnspacing=0.75, numpoints=1, handlelength=1, handletextpad=0.5,
              fontsize=medium_fontsize)
    fig.tight_layout(rect=(-0.0375, -0.065, 1.04125, 1.06))
    if mode_legend not in ('all', 'energy', 'forces', 'forces_sys', 'forces_env', 'none'):
        print(f'WARNING: Mode for legend {mode_legend} is not implemented.\n'
              "Please use modes 'all', 'energy', 'forces', 'forces_sys', 'forces_env', or 'none'.\n"
              'All legends are shown.\n')
    if not (mode_legend == 'all' or output_name.endswith(mode_legend)):
        ax.legend((), frameon=False)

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

def plot_lADS(lADSs, i_ensemble, relative_training_progress, epoch_ticks, raw_data, fill_between,
              latex, save, output_name, output_type):
    '''
    Output: plot of training progress monitored by lADS properties
    '''
    # check settings for plot
    if raw_data and fill_between:
        sys.exit('ERROR: Plotting of raw data in fill-between style is not possible.')

    # get labels
    if latex:
        if relative_training_progress:
            axis_labels = [r'$n_\mathrm{epoch}\,N_\mathrm{epochs}^{-1}$', r'$N_\mathrm{conf}\,/\,10^3$']
        else:
            axis_labels = [r'$n_\mathrm{epoch}\,/\,10^3$', r'$N_\mathrm{conf}\,/\,10^3$']
        if fill_between:
            legend_labels = [r'$N_\mathrm{test}$', r'$N_\mathrm{train}^\mathrm{spare}$',
                             r'$N_\mathrm{fit}$', r'$N_\mathrm{incon}$',
                             r'$N_\mathrm{redun}$']
        else:
            legend_labels = [r'$N_\mathrm{test+train}$', r'$N_\mathrm{train}$',
                             r'$N_\mathrm{fit+redun+incon}$', r'$N_\mathrm{redun+incon}$',
                             r'$N_\mathrm{incon}$']
    else:
        if relative_training_progress:
            axis_labels = ['n_epoch N_epochs^-1', 'N_conf / 10^3']
        else:
            axis_labels = ['n_epoch / 10^3', 'N_conf / 10^3']
        if fill_between:
            legend_labels = ['N_test', 'N_train^spare', 'N_fit', 'N_incon', 'N_redun']
        else:
            legend_labels = ['N_test+train', 'N_train', 'N_(fit+redun+incon)', 'N_(redun+incon)', 'N_incon']

    # get colors
    n_colors = 5
    cmap = colormaps['inferno'].resampled(5 * n_colors + 1)
    colors_1 = [cmap(5 * i + 3) for i in range(n_colors)]
    colors_2 = [cmap(5 * i + 2) for i in range(n_colors)]

    # create figure and axis
    fig = plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.subplot2grid((1, 1), (0, 0), colspan=1, rowspan=1)

    # plot data
    lADSs_fit_mean = np.mean(lADSs[i_ensemble][:, :, 3], axis=0)
    lADSs_red_mean = np.mean(lADSs[i_ensemble][:, :, 4], axis=0)
    lADSs_inc_mean = (np.mean(lADSs[i_ensemble][:, :, 5], axis=0)
                      + np.mean(lADSs[i_ensemble][:, :, 6], axis=0))
    if relative_training_progress:
        x = lADSs[i_ensemble][0, :, 0] / lADSs[i_ensemble][0, -1, 0]
    else:
        x = lADSs[i_ensemble][0, :, 0] / 1000.0
    n_test_train = lADSs[i_ensemble][0, :, 1] / 1000.0
    n_train = lADSs[i_ensemble][0, :, 2] / 1000.0
    legend_symbols = [None, None, None, None, None]
    if fill_between:
        n_red_mean = lADSs_red_mean / 1000.0
        n_inc_red_mean = n_red_mean + lADSs_inc_mean / 1000.0
        n_fit_inc_red_mean = n_inc_red_mean + lADSs_fit_mean / 1000.0
        ax.fill_between(x, n_test_train, n_train, color=colors_2[3])
        ax.fill_between(x, n_train, n_fit_inc_red_mean, color=colors_2[1])
        ax.fill_between(x, n_fit_inc_red_mean, n_inc_red_mean, color=colors_2[4])
        ax.fill_between(x, n_inc_red_mean, n_red_mean, color=colors_2[2])
        ax.fill_between(x, n_red_mean, color=colors_2[0])
        colors_2_ordered = [colors_2[3], colors_2[1], colors_2[4], colors_2[2], colors_2[0]]
        for i in range(n_colors):
            plot, = ax.plot([-100], [-100], linewidth=10, color=colors_2_ordered[i],
                            label=legend_labels[i])
            legend_symbols[i] = [plot]
    else:
        n_inc_mean = lADSs_inc_mean / 1000.0
        n_red_inc_mean = n_inc_mean + lADSs_red_mean / 1000.0
        n_fit_red_inc_mean = n_red_inc_mean + lADSs_fit_mean / 1000.0
        plot, = ax.plot(x, n_test_train, linewidth=3, color=colors_2[0], label=legend_labels[0])
        legend_symbols[0] = [plot]
        plot, = ax.plot(x, n_train, linewidth=3, color=colors_2[1], label=legend_labels[1])
        legend_symbols[1] = [plot]
        if raw_data:
            for i_member in range(len(lADSs[i_ensemble])):
                n_inc = (lADSs[i_ensemble][i_member, :, 5] + lADSs[i_ensemble][i_member, :, 6]) / 1000.0
                n_red_inc = n_inc + lADSs[i_ensemble][i_member, :, 4] / 1000.0
                n_fit_red_inc = n_red_inc + lADSs[i_ensemble][i_member, :, 3] / 1000.0
                ax.plot(x, n_fit_red_inc, linestyle='None', marker='.', markersize=5,
                        markeredgewidth=0, color=colors_1[2], alpha=0.333)
                ax.plot(x, n_red_inc, linestyle='None', marker='.', markersize=5,
                        markeredgewidth=0, color=colors_1[3], alpha=0.333)
                ax.plot(x, n_inc, linestyle='None', marker='.', markersize=5,
                        markeredgewidth=0, color=colors_1[4], alpha=0.333)
            plot, = ax.plot([-100], [-100], linestyle='None', marker='.', markersize=10,
                            markeredgewidth=0, color=colors_1[2], alpha=0.333)
            legend_symbols[2] = [plot]
            plot, = ax.plot([-100], [-100], linestyle='None', marker='.', markersize=10,
                            markeredgewidth=0, color=colors_1[3], alpha=0.333)
            legend_symbols[3] = [plot]
            plot, = ax.plot([-100], [-100], linestyle='None', marker='.', markersize=10,
                            markeredgewidth=0, color=colors_1[4], alpha=0.333)
            legend_symbols[4] = [plot]
        else:
            legend_symbols[2] = []
            legend_symbols[3] = []
            legend_symbols[4] = []
        plot, = ax.plot(x, n_fit_red_inc_mean, linewidth=3, color=colors_2[2], label=legend_labels[2])
        legend_symbols[2].append(plot)
        plot, = ax.plot(x, n_red_inc_mean, linewidth=3, color=colors_2[3], label=legend_labels[3])
        legend_symbols[3].append(plot)
        plot, = ax.plot(x, n_inc_mean, linewidth=3, color=colors_2[4], label=legend_labels[4])
        legend_symbols[4].append(plot)
    for i in range(n_colors):
        legend_symbols[i] = tuple(legend_symbols[i])

    # set axis and figure properties
    ax.set_xlabel(axis_labels[0], fontsize=medium_fontsize)
    ax.set_ylabel(axis_labels[1], fontsize=medium_fontsize)
    if relative_training_progress:
        ax.set_xlim(0, 1)
    else:
        ax.set_xlim(0, lADSs[i_ensemble][0, -1, 0] / 1000.0)
    ax.set_ylim(0, 1.01 * lADSs[i_ensemble][0, -1, 1] / 1000.0)
    if epoch_ticks is not None:
        ax.set_xticks(epoch_ticks)
    ax.grid(linewidth=1.5)
    ax.legend(legend_symbols, legend_labels, handler_map={tuple: HandlerTuple(ndivide=None)},
              loc=2, ncol=1, columnspacing=0.75, numpoints=1, handlelength=1, handletextpad=0.5,
              fontsize=medium_fontsize)
    fig.tight_layout(rect=(-0.0375, -0.065, 1.04125, 1.06))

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
if energy_unit == 'eV':
    energy_conversion = 1.0
elif energy_unit == 'meV':
    energy_conversion = 1000.0
elif energy_unit == 'kJ/mol':
    energy_conversion = 1.602176634 * 60.2214076   # CODATA 2018
else:
    sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
             "Please use units 'eV', 'meV', or 'kJ/mol'.")

# Read output files
RMSEs = []
lADSs = []
RMSEs_training = []
n_fits = []
final_epochs = []
n_ensembles = len(output_files)
for i_ensemble in range(n_ensembles):
    RMSEs.append([])
    lADSs.append([])
    RMSEs_training.append([])
    n_fits.append([])
    final_epochs.append([])
    for i_member in range(len(output_files[i_ensemble])):
        RMSEs, lADSs, RMSEs_training, n_fits, final_epochs = read_output(
            output_files[i_ensemble][i_member], n_conformers[i_ensemble], training_fraction,
            fit_fractions[i_ensemble], adjust_fit_fractions[i_ensemble],  RMSEs, lADSs,
            RMSEs_training, n_fits, final_epochs)
    RMSEs[i_ensemble] = np.array(RMSEs[i_ensemble]).astype(float)
    lADSs[i_ensemble] = np.array(lADSs[i_ensemble]).astype(float)
    RMSEs_training[i_ensemble] = np.array(RMSEs_training[i_ensemble]).astype(float)
    n_fits[i_ensemble] = np.array(n_fits[i_ensemble])
    final_epochs[i_ensemble] = np.array(final_epochs[i_ensemble])

# Print test RMSEs
if energy_unit == 'eV':
    units = ['eV atom^-1', 'eV Ang^-1']
elif energy_unit == 'meV':
    units = ['meV atom^-1', 'meV Ang^-1']
elif energy_unit == 'kJ/mol':
    units = ['kJ mol^-1 atom^-1', 'kJ mol^-1 Ang^-1']
else:
    sys.exit(f'ERROR: Energy unit {energy_unit} is not implemented.\n'
             "Please use units 'eV', 'meV', or 'kJ/mol'.")
for i_ensemble in range(n_ensembles):
    RMSE_training_mean_final = np.mean(RMSEs_training[i_ensemble], axis=0)
    RMSE_training_std_final = np.std(RMSEs_training[i_ensemble], axis=0)
    RMSE_mean_final = np.mean(RMSEs[i_ensemble][:, -1, 1:], axis=0)
    RMSE_std_final = np.std(RMSEs[i_ensemble][:, -1, 1:], axis=0)
    print(f'{label_ensembles[i_ensemble]}\n'
          f'RMSE(E^train) = ({round(energy_conversion * RMSE_training_mean_final[0], 4):.4f} '
          f'+/- {round(energy_conversion * RMSE_training_std_final[0], 4):.4f}) {units[0]}\n'
          f'RMSE(F^train) = ({round(energy_conversion * RMSE_training_mean_final[1], 3):.3f} '
          f'+/- {round(energy_conversion * RMSE_training_std_final[1], 3):.3f}) {units[1]}')
    if len(RMSE_mean_final) == 3:
        print(f'RMSE(F_env^train) = ({round(energy_conversion * RMSE_training_mean_final[2], 3):.3f} '
              f'+/- {round(energy_conversion * RMSE_training_std_final[2], 3):.3f}) {units[1]}')
    print(f'RMSE(E^test) = ({round(energy_conversion * RMSE_mean_final[0], 4):.4f} '
          f'+/- {round(energy_conversion * RMSE_std_final[0], 4):.4f}) {units[0]}\n'
          f'RMSE(F^test) = ({round(energy_conversion * RMSE_mean_final[1], 3):.3f} '
          f'+/- {round(energy_conversion * RMSE_std_final[1], 3):.3f}) {units[1]}')
    if len(RMSE_mean_final) == 3:
        print(f'RMSE(F_env^test) = ({round(energy_conversion * RMSE_mean_final[2], 3):.3f} '
              f'+/- {round(energy_conversion * RMSE_std_final[2], 3):.3f}) {units[1]}')
    print('')

# Plot test RMSEs
plot_RMSE(RMSEs, label_ensembles, relative_training_progress, epoch_ticks, RMSE_limits,
          energy_unit, raw_data[0], mode_legend, latex, save, output_name + '_energy',
          output_type)
if len(RMSEs[0][0][0]) == 3:
    plot_RMSE(RMSEs, label_ensembles, relative_training_progress, epoch_ticks, RMSE_limits,
              energy_unit, raw_data[0], mode_legend, latex, save, output_name + '_forces',
              output_type)
else:
    plot_RMSE(RMSEs, label_ensembles, relative_training_progress, epoch_ticks, RMSE_limits,
              energy_unit, raw_data[0], mode_legend, latex, save, output_name + '_forces_sys',
              output_type)
    plot_RMSE(RMSEs, label_ensembles, relative_training_progress, epoch_ticks, RMSE_limits,
              energy_unit, raw_data[0], mode_legend, latex, save, output_name + '_forces_env',
              output_type)

# Plot intermediate final test RMSEs
if plot_final:
    plot_final_RMSE(
        RMSEs, final_epochs, label_ensembles, final_RMSE_limits, energy_unit, raw_data[0],
        highlight_from_scratch, mode_legend, latex, save, output_name + '_final_energy',
        output_type)
    if len(RMSEs[0][0][0]) == 3:
        plot_final_RMSE(
            RMSEs, final_epochs, label_ensembles, final_RMSE_limits, energy_unit, raw_data[0],
            highlight_from_scratch, mode_legend, latex, save, output_name + '_final_forces',
            output_type)
    else:
        plot_final_RMSE(
            RMSEs, final_epochs, label_ensembles, final_RMSE_limits, energy_unit, raw_data[0],
            highlight_from_scratch, mode_legend, latex, save, output_name + '_final_forces_sys',
            output_type)
        plot_final_RMSE(
            RMSEs, final_epochs, label_ensembles, final_RMSE_limits, energy_unit, raw_data[0],
            highlight_from_scratch, mode_legend, latex, save, output_name + '_final_forces_env',
            output_type)

# Print lADS properties
for i_ensemble in range(n_ensembles):
    if len(lADSs[i_ensemble][0]) > 0:
        training_final = (lADSs[i_ensemble][-1, -1, 2] - lADSs[i_ensemble][:, -1, 4]
                          - lADSs[i_ensemble][:, -1, 5] - lADSs[i_ensemble][:, -1, 6])
        training_final_mean = np.mean(training_final)
        training_final_std = np.std(training_final)
        inconsistent_final = lADSs[i_ensemble][:, -1, 5] + lADSs[i_ensemble][:, -1, 6]
        inconsistent_final_mean = np.mean(inconsistent_final)
        inconsistent_final_std = np.std(inconsistent_final)
        redundant_final_mean = np.mean(lADSs[i_ensemble][:, -1, 4])
        redundant_final_std = np.std(lADSs[i_ensemble][:, -1, 4])
        print(f'{label_ensembles[i_ensemble]}\n'
              f'N_conf = {round(lADSs[i_ensemble][-1, -1, 1], 0):.0f}\n'
              f'N_train = {round(lADSs[i_ensemble][-1, -1, 2], 0):.0f}\n'
              f'N_train^final = {round(training_final_mean, 0):.0f} '
              f'+/- {round(training_final_std, 0):.0f}\n'
              f'N_train^final / N_train = '
              f'{round(training_final_mean / lADSs[i_ensemble][-1, -1, 2], 3):.3f} '
              f'+/- {round(training_final_std / lADSs[i_ensemble][-1, -1, 2], 3):.3f}\n'
              f'N_incon = {round(inconsistent_final_mean, 0):.0f} '
              f'+/- {round(inconsistent_final_std, 0):.0f}\n'
              f'N_incon / N_train = '
              f'{round(inconsistent_final_mean / lADSs[i_ensemble][-1, -1, 2], 5):.5f} '
              f'+/- {round(inconsistent_final_std / lADSs[i_ensemble][-1, -1, 2], 5):.5f}\n'
              f'N_redun = {round(redundant_final_mean, 0):.0f} '
              f'+/- {round(redundant_final_std, 0):.0f}\n'
              f'N_redun / N_train = '
              f'{round(redundant_final_mean / lADSs[i_ensemble][-1, -1, 2], 3):.3f} '
              f'+/- {round(redundant_final_std / lADSs[i_ensemble][-1, -1, 2], 3):.3f}\n'
              f'sum(N_fit) = ({round(np.mean(n_fits[i_ensemble]) / 1000.0, 0):.0f} '
              f'+/- {round(np.std(n_fits[i_ensemble]) / 1000.0, 0):.0f}) * 1000\n')

# Plot lADS properties
for i_ensemble in range(n_ensembles):
    if len(lADSs[i_ensemble][0]) > 0:
        plot_lADS(
            lADSs, i_ensemble, relative_training_progress, epoch_ticks, raw_data[1], fill_between,
            latex, save, output_name + f'_lADS_{label_ensembles[i_ensemble]}', output_type)

# Show plots
plt.show()
