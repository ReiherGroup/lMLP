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
|\/\/\/\/\/\/\/\/\/\/\/\  Construct a Machine Learning Potential Ensemble   /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Input and output settings
# format of the generalization setting files
# value: 'lMLP'
generalization_setting_format = 'lMLP'
# directory of the generalization setting files
# value: string
generalization_setting_dir = 'generalization'
# names of the generalization setting input files
# value: list of strings
generalization_setting_files = [f'lMLP_setting_{i:03}.ini' for i in range(20)]
# name of the generalization setting output file for the ensemble
# value: string
generalization_setting_file_ensemble = 'lMLP_setting.ini'

# Selection settings
# MSE(E) is multiplied by MSE_E_scaling and MSE(F) is not scaled
# value: float (MSE_E_scaling >= 0)
MSE_E_scaling = 50.0**2
# number of ensemble members
# value: int (n_ensemble > 0)
n_ensemble = 10
# string: directory for the new generalization setting file and the selected generalization files,
# None: new generalization setting file is only written to the generalization setting directory
# value: string or None
generalization_dir_new = 'generalization_ensemble'

####################################################################################################

####################################################################################################

from ast import literal_eval
from os import path
from pathlib import Path
from shutil import copy
import configparser
import sys
import numpy as np


####################################################################################################

####################################################################################################

def check_settings():
    '''
    Implementation: int: n_ensemble
                    float: MSE_E_scaling
                    string: generalization_setting_dir, generalization_setting_file_ensemble,
                            generalization_dir_new
                    list: generalization_setting_files
    '''
    # check int settings
    if not isinstance(n_ensemble, int):
        sys.exit('ERROR: n_ensemble has to be of type int instead of {0}.'.format(
            n_ensemble.__class__.__name__))
    elif n_ensemble <= 0:
        sys.exit('ERROR: n_ensemble has to be larger than 0 instead of {0}.'.format(
            n_ensemble))

    # check float settings
    if not isinstance(MSE_E_scaling, float):
        sys.exit('ERROR: MSE_E_scaling has to be of type float instead of {0}.'.format(
            MSE_E_scaling.__class__.__name__))
    elif MSE_E_scaling < 0.0:
        sys.exit('ERROR: MSE_E_scaling has to be larger than or equal to 0 instead of {0}.'.format(
            MSE_E_scaling))

    # check string settings
    if not isinstance(generalization_setting_dir, str):
        sys.exit('ERROR: generalization_setting_dir has to be of type str instead of {0}.'.format(
            generalization_setting_dir.__class__.__name__))
    if not isinstance(generalization_setting_file_ensemble, str):
        sys.exit('ERROR: generalization_setting_file_ensemble has to be of type str instead of {0}.'.format(
            generalization_setting_file_ensemble.__class__.__name__))
    if not (isinstance(generalization_dir_new, str) or generalization_dir_new is None):
        sys.exit('ERROR: generalization_dir_new has to be of type str or None instead of {0}.'.format(
            generalization_dir_new.__class__.__name__))

    # check list settings
    if not isinstance(generalization_setting_files, list):
        sys.exit('ERROR: generalization_setting_files has to be of type list instead of {0}.'.format(
            generalization_setting_files.__class__.__name__))
    else:
        if len(generalization_setting_files) < 1:
            sys.exit('ERROR: generalization_setting_files has to contain at least one entry.')
        for i in generalization_setting_files:
            if not isinstance(i, str):
                sys.exit('ERROR: List entries of generalization_setting_files have to be of type str '
                         'instead of {0}.'.format(i.__class__.__name__))


####################################################################################################

def read_generalization_setting(generalization_setting_format, generalization_setting_file,
                                generalization_setting_str):
    '''
    Implementation: lMLP

    Return: generalizazion_settings
    '''
    # implemented file formats
    generalization_setting_format_list = ['lMLP']

    # check existance of file
    if not path.isfile(generalization_setting_file):
        sys.exit('ERROR: Generalization setting file {0} does not exist.'.format(
            generalization_setting_file))

    # read file format lMLP
    if generalization_setting_format == 'lMLP':
        generalizazion_settings, generalization_setting_str = read_settings(
            generalization_setting_file, generalization_setting_str)

    # not implemented file format
    else:
        print('ERROR: Generalization setting format {0} is not yet implemented.'
              .format(generalization_setting_format),
              '\nPlease use one of the following formats:')
        for gen_set_format in generalization_setting_format_list:
            print('{0}'.format(gen_set_format))
        sys.exit()

    return generalizazion_settings, generalization_setting_str


####################################################################################################

def read_settings(generalization_setting_file, generalization_setting_str):
    '''
    Return: generalizazion_settings
    '''
    # initialize configparser
    config = configparser.ConfigParser()
    files = config.read(generalization_setting_file)

    # check generalization setting file
    if len(files) != 1:
        sys.exit('ERROR: Generalization setting file {0} does not exist or is broken.'.format(
            generalization_setting_file))

    # check if generalization settings match for the ensemble members
    settings = config['settings']
    settings_str = (
        settings['generalization_format'] + settings['model_type'] + settings['element_types']
        + settings['descriptor_type'] + settings['descriptor_radial_type']
        + settings['descriptor_angular_type'] + settings['descriptor_scaling_type']
        + settings['n_descriptors'] + settings['scale_shift_layer']
        + settings['n_neurons_hidden_layers'] + settings['activation_function_type']
        + settings['dtype_torch'] + settings['QMMM'] + settings['MM_atomic_charge_max'])
    if generalization_setting_str is None:
        generalization_setting_str = settings_str
    else:
        if generalization_setting_str != settings_str:
            sys.exit('ERROR: The generalization settings do not match for the ensemble members.')

    return config, generalization_setting_str


####################################################################################################

def write_generalization_setting(generalization_setting_format, generalization_setting_file,
                                 generalization_setting):
    '''
    Implementation: lMLP

    Output: Generalization setting file
    '''
    # implemented generalization setting formats
    generalization_setting_format_list = ['lMLP']

    # create generalization setting directory if it does not exist
    Path(generalization_setting_file).parent.mkdir(parents=True, exist_ok=True)

    # write lMLP generalization setting
    if generalization_setting_format == 'lMLP':
        write_setting(generalization_setting_file, generalization_setting)

    # not implemented generalization setting format
    else:
        print('ERROR: Generalization setting format {0} is not yet implemented.'
              .format(generalization_setting_format),
              '\nPlease use one of the following formats:')
        for gen_set_format in generalization_setting_format_list:
            print('{0}'.format(gen_set_format))
        sys.exit()


####################################################################################################

def write_setting(generalization_setting_file, generalization_setting):
    '''
    Output: setting.ini file
    '''
    # write generalization setting file
    with open(generalization_setting_file, 'w', encoding='utf-8') as f:
        generalization_setting.write(f)


####################################################################################################

####################################################################################################

# Check settings
check_settings()

# Read individual generalization setting files
ensemble = []
test_RMSEs = []
generalization_setting_str = None
for gen_set_file in generalization_setting_files:
    generalization_setting_file = generalization_setting_dir + '/' + gen_set_file
    generalization_setting, generalization_setting_str = read_generalization_setting(
        generalization_setting_format, generalization_setting_file, generalization_setting_str)
    ensemble.append(literal_eval(generalization_setting['settings']['ensemble'])[0])
    test_RMSEs.append(literal_eval(generalization_setting['settings']['test_RMSEs'])[0])
ensemble = np.array(ensemble)
test_RMSEs = np.array(test_RMSEs)

# Set up ensemble
if len(test_RMSEs[0]) == 2:
    selection = np.sort(np.argsort(
        MSE_E_scaling * test_RMSEs[:, 0]**2 + test_RMSEs[:, 1]**2)[:n_ensemble])
else:
    selection = np.sort(np.argsort(
        MSE_E_scaling * test_RMSEs[:, 0]**2 + test_RMSEs[:, 1]**2 + test_RMSEs[:, 2]**2)[:n_ensemble])
print('RMSEs of selected ensemble members:\n', test_RMSEs[selection],
      '\n\nRMSEs of deselected ensemble members:\n', test_RMSEs[np.array(
          [i for i in range(len(generalization_setting_files)) if i not in selection])])
ensemble = ensemble[selection].tolist()
test_RMSEs = test_RMSEs[selection].tolist()
generalization_setting.set('settings', 'ensemble', f'{ensemble}')
generalization_setting.set('settings', 'test_RMSEs', f'{test_RMSEs}')

# Write generalization setting file for the ensemble
generalization_setting_file = generalization_setting_dir + '/' + generalization_setting_file_ensemble
write_generalization_setting(
    generalization_setting_format, generalization_setting_file, generalization_setting)

# Create new generalization directory
if generalization_dir_new is not None and generalization_dir_new != '':
    Path(generalization_dir_new).mkdir(parents=True, exist_ok=True)
    copy(generalization_setting_file, generalization_dir_new)
    for gen_file in ensemble:
        copy(gen_file, generalization_dir_new)
