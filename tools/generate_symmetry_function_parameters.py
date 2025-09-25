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
|\/\/\/\/\/\/\/\/\/\/\/\     Generation of Symmetry Function Parameters     /\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/                                                    \/\/\/\/\/\/\/\/\/\/\/\|
|\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/|
|/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\/\|
'''

####################################################################################################

####################################################################################################

# Radial symmetry function settings
# cutoff radius of interactions in Angstrom
# value: float (R_c >> R_min)
R_c = 6.0
# scaling function type
# value: 'linear' (recommended), 'crss', 'sqrt'
scaling_type = 'linear'
# enable construction of all different eta and xi parameters (if descriptor_format == 'eeACSF')
# value: boolean
all_different = False
# combined radial and cutoff function type
# value: 'bump' (recommended), 'gaussian_bump', 'gaussian_cos'
radial_type = 'bump'
# identification numbers of radial symmetry function subtypes (if descriptor_format == 'eeACSF')
# value: list of integers
subtypes_rad = [0, 1, 2, 4, 5]
# order of radial subtypes for eta parameter construction (if all_different == True)
# value: list of integers
subtypes_rad_order = [2, 0, 3, 4, 1]
# Radial eta parameters construction settings
# scheme for the construction of radial eta parameters
# value: 'G_value' (recommended), 'turning_point'
mode_rad_eta = 'G_value'
# number of eta parameters for radial symmetry functions
# value: integer (n_eta_rad > 0)
n_eta_rad = 5
# minimal possible value of eta for radial symmetry functions
# value: float (eta_min >= 0)
eta_min = 1.0
# rad_sym_func(R_min, eta_max) = G_min in Angstrom
# value: float (0 < R_min << R_c)
R_min = 0.85
# radial symmetry function value at R_min
# value: float (G_ref <= G_min < 1)
G_min = 2.0 / 3.0
# radial symmetry function reference G_value for spacing
# value: float (0 < G_ref <= G_min)
G_ref = 0.5
# scheme for the spacing of the radial symmetry functions
# value: 'equal' (recommended), 'individual'
spacing_rad = 'equal'
# relative R values from 0 at rad_sym_func(R, eta_max) = G_ref to 1 at
# rad_sym_func(R, eta_min) = G_ref (if spacing_rad == 'individual')
# value: list of n_eta_rad floats (0 <= relative_positions[i] <= 1)
relative_positions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 2 / 3.0, 5 / 6.0, 1.0]

# Angular symmetry function settings
# angular function type
# value: 'bump' (recommended), 'cos', 'cos_int'
angular_type = 'bump'
# identification numbers of angular symmetry function subtypes (if descriptor_format == 'eeACSF')
# value: list of integers
subtypes_ang = [0, 1, 2, 4, 5, 7, 8, 10, 11]
# order of angular subtypes for xi parameter construction (if all_different == True)
# value: list of integers
subtypes_ang_order = [4, 0, 6, 8, 2, 1, 5, 7, 3]
# Zeta parameters construction settings
# zeta values (if angular_type == 'cos')
# value: list of integers
zetas = [1]
# Xi parameters construction settings
# scheme for the construction of xi parameters
# value: 'G_value' (recommended), 'None'
mode_ang_xi = 'G_value'
# number of xi parameters for angular symmetry functions
# value: integer (n_xi > 0)
n_xi = 3
# minimal possible value of xi
# value: float (xi_min >= 1)
xi_min = 1.0
# maximal possible value of xi
# value: float (xi_max > xi_min)
xi_max = 35.0
# angular symmetry function reference G_value for spacing
# value: float (0 < G_ang_ref < 1)
G_ang_ref = 0.5
# scheme for the spacing of the angular symmetry functions (if angular_type == 'bump')
# value: 'equal' (recommended), 'xi_min'
spacing_ang = 'equal'
# Angular eta parameters construction settings
# scheme for the construction of angular eta parameters (if all_different == False)
# value: 'min' (recommended), 'list'
mode_ang_eta = 'min'
# indices of radial eta parameters used in the construction of angular eta parameters
# (if all_different == False)
# value: list of integers (0 <= eta_indices[i] < n_eta_rad)
eta_indices = [3]
# number of angular eta parameters (if all_different == True)
# value: integer (n_eta_ang >= 1)
n_eta_ang = 2

# Output settings
# accuracy of the resulting parameters
# value: float (accuracy << 1)
accuracy = 0.000001
# format of the descriptor file
# value: 'eeACSF', 'ACSF'
descriptor_format = 'eeACSF'
# path/name of the resulting descriptor file
# value: string
descriptor_file = 'eeACSF_bump_bump_linear_6.dat'

####################################################################################################

####################################################################################################

import sys
import numpy as np
from numpy import pi
from numba import jit


####################################################################################################

####################################################################################################

ncfjit = jit(nopython=True, cache=True, fastmath=True)


####################################################################################################

####################################################################################################

@ncfjit
def rad_bump(R, eta, R_c):
    '''
    Return: rad
    '''
    # calculate bump combined radial and cutoff function
    rad = np.exp(eta - eta / (1.0 - (R / R_c)**2))

    return rad


####################################################################################################

@ncfjit
def drad_bump(R, eta, R_c):
    '''
    Return: drad
    '''
    # calculate bump combined radial and cutoff function and its derivative
    x = 1.0 - (R / R_c)**2
    rad = np.exp(eta - eta / x)
    drad = rad * ((-2.0 * eta / R_c**2) * R / x**2)

    return drad


####################################################################################################

@ncfjit
def rad_gaussian_bump(R, eta, R_c):
    '''
    Return: rad
    '''
    # calculate Gaussian radial function
    e = np.exp(-eta * R**2)

    # calculate bump cutoff function
    b = np.exp(1.0 - 1.0 / (1.0 - (R / R_c)**2))

    # calculate combined radial and cutoff function
    rad = e * b

    return rad


####################################################################################################

@ncfjit
def drad_gaussian_bump(R, eta, R_c):
    '''
    Return: drad
    '''
    # calculate Gaussian radial function and its derivative
    e = np.exp(-eta * R**2)
    de_e = (-2.0 * eta) * R

    # calculate bump cutoff function and its derivative
    x = 1.0 - (R / R_c)**2
    b = np.exp(1.0 - 1.0 / x)
    db_b = (-2.0 / R_c**2) * R / x**2

    # calculate combined radial and cutoff function derivative
    drad = e * b * (db_b + de_e)

    return drad


####################################################################################################

@ncfjit
def rad_gaussian_cos(R, eta, R_c):
    '''
    Return: rad
    '''
    # calculate Gaussian radial function
    e = np.exp(-eta * R**2)

    # calculate cosine cutoff function
    c = 0.5 + 0.5 * np.cos((pi / R_c) * R)

    # calculate combined radial and cutoff function
    rad = e * c

    return rad


####################################################################################################

@ncfjit
def drad_gaussian_cos(R, eta, R_c):
    '''
    Return: drad
    '''
    # calculate Gaussian radial function and its derivative
    e = np.exp(-eta * R**2)
    de_e = (-2.0 * eta) * R

    # calculate cosine cutoff function and its derivative
    x = (pi / R_c) * R
    c = 0.5 + 0.5 * np.cos(x)
    dc = (-0.5 * pi / R_c) * np.sin(x)

    # calculate combined radial and cutoff function derivative
    drad = e * (dc + de_e * c)

    return drad


####################################################################################################

@ncfjit
def ang_bump(theta, xi_ijk):
    '''
    Return: ang
    '''
    # calculate bump angular function
    ang = np.exp(xi_ijk - xi_ijk / (1.0 - (theta / pi)**2))

    return ang


####################################################################################################

@ncfjit
def dang_bump(theta, xi_ijk):
    '''
    Return: dang
    '''
    # calculate bump angular function and its derivative
    x = 1.0 - (theta / pi)**2
    ang = np.exp(xi_ijk - xi_ijk / x)
    dang = ang * ((-2.0 / pi**2) * xi_ijk) * theta / x**2

    return dang


####################################################################################################

@ncfjit
def ang_cos(theta, xi_ijk):
    '''
    Return: ang
    '''
    # calculate cosine angular function
    ang = (0.5 + 0.5 * np.cos(theta))**xi_ijk

    return ang


####################################################################################################

@ncfjit
def dang_cos(theta, xi_ijk):
    '''
    Return: dang
    '''
    # calculate cosine angular function and its derivative
    dang = (0.5 * xi_ijk) * (0.5 + 0.5 * np.cos(theta))**(xi_ijk - 1.0)

    return dang


####################################################################################################

@ncfjit
def scale_linear(G):
    '''
    Return: scale
    '''
    # calculate linear scaling function
    return G


####################################################################################################

@ncfjit
def dscale_linear(G):
    '''
    Return: dscale
    '''
    # calculate linear scaling function derivative
    return np.ones(len(G))


####################################################################################################

@ncfjit
def scale_inv_linear(G):
    '''
    Return: scale_inv
    '''
    # calculate inverse linear scaling function
    return G


####################################################################################################

@ncfjit
def scale_sqrt(G):
    '''
    Return: scale
    '''
    # calculate square root scaling function
    return np.sqrt(G)


####################################################################################################

@ncfjit
def dscale_sqrt(G):
    '''
    Return: dscale
    '''
    # calculate square root scaling function derivative
    return 0.5 / np.sqrt(G)


####################################################################################################

@ncfjit
def scale_inv_sqrt(G):
    '''
    Return: scale_inv
    '''
    # calculate inverse square root scaling function
    return G**2


####################################################################################################

@ncfjit
def scale_crss(G):
    '''
    Return: scale
    '''
    # calculate cube root-scaled-shifted scaling function
    return 3.0 * ((G + 1.0)**(1.0 / 3.0) - 1.0)


####################################################################################################

@ncfjit
def dscale_crss(G):
    '''
    Return: dscale
    '''
    # calculate cube root-scaled-shifted scaling function derivative
    return (G + 1.0)**(-2.0 / 3.0)


####################################################################################################

@ncfjit
def scale_inv_crss(G):
    '''
    Return: scale__inv
    '''
    # calculate inverse cube root-scaled-shifted scaling function
    return (G / 3.0 + 1.0)**3 - 1.0


####################################################################################################

####################################################################################################

# Define unit conversion factors
Bohr2Angstrom = 0.529177210903   # CODATA 2018

# Conversion of units
R_c /= Bohr2Angstrom
R_min /= Bohr2Angstrom

# Prepare accuracy settings
accuracy /= 10.0
rounding_acc = int(np.log10(1.0 / accuracy) - 0.5)

# Get scaling, radial, and angular function types
# get scaling function types
if scaling_type == 'crss':
    scale_func = scale_crss
    dscale_func = dscale_crss
    scale_inv_func = scale_inv_crss
elif scaling_type == 'linear':
    scale_func = scale_linear
    dscale_func = dscale_linear
    scale_inv_func = scale_inv_linear
elif scaling_type == 'sqrt':
    scale_func = scale_sqrt
    dscale_func = dscale_sqrt
    scale_inv_func = scale_inv_sqrt
else:
    print('ERROR: Scaling type {0} is not yet implemented.'.format(scaling_type),
          '\nPlease use one of the following types:')
    for i in ['crss', 'linear', 'sqrt']:
        print('{0}'.format(i))
    sys.exit()
# get radial function types and eta_max
if radial_type == 'bump':
    rad_func = rad_bump
    drad_func = drad_bump
    # calculation of maximal radial eta parameter
    eta_max = np.log(scale_inv_func(G_min)) / np.log(rad_func(R_min, 1.0, R_c))
elif radial_type == 'gaussian_bump':
    rad_func = rad_gaussian_bump
    drad_func = drad_gaussian_bump
    # calculation of maximal radial eta parameter
    eta_max = -np.log(scale_inv_func(G_min) / rad_func(R_min, 0.0, R_c)) / R_min**2
elif radial_type == 'gaussian_cos':
    rad_func = rad_gaussian_cos
    drad_func = drad_gaussian_cos
    # calculation of maximal radial eta parameter
    eta_max = -np.log(scale_inv_func(G_min) / rad_func(R_min, 0.0, R_c)) / R_min**2
else:
    print('ERROR: Radial type {0} is not yet implemented.'.format(radial_type),
          '\nPlease use one of the following types:')
    for i in ['bump', 'gaussian_bump', 'gaussian_cos']:
        print('{0}'.format(i))
    sys.exit()
# get angular function types
if angular_type == 'bump':
    ang_func = ang_bump
    dang_func = dang_bump
    # set lambda parameters
    lambda_para = (0, 1)
    # set zeta parameters
    zetas = [0]
    # calculate minimal and maximal theta and minimal xi values for equal spacing
    if spacing_ang == 'equal':
        theta_min = pi / (2.0 * n_xi + 1.0)
        theta_max = (2.0 * n_xi - 1.0) * theta_min
        xi_min = np.log(G_ang_ref) / (1.0 - 1.0 / (1.0 - (theta_max / pi)**2))
    # calculate minimal and maximal theta values for xi_min spacing
    elif spacing_ang == 'xi_min':
        theta_max = pi * np.sqrt(1.0 - 1.0 / (1.0 - np.log(G_ang_ref) / xi_min))
        theta_min = theta_max / float(n_xi)
    # not implemented spacing scheme
    else:
        print('ERROR: Angular spacing type {0} is not yet implemented.'.format(spacing_ang),
              '\nPlease use one of the following spacing types:')
        for mode in ['equal', 'xi_min']:
            print('{0}'.format(mode))
        sys.exit()
elif angular_type in ('cos', 'cos_int'):
    ang_func = ang_cos
    dang_func = dang_cos
    # set lambda parameters
    lambda_para = (1, -1)
    # calculate maximal theta value
    theta_max = np.arccos(2.0 * G_ang_ref**(1.0 / xi_min) - 1.0)
    theta_min = theta_max / float(n_xi)
else:
    print('ERROR: Angular type {0} is not yet implemented.'.format(angular_type),
          '\nPlease use one of the following types:')
    for i in ['cos']:
        print('{0}'.format(i))
    sys.exit()

# Calculation of radial parameters
# initialize arrays
R = np.arange(accuracy, R_c, accuracy)
eta_para = [eta_min]
eta = np.arange(eta_min + accuracy, eta_max, accuracy)
# initialize construction of all different radial eta eeACSF parameters
if all_different:
    if descriptor_format != 'eeACSF':
        sys.exit('ERROR: All different parameter construction is only available for eeACSFs.')
    n_subtypes_rad = len(subtypes_rad)
    if n_subtypes_rad != len(subtypes_rad_order):
        sys.exit('ERROR: The lengths of subtypes_rad and subtypes_rad_order do not match ({0} != {1}).'
                 .format(n_subtypes_rad, len(subtypes_rad_order)))
    n_eta_rad *= n_subtypes_rad
# mode: spacing refers to R at G_ref
if mode_rad_eta == 'G_value':
    # calculate minimal R value for spacing
    G = scale_func(rad_func(R, eta_max, R_c))
    R_min = R[np.argmax(G < G_ref) - 1]
    # calculate maximal R value for spacing
    G = scale_func(rad_func(R, eta_min, R_c))
    R_max = R[np.argmax(G < G_ref) - 1]
    # calculate reference R values for equal spacing
    if spacing_rad == 'equal':
        R_ref = np.linspace(R_min, R_max, n_eta_rad)
    # calculate reference R values for individual spacing
    elif spacing_rad == 'individual':
        R_ref = (R_max - R_min) * np.array(relative_positions) + R_min
    # not implemented spacing scheme
    else:
        print('ERROR: Radial spacing type {0} is not yet implemented.'.format(spacing_rad),
              '\nPlease use one of the following spacing types:')
        for mode in ['equal', 'individual']:
            print('{0}'.format(mode))
        sys.exit()
    # determine eta parameters which fulfill the requested spacing
    for R in R_ref[-2:-len(R_ref):-1]:
        G = scale_func(rad_func(R, eta, R_c))
        eta_para.append(eta[np.argmax(G < G_ref)])
        if eta_para[-1] < 2 * accuracy:
            sys.exit('ERROR: Accuracy needs to be set to a smaller value for these settings '
                     'or n_eta_rad needs to be decreased.')
    eta_para.append(eta_max)
# mode: spacing refers to R at turning points of radial ACSFs
elif mode_rad_eta == 'turning_point':
    # calculate minimal R value for spacing
    R_min = R[np.argmin(drad_func(R, eta_max, R_c) * dscale_func(rad_func(R, eta_max, R_c)))]
    # calculate maximal R value for spacing
    R_max = R[np.argmin(drad_func(R, eta_min, R_c) * dscale_func(rad_func(R, eta_min, R_c)))]
    # calculate the turning points of radial ACSFs for all eta parameters
    R = np.arange(R_min + accuracy, R_max, accuracy)
    R_turning = R[[np.argmin(drad_func(R, e, R_c) * dscale_func(rad_func(R, e, R_c))) for e in eta]]
    # calculate reference R values for equal spacing
    if spacing_rad == 'equal':
        R_ref = np.linspace(R_min, R_max, n_eta_rad)
    # calculate reference R values for individual spacing
    elif spacing_rad == 'individual':
        R_ref = (R_max - R_min) * np.array(relative_positions) + R_min
    # not implemented spacing scheme
    else:
        print('ERROR: Radial spacing type {0} is not yet implemented.'.format(spacing_rad),
              '\nPlease use one of the following spacing types:')
        for mode in ['equal', 'individual']:
            print('{0}'.format(mode))
        sys.exit()
    # determine eta parameters which fulfill the requested spacing
    for R in R_ref[-2:-len(R_ref):-1]:
        eta_para.append(eta[np.argmax(R_turning < R)])
        if eta_para[-1] < 2.0 * accuracy:
            sys.exit('ERROR: Accuracy needs to be set to a smaller value for these settings '
                     'or n_eta_rad needs to be decreased.')
    eta_para.append(eta_max)
# not implemented mode
else:
    print('ERROR: Mode {0} is not yet implemented for radial eeACSFs.'.format(mode_rad_eta),
          '\nPlease use one of the following modes:')
    for mode in ['G_value', 'turning_point']:
        print('{0}'.format(mode))
    sys.exit()
# order parameters in construction of all different radial eta eeACSF parameters
if all_different:
    n_eta_rad = n_eta_rad // n_subtypes_rad
    eta_para = np.array(eta_para)[np.tile(np.array(subtypes_rad_order), n_eta_rad)
                                  + n_subtypes_rad * np.repeat(np.arange(n_eta_rad), n_subtypes_rad)]

# Calculation of angular parameters
# check if calculation is requested
if mode_ang_xi != 'None':
    # Calculation of xi parameters
    # initialize construction of all different xi eeACSF parameters
    if all_different:
        n_subtypes_ang = len(subtypes_ang)
        if n_subtypes_ang != len(subtypes_ang_order):
            sys.exit('ERROR: The lengths of subtypes_ang and subtypes_ang_order do not match ({0} != {1}).'
                     .format(n_subtypes_ang, len(subtypes_ang_order)))
        n_xi *= n_subtypes_ang
    # mode: spacing refers to R at G_ref
    if mode_ang_xi == 'G_value':
        # initialize arrays
        xi_para = [xi_min]
        if n_xi > 1:
            xi = np.arange(xi_min + accuracy, xi_max, accuracy)
            # calculate theta values for spacing
            theta_ref = np.linspace(theta_min, theta_max, n_xi)
            # determine xi parameters which fulfill the requested spacing
            for theta in theta_ref[-2:-len(theta_ref) - 1:-1]:
                G = ang_func(theta, xi)
                xi_para.append(xi[np.argmax(G < G_ang_ref)])
                if xi_para[-1] < xi_min + 2.0 * accuracy:
                    sys.exit('ERROR: xi_max needs to be increased for these settings.')
    # not implemented mode
    else:
        print('ERROR: Mode {0} is not yet implemented for xi values of angular eeACSFs.'
              .format(mode_ang_xi),
              '\nPlease use one of the following modes:')
        for mode in ['G_value', 'None']:
            print('{0}'.format(mode))
        sys.exit()
    # order parameters in construction of all different xi eeACSF parameters
    if all_different:
        n_xi = n_xi // n_subtypes_ang
        xi_para = np.array(xi_para)[np.tile(np.array(subtypes_ang_order), n_xi)
                                    + n_subtypes_ang * np.repeat(np.arange(n_xi), n_subtypes_ang)]

    # Calculation of eta parameters
    # get parameters in construction of all different angular eta eeACSF parameters
    if all_different:
        # initialize arrays
        R = np.arange(R_c / 2.0 - accuracy, R_c / 2.0 + 1.5 * accuracy, accuracy)
        eta = np.arange(eta_min, eta_max / 10.0, accuracy / 10.0)
        # calculate minimum of derivative of radial part of angular ACSF
        R_turning = R[[np.argmin(
            2.0 * rad_func(R, e, R_c) * drad_func(R, e, R_c)
            * dscale_func(rad_func(R, e, R_c)**2)) for e in eta]]
        # construct list of angular eta parameters
        eta_ang_para = [eta[np.argmax(R_turning < R_c / 2.0)]]
        # initialize arrays
        R = np.arange(accuracy, R_c, accuracy)
        eta = np.arange(2.0 * eta_ang_para[0] + accuracy, eta_max, accuracy)
        # mode: spacing refers to R at G_ref
        # calculate minimal R value for spacing
        G = scale_func(rad_func(R, eta_max, R_c))
        R_min = R[np.argmax(G < G_ref) - 1]
        # calculate maximal R value for spacing
        G = scale_func(rad_func(R, 2.0 * eta_ang_para[0], R_c))
        R_max = R[np.argmax(G < G_ref) - 1]
        # calculate reference R values for equal spacing
        R_ref = np.linspace(R_min, R_max, n_eta_ang * n_subtypes_ang)
        # determine eta parameters which fulfill the requested spacing
        for R in R_ref[-2:-len(R_ref):-1]:
            G = scale_func(rad_func(R, eta, R_c))
            eta_ang_para.append(eta[np.argmax(G < G_ref)] / 2.0)
            if eta_ang_para[-1] < 2 * accuracy:
                sys.exit('ERROR: Accuracy needs to be set to a smaller value for these settings '
                         'or n_eta_rad needs to be decreased.')
        eta_ang_para.append(eta_max / 2.0)
        eta_ang_para = np.array(eta_ang_para)[
            np.tile(np.array(subtypes_ang_order), n_eta_ang)
            + n_subtypes_ang * np.repeat(np.arange(n_eta_ang), n_subtypes_ang)]
    else:
        # mode: angular eta values from list of radial eta values
        if mode_ang_eta == 'list':
            # construct list of angular eta parameters
            eta_ang_para = []
            for eta_index in eta_indices:
                eta_ang_para.append(eta_para[eta_index] / 2.0)
        # mode: minimal angular eta value refers to minimum of dG_ang/dR at R=R_c/2
        # plus angular eta values from list of radial eta values
        elif mode_ang_eta == 'min':
            # initialize arrays
            R = np.arange(R_c / 2.0 - accuracy, R_c / 2.0 + 1.5 * accuracy, accuracy)
            eta = np.arange(eta_min, eta_max / 10.0, accuracy / 10.0)
            # calculate minimum of derivative of radial part of angular ACSF
            R_turning = R[[np.argmin(
                2.0 * rad_func(R, e, R_c) * drad_func(R, e, R_c)
                * dscale_func(rad_func(R, e, R_c)**2)) for e in eta]]
            # construct list of angular eta parameters
            eta_ang_para = [eta[np.argmax(R_turning < R_c / 2.0)]]
            for eta_index in eta_indices:
                if eta_para[eta_index] / 2.0 > eta_ang_para[-1]:
                    eta_ang_para.append(eta_para[eta_index] / 2.0)
                else:
                    print('WARNING: The eta value of eta_index {0} is smaller than eta_min'
                          .format(eta_index), 'and it is therefore disregared.\n')
        # not implemented mode
        else:
            print('ERROR: Mode {0} is not yet implemented for eta values of angular eeACSFs.'
                  .format(mode_ang_eta),
                  '\nPlease use one of the following modes:')
            for mode in ['min', 'list']:
                print('{0}'.format(mode))
            sys.exit()

# Write descriptor file
# write ACSF descriptor file
if descriptor_format == 'ACSF':
    with open(descriptor_file, 'w', encoding='utf-8') as f:
        # write cutoff radius
        f.write('{0:11.8f}\n'.format(round(R_c, 8)))
        # write radial eeACSFs
        for eta in eta_para:
            f.write('1 {0:10.6f}\n'.format(round(eta, rounding_acc)))
        # write angular eeACSFs if they are requested
        if mode_ang_xi != 'None':
            for eta in eta_ang_para:
                for lambd in lambda_para:
                    for zeta in zetas:
                        for xi in xi_para:
                            if angular_type == 'cos_int':
                                zeta = int(round(xi, 0) + 0.1)
                                xi = 0.0
                            f.write('2 {0:10.6f} {1:2d} {2:2d} {3:9.6f}\n'.format(
                                round(eta, rounding_acc), lambd, zeta, round(xi, rounding_acc)))
# write eeACSF descriptor file
elif descriptor_format == 'eeACSF':
    with open(descriptor_file, 'w', encoding='utf-8') as f:
        # write cutoff radius
        f.write('{0:11.8f}\n'.format(round(R_c, 8)))
        # write radial eeACSFs
        if all_different:
            for i_subtype_rad in range(n_subtypes_rad):
                for i_eta in range(n_eta_rad):
                    subtype_rad = subtypes_rad[i_subtype_rad]
                    eta = eta_para[i_eta * n_subtypes_rad + i_subtype_rad]
                    f.write('1 {0:2d} {1:10.6f}\n'.format(subtype_rad, round(eta, rounding_acc)))
        else:
            for subtype_rad in subtypes_rad:
                for eta in eta_para:
                    f.write('1 {0:2d} {1:10.6f}\n'.format(subtype_rad, round(eta, rounding_acc)))
        # write angular eeACSFs if they are requested
        if mode_ang_xi != 'None':
            if all_different:
                for i_subtype_ang in range(n_subtypes_ang):
                    for i_eta in range(n_eta_ang):
                        for lambd in lambda_para:
                            for zeta in zetas:
                                for i_xi in range(n_xi):
                                    subtype_ang = subtypes_ang[i_subtype_ang]
                                    eta = eta_ang_para[i_eta * n_subtypes_ang + i_subtype_ang]
                                    xi = xi_para[i_xi * n_subtypes_ang + i_subtype_ang]
                                    if angular_type == 'cos_int':
                                        zeta = int(round(xi, 0) + 0.1)
                                        xi = 0.0
                                    f.write('2 {0:2d} {1:10.6f} {2:2d} {3:2d} {4:9.6f}\n'.format(
                                        subtype_ang, round(eta, rounding_acc), lambd, zeta, round(xi, rounding_acc)))
            else:
                for subtype_ang in subtypes_ang:
                    for eta in eta_ang_para:
                        for lambd in lambda_para:
                            for zeta in zetas:
                                for xi in xi_para:
                                    if angular_type == 'cos_int':
                                        zeta = int(round(xi, 0) + 0.1)
                                        xi = 0.0
                                    f.write('2 {0:2d} {1:10.6f} {2:2d} {3:2d} {4:9.6f}\n'.format(
                                        subtype_ang, round(eta, rounding_acc), lambd, zeta, round(xi, rounding_acc)))
# not implemented format
else:
    print('ERROR: Format {0} is not yet implemented for writing the descriptor file.'
          .format(descriptor_format),
          '\nPlease use one of the following formats:')
    for i in ['ACSF', 'eeACSF']:
        print('{0}'.format(i))
    sys.exit()
