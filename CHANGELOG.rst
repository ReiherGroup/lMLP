Changelog
=========

Release 2.0.0
-------------

Descriptors:
 - element-embracing atom-centered symmetry functions (eeACSFs) for QM/MM data
 - different types of radial and angular structure functions and scaling functions
 - periodic boundary conditions

Lifelong training strategies:
 - rework of lifelong adaptive data selection
 - different selection measures
 - adjustment of fit fraction
 - inclusion of new training data
 - gradient backtracking of inconsistent training data

Training:
 - active learning
 - transfer learning including freezing of weights
 - delta machine learning with an element energy supplemental potential
 - threshold for maximal atomic force
 - energy pre-optimization step
 - caching descriptors on disk
 - lMLP generalization format for continuation of trainings

Prediction:
 - lMLP calculator
 - ensemble prediction including uncertainty quantification

Miscellaneous:
 - restructuring as a module
 - Numba and PyTorch just-in-time compilation
 - standardization layer
 - tests

Tools:
 - rework generating symmetry function parameters
 - get ensemble
 - post-process active learning
 - prepare transfer learning
 - get delta episodic memory
 - recalculate episodic memory
 - plot energy and force distribution
 - plot prediction
 - plot training progress
 - plot ensemble properties
 - Scine database to RuNNer input.data

Release 1.1.1
-------------

Optimizers:
 - addition of Adadelta2, Adamax2, NAG2, RMSprop2, SGDmomentum2

Release 1.1.0
-------------

Optimizers:
 - rework of CoRe optimizer settings
 - addition of Adadelta, Adagrad, Adam2, Adamax, NAG, Rprop2, and SGDmomentum

Release 1.0.0
-------------

Machine learning models:
 - high-dimensional neural network potentials (HDNNP) with standardization
 - high-dimensional neural network potentials (HDNNP)

Descriptors:
 - element-embracing atom-centered symmetry functions (eeACSFs)
 - atom-centered symmetry functions (ACSFs)

Optimizers:
 - continual resilient (CoRe) optimizer
 - Adam, RMSprop, RPROP, SGD

Lifelong training strategies:
 - lifelong adaptive data selection

Delta machine learning:
 - MieRc supplemental potential

Miscellaneous:
 - sTanh activation function including adjusted weight initialization
 - energy and forces training and prediction
 - general infrastructure

Tools:
 - generate eeACSF parameters
