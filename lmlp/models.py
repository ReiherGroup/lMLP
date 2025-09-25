#!/usr/bin/python3

####################################################################################################

####################################################################################################

'''
Lifelong Machine Learning Potentials (lMLP)
'''
__copyright__ = '''This code is licensed under the 3-clause BSD license.
Copyright ETH Zurich, Department of Chemistry and Applied Biosciences, Reiher Group.
See LICENSE.txt for details.'''

####################################################################################################

####################################################################################################

from typing import Any, List
import torch
from torch import Tensor
from .standardization import Standardization


####################################################################################################

####################################################################################################

@torch.jit.interface
class ModuleInterface(torch.nn.Module):
    '''
    Interface for just-in-time compilation of HDNNP model with TorchScript, while the atomic neural
    networks can be accessed by integer literals
    '''

####################################################################################################

    def forward(self, input: torch.Tensor) -> torch.Tensor:   # type: ignore[empty-body]
        '''
        Return: energy_prediction_torch
        '''
        pass   # pylint: disable=unnecessary-pass


####################################################################################################

####################################################################################################

class HDNNP(torch.nn.Module):
    '''
    HDNNP model
    '''

####################################################################################################

    def __init__(self, n_element_types: int, n_descriptors: int, n_neurons_hidden_layers: List[int],
                 activation_function: Any, scale_shift_layer: bool) -> None:
        '''
        Initialization
        '''
        # initialize HDNNP parameters
        super().__init__()
        self.n_element_types = n_element_types
        self.n_descriptors = n_descriptors
        self.n_neurons_hidden_layers = n_neurons_hidden_layers
        self.N_hidden_layers = len(n_neurons_hidden_layers)
        self.activation_function = activation_function
        self.scale_shift_layer = scale_shift_layer

        # initialize HDNNP architecture
        self.atomic_neural_networks = torch.nn.ModuleList()
        for _ in range(self.n_element_types):
            atomic_network = torch.nn.Sequential()
            if self.scale_shift_layer:
                atomic_network.append(Standardization(self.n_descriptors))
            atomic_network.append(
                torch.nn.Linear(self.n_descriptors, self.n_neurons_hidden_layers[0])
            )
            atomic_network.append(self.activation_function())
            for i_layer in range(self.N_hidden_layers - 1):
                atomic_network.append(
                    torch.nn.Linear(
                        self.n_neurons_hidden_layers[i_layer],
                        self.n_neurons_hidden_layers[i_layer + 1]
                    )
                )
                atomic_network.append(self.activation_function())
            atomic_network.append(
                torch.nn.Linear(self.n_neurons_hidden_layers[-1], 1)
            )
            self.atomic_neural_networks.append(atomic_network)

####################################################################################################

    def forward(self, elements_int_sys: List[int], descriptors_torch: Tensor) -> Tensor:
        '''
        Return: energy_prediction_torch
        '''
        # calculate energy prediction
        energy_prediction_torch = torch.zeros(1)
        elements_int_sys_torch = torch.tensor(elements_int_sys)
        i = 0
        for element in torch.unique(elements_int_sys_torch):
            # workaround because jit compilation fails if `element` is directly used as index
            i = element.item()
            ann: ModuleInterface = self.atomic_neural_networks[i]  # type: ignore
            energy_prediction_torch += torch.sum(
                ann.forward(descriptors_torch[elements_int_sys_torch == element])
            )
        return energy_prediction_torch


####################################################################################################

####################################################################################################

@torch.jit.script
def calculate_forces(energy_prediction_torch: Tensor, descriptors_torch: Tensor,
                     descriptor_i_derivatives_torch: List[Tensor],
                     descriptor_neighbor_derivatives_torch: List[Tensor],
                     neighbor_indices: List[List[int]], create_graph: bool = True) -> Tensor:
    '''
    Return: forces_prediction_torch
    '''
    # calculate model gradient
    model_gradient = torch.autograd.grad(
        [energy_prediction_torch], [descriptors_torch], create_graph=create_graph
    )[0]

    # Without the assert the return type of torch.autograd.grad will be Optional[Tensor] and TorchScript will fail
    assert model_gradient is not None, "`model_gradient` is None. Check requires_grad on `descriptors_torch`."

    # combine model gradient and descriptor gradient
    forces_prediction_torch = -torch.bmm(
        model_gradient.unsqueeze(1), torch.stack(descriptor_i_derivatives_torch, dim=0)
    ).squeeze(1)

    # Calculate neighbor contributions
    num_neighbors = [len(indices) for indices in neighbor_indices]
    concatenated_indices = torch.cat([torch.tensor(i) for i in neighbor_indices])
    concatenated_descriptors = torch.cat(descriptor_neighbor_derivatives_torch)
    neighbor_contrib = torch.bmm(model_gradient[concatenated_indices].unsqueeze(1), concatenated_descriptors)
    neighbor_contrib_split = neighbor_contrib.split(num_neighbors)

    # split returns a tuple, so we still need this loop...
    for i, result in enumerate(neighbor_contrib_split):
        forces_prediction_torch[i] -= result.sum(0).squeeze(0)

    return forces_prediction_torch


####################################################################################################

@torch.jit.script
def calculate_forces_QMMM(energy_prediction_torch: Tensor, descriptors_torch: Tensor,
                          descriptor_i_derivatives_torch: List[Tensor],
                          descriptor_neighbor_derivatives_torch: List[Tensor],
                          neighbor_indices: List[List[int]], n_atoms_sys: int,
                          descriptor_neighbor_derivatives_torch_env: List[Tensor],
                          neighbor_indices_env: List[List[int]], n_atoms_active: int,
                          MM_gradients: List[int], create_graph: bool = True) -> Tensor:
    '''
    Return: forces_prediction_torch
    '''
    # initialize forces prediction
    forces_prediction_torch = torch.zeros((n_atoms_active, 3))

    # calculate model gradient
    model_gradient = torch.autograd.grad(
        [energy_prediction_torch], [descriptors_torch], create_graph=create_graph)[0]

    # Without the assert the return type of torch.autograd.grad will be Optional[Tensor] and TorchScript will fail
    assert model_gradient is not None, "`model_gradient` is None. Check requires_grad on `descriptors_torch`."

    # combine model gradient and descriptor gradient
    forces_prediction_torch[:n_atoms_sys] = -torch.bmm(
        model_gradient.unsqueeze(1), torch.stack(descriptor_i_derivatives_torch, dim=0)
    ).squeeze(1)

    # Calculate neighbor contributions
    num_neighbors = [len(indices) for indices in neighbor_indices]
    concatenated_indices = torch.cat([torch.tensor(i) for i in neighbor_indices])
    concatenated_descriptors = torch.cat(descriptor_neighbor_derivatives_torch)
    neighbor_contrib = torch.bmm(model_gradient[concatenated_indices].unsqueeze(1), concatenated_descriptors)
    neighbor_contrib_split = neighbor_contrib.split(num_neighbors)

    # split returns a tuple, so we still need this loop...
    for i, result in enumerate(neighbor_contrib_split):
        forces_prediction_torch[i] -= result.sum(0).squeeze(0)

    # Calculate environment contributions
    num_neighbors = [len(indices) for indices in neighbor_indices_env]
    concatenated_indices = torch.cat([torch.tensor(i) for i in neighbor_indices_env])
    concatenated_descriptors = torch.cat(descriptor_neighbor_derivatives_torch_env)
    env_contrib = torch.bmm(
        model_gradient[concatenated_indices][:, MM_gradients].unsqueeze(1),
        concatenated_descriptors,
    ).squeeze(1)

    env_contrib_split = env_contrib.split(num_neighbors)

    for i, result in enumerate(env_contrib_split):
        forces_prediction_torch[i + n_atoms_sys] -= result.sum(0)

    return forces_prediction_torch
