from enum import Enum
from typing import Optional

import torch.nn as nn
import torch.optim as optim
from pydantic import BaseModel, Field, field_validator, model_validator


class TaskTypeEnum(str, Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"


class ActivationEnum(str, Enum):
    RELU = "relu"
    SIGMOID = "sigmoid"
    TANH = "tanh"
    SOFTMAX = "softmax"
    LINEAR = "linear"


def get_torch_activation(activation: ActivationEnum, *args, **kwargs) -> nn.Module | nn.Linear:
    if activation == ActivationEnum.RELU:
        return nn.ReLU(*args, **kwargs)
    elif activation == ActivationEnum.SIGMOID:
        return nn.Sigmoid(*args, **kwargs)
    elif activation == ActivationEnum.TANH:
        return nn.Tanh(*args, **kwargs)
    elif activation == ActivationEnum.SOFTMAX:
        return nn.Softmax(*args, **kwargs)
    elif activation == ActivationEnum.LINEAR:
        return nn.Linear(*args, **kwargs)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")


class LossEnum(str, Enum):
    MSE = "mse"
    CROSS_ENTROPY = "cross_entropy"
    NLL = "nll"


def get_torch_loss(loss: LossEnum) -> nn.Module:
    if loss == LossEnum.MSE:
        return nn.MSELoss()
    elif loss == LossEnum.CROSS_ENTROPY:
        return nn.CrossEntropyLoss()
    elif loss == LossEnum.NLL:
        return nn.NLLLoss()
    else:
        raise ValueError(f"Unsupported loss function: {loss}")


class OptimizerEnum(str, Enum):
    ADAM = "adam"
    SGD = "sgd"


def get_torch_optimizer(optimizer: OptimizerEnum, model_parameters, lr: float) -> optim.Optimizer:
    if optimizer == OptimizerEnum.ADAM:
        return optim.Adam(model_parameters, lr=lr)
    elif optimizer == OptimizerEnum.SGD:
        return optim.SGD(model_parameters, lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer}")


class LayerConfig(BaseModel):
    input_dim: int = Field(..., description="Input dimension of the layer")
    output_dim: int = Field(..., description="Output dimension of the layer")
    activation: Optional[ActivationEnum] = None


class NNConfig(BaseModel):
    layers: list[LayerConfig] = Field(..., description="List of layer configurations")
    task_type: TaskTypeEnum = Field(
        ..., description="Type of task: 'regression' or 'classification'"
    )

    @field_validator("layers", mode="before")
    def check_layers_not_empty(cls, v):
        if not v or len(v) == 0:
            raise ValueError("The layers list must contain at least one layer configuration.")
        return v

    @field_validator("layers", mode="after")
    def check_layers_input_output_match(cls, v):
        for i in range(len(v) - 1):
            if v[i].output_dim != v[i + 1].input_dim:
                raise ValueError(
                    f"Output dimension of layer {i} "
                    f"({v[i].output_dim}) does not match "
                    f"input dimension of layer {i + 1} "
                    f"({v[i + 1].input_dim})"
                )
        return v

    @model_validator(mode="after")
    def check_last_layer_output_dim(cls, model):
        task_type = model.task_type
        layers = model.layers
        if task_type == TaskTypeEnum.REGRESSION:
            if layers[-1].output_dim != 1:
                raise ValueError(
                    "The output dimension of the last layer must be 1 for regression tasks."
                )
        return model

    @model_validator(mode="after")
    def check_last_layer_no_activation_for_regression(cls, model):
        task_type = model.task_type
        layers = model.layers
        if task_type == TaskTypeEnum.REGRESSION:
            if layers[-1].activation is not None:
                raise ValueError(
                    "The last layer should not have an activation function for regression tasks."
                )
        return model

    def build_layers(self) -> nn.Sequential:
        layers = [nn.Flatten()]
        for layer_cfg in self.layers:
            layers.append(nn.Linear(layer_cfg.input_dim, layer_cfg.output_dim))
            if layer_cfg.activation:
                layers.append(layer_cfg.activation.get_torch_activation())
        return nn.Sequential(*layers)


class HyperparameterConfig(BaseModel):
    learning_rate: float = Field(..., description="Learning rate for the optimizer")
    batch_size: int = Field(..., description="Batch size for training")
    num_epochs: int = Field(..., description="Number of epochs for training")

    loss_function: LossEnum = Field(..., description="Loss function to be used")
    optimizer: OptimizerEnum = Field(..., description="Optimizer to be used (e.g., 'adam', 'sgd')")
    nn_config: NNConfig = Field(..., description="Neural network configuration")
