"""Select the XY model recorded in the training/checkpoint configuration."""
from Model.pathgen_model_v1 import ModelConfig, PathGenModel


def model_types(config: dict):
    if config.get('architecture') == 'v4':
        from Model.pathgen_model_v4 import ModelConfig as ConfigV4, PathGenModel as ModelV4
        return ConfigV4, ModelV4
    if config.get('architecture') == 'v3':
        from Model.pathgen_model_v3 import ModelConfig as ConfigV3, PathGenModel as ModelV3
        return ConfigV3, ModelV3
    # Legacy V1 has no architecture key. The dedicated V2 launcher supplies
    # its own classes under the V1 module name for the lifetime of its process.
    return ModelConfig, PathGenModel


def build_model(config: dict):
    config_type, model_type = model_types(config)
    return model_type(config_type(**config))
