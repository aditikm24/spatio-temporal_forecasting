"""
Models package.

Each model pipeline lives in its own subfolder (e.g. models/model_1/).
Use get_model_components(model_name) to dynamically load the right one.
"""

import importlib


def get_model_components(model_name: str):
    """Dynamically import and return components for the given model.

    Args:
        model_name: e.g. 'model-1' → imports from models.model_1

    Returns:
        Module with: Encoder, encoder_loss, ForecastingHead,
                     TS2VecDataset, ForecastDataset
    """
    module_name = model_name.replace('-', '_')  # model-1 → model_1
    module = importlib.import_module(f"models.{module_name}")
    return module
