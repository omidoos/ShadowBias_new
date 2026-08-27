"""
Shared utility helpers (serialisation, result saving, etc.).
"""

import json
import re
from pathlib import Path
from typing import Union
import numpy as np


def sanitise_model_name(model_name: str) -> str:
    """Replace characters that are invalid in file names."""
    return re.sub(r"[^\w\-_\.]", "_", model_name)


def convert_for_json(obj):
    """
    JSON serialiser for NumPy scalars and arrays.
    Pass as the *default* argument to json.dump.
    """
    if isinstance(obj, (np.complex128, np.complex64)):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, (np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_results(data: dict, filepath: Union[str, Path]) -> None:
    """Serialise *data* to a JSON file at *filepath*."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, default=convert_for_json, indent=4)
    print(f"Results saved to {filepath}")
