import json
from dataclasses import dataclass, fields


@dataclass
class HyperParams:
    """
    Simple wrapper to store hyperparameters for Python-based rewriting methods.
    """

    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r") as f:
            data = json.load(f)

        # Filter out unknown keys to allow backward/forward-compatible hparams files
        valid_field_names = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_field_names}
        return cls(**filtered_data)
