"""Masked-diffusion-model (MDM) side of the knowledge-editing pipeline.

- backends/  : LLaDA model wrapper used by the generation loop
- dream/     : Dream model code (from the official Dream release)
- compute_z_mdm*.py, execute_memit_mdm.py, compute_ks_mdm.py :
               MDM adaptation of MEMIT and the intermediate-state correction
"""

from mdlm.backends.llada1 import LLaDA1Backend

__all__ = ["LLaDA1Backend"]
