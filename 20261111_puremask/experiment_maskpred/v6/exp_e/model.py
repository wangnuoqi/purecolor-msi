"""Exp-B model structure used for bilateral-input training in Exp-E."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp_b.model import ContextUVRelation

ARCHITECTURE = "v6_e_exp_b_bilateral_input_otsu_infer_v1"


RegionContextUVRelation = ContextUVRelation
