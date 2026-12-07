"""Load the experiment without shadowing the archived physical module named study."""
import importlib.util
from pathlib import Path

import frontend

spec = importlib.util.spec_from_file_location("network_scale_physical_study", Path(__file__).with_name("study.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
