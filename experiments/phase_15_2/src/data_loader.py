"""
Data Loader and Partitioning Module for Phase 15.2.
Wraps canonical ClientPartitionManager from Phase 15.1, preserving patient-atomic
cohort splits and zero cross-client patient leakage.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.phase_15_1.src.data_loader import ClientPartitionManager

__all__ = ["ClientPartitionManager"]
