"""
Tests for data loading and validation.
"""
import numpy as np
import pytest
from src.data_loader import load_danish_panel, validate_counts, get_positive_severities

def test_panel_shape():
    """Panel should have exactly 4018 rows and 3 columns."""
    panel = load_danish_panel()
    assert panel.shape == (4018, 3), f'Expected (4018, 3), got {panel.shape}'

def test_panel_columns():
    """Panel should have Building, Contents, Profits columns."""
    panel = load_danish_panel()
    assert list(panel.columns) == ['Building', 'Contents', 'Profits']

def test_panel_no_nan():
    """Panel should have no missing values."""
    panel = load_danish_panel()
    assert not panel.isnull().any().any()

def test_panel_nonnegative():
    """All values should be non-negative."""
    panel = load_danish_panel()
    assert (panel.values >= 0).all()

def test_validate_counts_pass():
    """Validation should pass without raising for correct data."""
    panel = load_danish_panel()
    counts = validate_counts(panel)
    assert counts['n_obs'] == 4018
    assert counts['nonzero_B'] == 1541
    assert counts['nonzero_C'] == 1363
    assert counts['nonzero_P'] == 561
    assert counts['BC_nojump'] == 2373
    assert counts['BC_cojump'] == 1259
    assert counts['BP_nojump'] == 2435
    assert counts['BP_cojump'] == 519
    assert counts['CP_nojump'] == 2650
    assert counts['CP_cojump'] == 556
    assert counts['tri_nojump'] == 2373
    assert counts['tri_alljump'] == 514

def test_positive_severities_shapes():
    """Positive severities should match non-zero counts."""
    panel = load_danish_panel()
    sev_B, sev_C, sev_P = get_positive_severities(panel)
    assert len(sev_B) == 1541
    assert len(sev_C) == 1363
    assert len(sev_P) == 561
    assert (sev_B > 0).all()
    assert (sev_C > 0).all()
    assert (sev_P > 0).all()
