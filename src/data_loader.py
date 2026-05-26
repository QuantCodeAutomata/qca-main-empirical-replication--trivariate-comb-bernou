"""
Data loading and validation module for Danish fire insurance claims.
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple

PANEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'danish_daily_panel.csv')

def load_danish_panel() -> pd.DataFrame:
    """Load the 4018-day daily panel of Danish fire insurance claims.
    
    Returns:
        DataFrame with shape (4018, 3), columns Building, Contents, Profits,
        indexed by Date. Values in millions DKK. Zero means no claim.
    """
    if not os.path.exists(PANEL_PATH):
        # Download if not present
        from data.download_data import download_and_prepare
        return download_and_prepare()
    panel = pd.read_csv(PANEL_PATH, index_col=0, parse_dates=True)
    return panel

def validate_counts(panel: pd.DataFrame) -> Dict[str, int]:
    """Validate descriptive counts against paper Tables 1-3.
    
    Args:
        panel: 4018-row DataFrame with columns Building, Contents, Profits.
        
    Returns:
        Dictionary with all count statistics.
        
    Raises:
        AssertionError if any count does not match the paper exactly.
    """
    B = panel['Building'].values
    C = panel['Contents'].values
    P = panel['Profits'].values
    
    nz_B = B > 0
    nz_C = C > 0
    nz_P = P > 0
    
    counts = {
        'n_obs': len(panel),
        'nonzero_B': int(nz_B.sum()),
        'nonzero_C': int(nz_C.sum()),
        'nonzero_P': int(nz_P.sum()),
        'BC_nojump': int((~nz_B & ~nz_C).sum()),
        'BC_cojump': int((nz_B & nz_C).sum()),
        'BP_nojump': int((~nz_B & ~nz_P).sum()),
        'BP_cojump': int((nz_B & nz_P).sum()),
        'CP_nojump': int((~nz_C & ~nz_P).sum()),
        'CP_cojump': int((nz_C & nz_P).sum()),
        'tri_nojump': int((~nz_B & ~nz_C & ~nz_P).sum()),
        'tri_alljump': int((nz_B & nz_C & nz_P).sum()),
    }
    
    # Validate against paper Tables 1-3
    assert counts['n_obs'] == 4018, f"Expected 4018 obs, got {counts['n_obs']}"
    assert counts['nonzero_B'] == 1541, f"Expected 1541, got {counts['nonzero_B']}"
    assert counts['nonzero_C'] == 1363, f"Expected 1363, got {counts['nonzero_C']}"
    assert counts['nonzero_P'] == 561, f"Expected 561, got {counts['nonzero_P']}"
    assert counts['BC_nojump'] == 2373, f"Expected 2373, got {counts['BC_nojump']}"
    assert counts['BC_cojump'] == 1259, f"Expected 1259, got {counts['BC_cojump']}"
    assert counts['BP_nojump'] == 2435, f"Expected 2435, got {counts['BP_nojump']}"
    assert counts['BP_cojump'] == 519, f"Expected 519, got {counts['BP_cojump']}"
    assert counts['CP_nojump'] == 2650, f"Expected 2650, got {counts['CP_nojump']}"
    assert counts['CP_cojump'] == 556, f"Expected 556, got {counts['CP_cojump']}"
    assert counts['tri_nojump'] == 2373, f"Expected 2373, got {counts['tri_nojump']}"
    assert counts['tri_alljump'] == 514, f"Expected 514, got {counts['tri_alljump']}"
    
    return counts

def get_positive_severities(panel: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract positive claim severities for each category.
    
    Args:
        panel: Daily panel DataFrame.
        
    Returns:
        Tuple (sev_B, sev_C, sev_P) of arrays with positive-only claim amounts.
    """
    sev_B = panel['Building'].values[panel['Building'].values > 0]
    sev_C = panel['Contents'].values[panel['Contents'].values > 0]
    sev_P = panel['Profits'].values[panel['Profits'].values > 0]
    return sev_B, sev_C, sev_P
