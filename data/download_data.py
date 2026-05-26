"""
Data download and preparation for Danish fire insurance claims.
Downloads danishmulti from CASdatasets R package on GitHub.
"""
import os
import requests
import tempfile
import numpy as np
import pandas as pd
import pyreadr

DATA_URL = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/danishmulti.rda"
OUT_PATH = os.path.join(os.path.dirname(__file__), "danish_daily_panel.csv")
RAW_PATH = os.path.join(os.path.dirname(__file__), "danishmulti_raw.csv")

def download_and_prepare(force: bool = False) -> pd.DataFrame:
    """Download Danish fire insurance data and create complete daily panel.
    
    Returns 4018-row DataFrame with columns Building, Contents, Profits
    (in millions DKK) indexed by date 1980-01-01 to 1990-12-31.
    Missing claim days are encoded as 0.
    """
    if not force and os.path.exists(OUT_PATH):
        return pd.read_csv(OUT_PATH, index_col=0, parse_dates=True)
    
    # Download RDA file
    r = requests.get(DATA_URL, timeout=60)
    r.raise_for_status()
    tmp_path = tempfile.mktemp(suffix='.rda')
    with open(tmp_path, 'wb') as f:
        f.write(r.content)
    
    # Parse RDA
    result = pyreadr.read_r(tmp_path)
    os.unlink(tmp_path)
    df = result['danishmulti']
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Save raw individual claims
    df.to_csv(RAW_PATH, index=False)
    
    # Aggregate to daily totals
    daily = df.groupby('Date')[['Building', 'Contents', 'Profits']].sum()
    
    # Create complete daily panel 1980-01-01 to 1990-12-31
    all_dates = pd.date_range('1980-01-01', '1990-12-31', freq='D')
    panel = daily.reindex(all_dates, fill_value=0.0)
    panel.index.name = 'Date'
    
    # Amounts already in millions DKK per danishmulti documentation
    panel.to_csv(OUT_PATH)
    return panel

if __name__ == '__main__':
    panel = download_and_prepare(force=True)
    print(f'Panel shape: {panel.shape}')
    print(f'Non-zero Building: {(panel["Building"]>0).sum()}')
    print(f'Non-zero Contents: {(panel["Contents"]>0).sum()}')
    print(f'Non-zero Profits: {(panel["Profits"]>0).sum()}')
