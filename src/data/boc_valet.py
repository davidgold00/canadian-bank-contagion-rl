from pathlib import Path
import requests, pandas as pd
from .sample_data import make_sample_macro_data

BOC_SERIES = {
    'policy_rate': 'V39079',
    'ca_2y': 'BD.CDN.2YR.DQ.YLD',
    'ca_5y': 'BD.CDN.5YR.DQ.YLD',
    'ca_10y': 'BD.CDN.10YR.DQ.YLD',
}

class BankOfCanadaValetClient:
    def __init__(self, base_url='https://www.bankofcanada.ca/valet'):
        self.base_url=base_url.rstrip('/')
    def fetch_series(self, series_ids, start_date=None, end_date=None):
        ids=','.join(series_ids); url=f'{self.base_url}/observations/{ids}/json'
        params={k:v for k,v in {'start_date':start_date,'end_date':end_date}.items() if v}
        r=requests.get(url, params=params, timeout=20); r.raise_for_status(); js=r.json()
        rows=[]
        for obs in js.get('observations',[]):
            row={'date':obs['d']}
            for sid in series_ids:
                row[sid]=pd.to_numeric(obs.get(sid,{}).get('v', float('nan')), errors='coerce')
            rows.append(row)
        return pd.DataFrame(rows).assign(date=lambda d: pd.to_datetime(d.date)).set_index('date').sort_index()

def download_boc_series(series_map, output='data/raw/boc_yields.csv', fallback=False, *,
                        start_date: str | None = None, end_date: str | None = None):
    if fallback and 'sample' not in Path(output).parts:
        raise ValueError('Synthetic fallback is permitted only in data/sample, never a production cache.')
    try:
        df=BankOfCanadaValetClient().fetch_series(list(series_map.values()), start_date, end_date)
        df=df.rename(columns={v:k for k,v in series_map.items()})
        if df.empty: raise ValueError('empty BoC response')
        from src.research.provenance import validate_panel, record_download
        validate_panel(df, list(series_map), minimum_rows=126)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output)
        record_download(output, df, 'Bank of Canada Valet', series_map, list(series_map))
        return df
    except Exception:
        if not fallback: raise
        return make_sample_macro_data(output)
