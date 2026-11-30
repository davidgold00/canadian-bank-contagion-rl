# Northern Signal data

The public research case uses the verified intake and evaluation selected in [the case configuration](../configs/research-case.json). Each downloaded file has a provider manifest, a retrieval timestamp and a SHA-256 digest.

| Location | Contents and use |
| --- | --- |
| `artifacts/intake/<intake>/market.csv` | Adjusted market closes. Tradable prices and VIX must all be observed on a retained session. |
| `artifacts/intake/<intake>/macro.csv` | Bank of Canada policy rate and government bond yields, aligned with a one-market-session delay. |
| `artifacts/intake/<intake>/dataset` | Prepared prices, macro data, feature panel and provenance. The risk score is the `contagion_risk_score` column. |
| `data/sample/market_prices.csv`, `data/sample/macro.csv` | Synthetic fixtures for `make sample`. Their results are kept in `build/sample`. |
| `data/templates` | Example formats for housing, credit spreads and ETF holdings. The verified evaluation does not use these inputs. |

The checked-in research can run entirely offline. The public refresh and explicit owner download both acquire fresh inputs. Provider failures stop that refresh and leave the saved study available. A complete market session must be recent relative to the provider panel. Macro freshness is checked separately for every required series at the information cutoff used by the feature row. Historical release-time vintages are unavailable. [Methodology](../reports/methodology.md) · [Owner operation](../docs/owner-operation.md)
