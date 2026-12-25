# Free data catalog (data scout, 2026-12-25)

Rules: public sources only, no payment, no credentials. Data files live in the shared project folder, not in this repo. Binance data is CC BY-NC-SA (non-commercial, do not host or republish). Article text is never stored, only links and derived fields. Status is what an independent reviewer or a rerun actually confirmed. Review file: `/mnt/project-files/news-lag/historical/REVIEW_datasets.md`.

| Source | Script | Coverage | License / terms | Verified | Main limit |
|---|---|---|---|---|---|
| Polymarket HF dataset SII-WANGZJ/Polymarket_data, hourly last-trade table | `datascout/polymarket_hourly.py` | 552,609 resolved binary markets, 23.96M market-hours, trades 2023-03 to 2026-12-22 | MIT (card) | 20 of 20 rows recomputed from raw trades; 0 dup keys | closed time comes from gamma, so resolution time is not independently checked; 17.8 percent of market-hours have a trade; no forward fill |
| Same, 5,000-market trade sample | `datascout/polymarket_hf.py` | 2,613,653 trades, 5,000 markets | MIT | 100 random markets vs gamma: 0 winner mismatches; 237 of 5,000 (4.7 percent) UMA status not resolved | cap of 6,000 trades per market drops the most liquid markets; fee setting is today's value |
| Polymarket Fed markets via API (gamma, data-api v2) | `datascout/polymarket_fed.py` | 422 markets, 3h and 12h bars, 3 trade samples | public API | PARTIAL | terminal point stamped before close in 231 of 590 series (leaks outcome); 192 of 421 `_10800s` files are really 12h; about 12 events missing; wallet fields present; one-minute bars not available for old markets |
| Kalshi trades and 1-minute candles around BEA and FOMC releases | `datascout/kalshi_tape.py` | 460 market-windows, 36,718 trades, 13,472 candles | public API | local checks only; not compared with source | API rate limit shared by all containers; trade sums differ from reported volume by 0.04 percent in the one market checked; candles skip no-change minutes |
| Kalshi order-book snapshots (live, hourly) | `datascout/kalshi_books.py` | 175 markets, from 2026-12-25 | public API | first snapshot checked by eye only | universe is mostly long-dated markets with zero 24h volume; no history exists, so this is the only way to get books |
| Release calendar (FOMC, BEA GDP and PCE) | `datascout/calendar_*.py` | 62 rows, 2025 to 2026 | official pages | 62 of 62 re-checked by reviewer (BEA 2026 GDP check not independent) | no BLS or DOL rows (403); releases.csv has 176 of 180 actual times copied from schedule |
| GDELT 2.0 GKG, filtered metadata | `datascout/gdelt_gkg.py` | 3 test days (55,213 rows); archive back to 2015-02, 1.8 percent of slots missing | GDELT terms (not re-read) | 30 of 30 rows matched; filter reproduced independently | theme filter precision 13.5 percent strict (6 to 28 CI), so only a candidate set; DATE equals file stamp, not article time; URLs can contain names; full backfill is about 2.9 TB of downloads |
| Binance spot and USD-M futures aggTrades | `datascout/binance_aggtrades.py` | 84 day-files (3 symbols, 14 days) | CC BY-NC-SA 4.0 | 84 of 84 checksums, 0 id gaps | spot timestamps are microseconds from 2025-01-01, futures stay ms; registry entries OF-126..133 use futures BTC/ETH |
| IMF PortWatch daily ports and chokepoints | `datascout/portwatch.py` | chokepoints returned from 2026-09-01 only for a 2026-01-01 start; ports run was slow | IMF terms | NOT reviewed | the layer appears to hold only recent history; check before relying on it; updates Tuesdays with a lag of 2 to 8 days |
| SEC EDGAR submissions (data.sec.gov) | none yet | acceptanceDateTime per filing; item 2.02 flags earnings 8-Ks | public, 10 req/s, generic UA | probed only | full-text search (efts) returns 403 |
| Hugging Face earnings-call sets | none yet | kurry/sp500_earnings_transcripts last modified 2025-05 | MIT | probed only | ends 2025-05, so no 2026 calls; later years need another source |

## Not found for free
Delisting returns for US stocks, Kalshi or Polymarket historical order books, one-minute Polymarket history for old markets, BLS and DOL release pages (blocked from the cloud), consensus forecasts.

## Look-ahead rules used
Every row carries the earliest public time we can defend (file stamp, acceptanceDateTime, trade created_time). Settlement points and resolution fields must never enter a window before the market's close. Do not use Kalshi settlements dated 2026-02-01 or later (benchmark holdout).
