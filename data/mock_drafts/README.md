# 2027 dynasty mock-draft snapshots

These files are forward-looking dynasty rookie-draft proxies. They are not
actual NFL draft capital and should not be blended into the post-draft model
without an explicit proxy flag.

Fetch the public Superflex pages with:

```bash
python3 scripts/fetch_2027_dynasty_mocks.py
```

The fetcher writes one snapshot per source plus `2027/consensus.csv`:

- [FreeGM](https://freegm.com/2027-rookie-mock-draft/) — weekly projected 12-team rookie mock.
- [The Big Board](https://www.thebigboard.gg/dynasty/rookie-mock-draft-2027) — 300 simulated 12-team, four-round drafts with pick frequencies.
- [FantasyTrade Pro](https://fantasytrade.pro/dynasty-rookie-mock-draft/) — projected 12-team Superflex ADP board across four rounds.
- [Tankathon](https://www.tankathon.com/nfl/mock-draft) — NFL mock draft used as a draft-capital proxy; fantasy positions from the first 48 NFL picks are retained.

Only public HTML is requested. The scraper does not sign in, bypass a
paywall, or call private application APIs. Failed refreshes leave an existing
source snapshot unchanged.

`consensus.csv` contains the normalized player/position join, the number of
sources, mean and median mock pick, and the observed source range. Tankathon's
NFL overall pick is treated as a draft-capital proxy alongside the dynasty
mock sources. It is a market/projection input for later 2027 model work, not
an automatic model override.

The dynasty manager can read this consensus file, but external mock sources
are currently disabled in active draft recommendations. The active board uses
the pick's exact/early/mid/late window against available-prospect model ranks.
