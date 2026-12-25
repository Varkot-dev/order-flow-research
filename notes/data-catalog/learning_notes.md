# Learning notes: building and checking datasets

What I did and why. (1) Probed each source with one small request before writing code, because documented endpoints change (Polymarket CLOB history was retired; v1 data-api returns 410). (2) Built fetchers with checksums, pagination checks and fixed seeds so a rerun gives the same sample. (3) Had a separate reviewer re-check rows against the original source, because the builder's own check can be circular (for example resolution time taken from the same API it is checked against).

Concepts. Look-ahead: a feature stamped later than the information it uses, or a settlement point sitting before the market close. Earliest public time: use the stamp you can prove (SEC acceptanceDateTime, GDELT file slot). Label precision: a theme filter at 13.5 percent precision is a candidate list, not a news index. Survivorship: HF Polymarket includes only resolved markets, so open ones are absent.

Interview Q&A. Q: How do you verify a scraped dataset? A: independent re-fetch of a random sample from the original source, duplicate and gap checks, timestamp convention, and an error rate with a confidence bound, plus an explicit list of what was not checked. Q: Why not forward-fill hourly prices? A: it invents trades and inflates apparent liquidity; gaps are kept with a flag.
