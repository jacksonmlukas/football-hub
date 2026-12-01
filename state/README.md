# Quota state

What this repo has spent against two metered third-party accounts:

- `odds.json` — the last balance The Odds API reported in `x-requests-remaining`, and when.
  `hub.fetch.odds` refuses the next pull below `CREDIT_FLOOR` on this number, unless the
  reading is from an earlier month than the pull -- the quota resets monthly, so that one
  is unknown and one pull may re-read it (#264).
- `odds/<season>/wk<NN>/snap-<ts>.json` — **the odds lines archive** (#383): one file per poll
  per week, append-only, written by `hub.store.write_snapshot` from `hub.fetch.odds` and
  committed by the `slate` workflow. `hub.store.connect` unions it under `lines`, so a fresh
  checkout reads every capture a scheduled run made. Never edit or delete one.
- `consensus/<season>/wk<NN>/cap-<ts>.json` — **the weekly consensus captures** (#432): one file
  per capture, append-only, written by `hub.fetch.consensus` before the week's first game day
  (Eastern) and committed by the `consensus` workflow. One FantasyPros `weekly-op` page, the
  incumbent of the 2026 forward measurement (`docs/weekly-forward.md`), as its newest scrape in
  the DynastyProcess archive stood: `player`, `pos`, `team`, `ecr`, with the capture time, the
  first game day, the deadline and the archive's digest. `hub.fetch.consensus.write_capture`
  refuses a capture at or after the deadline, and `hub.season.weekly_forward.admit` excludes
  one that reaches the tree any other way. Never edit or delete one. **The licence basis of this
  directory has not been checked**, unlike `odds/`'s: if this repository is ever made public,
  re-examine `consensus/` first.
- `league/<season>/wk<NN>.json` — **the weekly league capture** (#545): every team in the league,
  from one ESPN League load by `hub.fetch.league` (run by `make slate`, committed by the `slate`
  workflow). Per team: id, name, `is_mine` (the SWID), wins/losses/ties, regular-season
  points-for, and the roster as `espn.roster_rows` rows plus `week_proj`, ESPN's projection for
  each remaining week through 17 where it gives one. Beside them: the remaining regular-season
  schedule as `(week, team_id, opponent_id)` pairs (no home/away), the playoff weeks, the trade
  deadline as an ISO UTC timestamp (`null` when ESPN carries none), a copy of the free-agent pool
  `hub.fetch.free_agents` last wrote (rows as written, with its at-cap flag; `null` when none), and
  `captured_at`. **One file per week, overwritten by a re-run in the same week**, so the Saturday
  slate supersedes Wednesday's. Offline or without the cookie the CLI writes nothing and exits 0,
  leaving the last-good file; `check_league_capture` refuses a malformed capture the same way.
  Scoring a Move from it is #501. The roster rows carry player names.
- `waiver_journal/<season>/wk<NN>.json` — one week's waiver picks (12), written by
  `hub.season.waiver.record`, one file per week. The `outcome` of each pick is filled in when the
  week is scored, which is why a scored week is larger (~4.9 KB against ~3 KB). Our own output:
  derived values, no third party's response.
- `cfbd-quota.json` — CFBD calls made, by billing month, against the 1,000-a-month free tier.
- `gate-width.json` — **an append-only ledger, since #362 (S5)**, of every season-clustered
  interval width a backtest gate has produced. `hub.ledger.Ledger.record` (`experiment.
  review_width` before #385) appends one entry per gate run, never overwrites one, keyed by
  `(gate, config_digest, data_digest, timestamp)`, with the run's own verdict recorded
  alongside the width and `requires_review` set when the interval narrowed against that
  gate's *most recent comparable* previous entry by more than the interval could honestly
  narrow (#45's clustering argument predicts widening).

  **Order is append order, not time order (#438).** When two lanes append in parallel, a merge
  resolves the conflict by keeping main's rows and re-appending the other lane's, so an entry can
  sit after one stamped later than it -- `interval_shape` of 2026-10-07T01:37 sits after
  entries stamped the same day later. Read `timestamp`, never position, for when a run was made;
  no row is rewritten or dropped to straighten it.

  **The key, since #385.** Two entries compare iff `(name, recipe, config_digest,
  data_digest)` are equal *and* both carry a known `recipe` -- `WidthEntry.comparable`, one
  line answering both the digest condition (2026-09-21) and #384 (a recipe carries the run's
  arm, so two recipes at one digest pair are not compared). Every entry this ledger has ever
  written carries a `"recipe"` key -- `null` until a caller adopts #384's arm string, which
  compares equal to another `null` the way `review_width` always compared on name and
  digests alone. **An entry with no `"recipe"` key at all** -- every row written before #385,
  including the two historical rows below -- reads as *of unknown recipe* and is never
  compared against anything, not even another unknown-recipe row: named in the ledger, read
  back, and left out of every narrowing check until this repo's gates re-baseline under the
  new key.

  **Restated 2026-10-06 (#427, rule 13).** The paragraph above was true of what the reader did
  and false of what the writer did: `WidthEntry._as_dict` always wrote `"recipe"`, so the first
  rewrite of the file (the #343 re-runs) turned the five pre-#385 rows into `"recipe": null`
  -- *known, no arm declared* -- and dropped their `requires_review`. Nothing compared wrongly,
  since every gate has passed a real recipe since #384, but the record had changed what it said
  about its own history. The writer now emits `"recipe"` only for a known entry, and carries
  `requires_review` through on a row that has it (the field is not written for new entries; it
  is derived per run and returned in `Comparison`). The five historical rows (draft
  2026-09-12, weekly 2026-09-12, interval_shape 2026-09-13, draft 2026-09-16, weekly
  2026-09-21) are restored byte-for-byte to their form at `29a4abe`, the commit before the
  rewrite: no `"recipe"` key, their `requires_review` back. The prior (wrong) shape is the
  `"recipe": null` rows of commit `2de7c11`.

  **The recipe, since #384.** Every gate run now carries its arm as `recipe`: `k=v` pairs,
  sorted, comma-joined (`hub.ledger.recipe`, the one place the string is spelled), naming each
  flag of the run that reaches the paired frame, the draw or the verdict and that the two
  digests do not see -- `weekly_gate`'s `--churn`/`--shrink`/`--open-pool`/`--unrestricted`/
  `--lcb`/`--expected`/`--ceiling`/`--holdout`/`--drafts`/`--seed` and its season set;
  `backtest`'s `--drafts`/`--rounds`/`--draft-sims`/`--season-sims`/`--seed`/`--holdout`/
  `--ceiling` and its season set; `lineup_gate`'s `--ceiling-arm` (none without `--ceiling`)/
  `--parameter-uncertainty`/`--drafts`/`--seed`/seasons; `interval_shape`'s filters and seed;
  `quarterback_gate`'s `--ceiling`. The gate `name` stays as it was, so `docs/gate-power.md`'s
  references to an entry by name still name one. **A row written earlier at the same digests is
  another recipe** -- `"recipe": null` (written between #385 and #384) is "no arm declared", and
  a row with no `recipe` key is of unknown recipe -- and is read, kept and not compared against
  a run that names its arm; the run says `earlier run(s) of this gate at another recipe` (or
  `of unknown recipe`) rather than blaming a digest. The first run of each gate after #384
  therefore has nothing to compare against, by design.

  **`seasons`, since #382.** Every entry written from a run that handed the Ledger a
  `per_season` frame's records carries a `seasons` field: a list of per-season dicts
  (`season`, `gain`, `se`, `m`, `disposition`), the same fields `experiment.per_season_report`
  prints beside the run's tally. `_disposition`'s own three-way split -- win if `gain >= 2 *
  se` over the season's within-season clusters, loss if `gain <= -2 * se`, tie between,
  falling back to the sign alone below `TIE_MIN_CLUSTERS` -- is what decides ADR-0019's
  tie-aware every-season half (#335), and until #382 that reading lived only in a run's
  stdout, not in the record. Optional and additive: an entry constructed with no `seasons`
  (every entry before #382, and every call this repo's test suite makes directly against the
  Ledger without one) simply carries no `seasons` key, and the pre-#362 dict-shape read is
  unaffected either way.

  **`resolved` and `abstained`, since #381 (C).** A Gate's verdict is read over its *resolved*
  seasons (a win or a loss; GLOSSARY.md, **Disposition**), so an entry written from a run records
  the two counts beside the verdict: `resolved` seasons and `abstained` seasons (**Abstention**),
  summing to the seasons run. A verdict of `ADOPT` with `resolved: 3, abstained: 1` is "ADOPT on 3
  resolved of 4, 1 abstained"; `resolved: 0` is a SHOW that could be nothing else. Optional and
  additive like `seasons`: an entry written before #381 has neither key, and that is *unrecorded*,
  not zero (`0 abstained` would be a claim about a run that never counted). The `seasons` records
  say which seasons abstained; these two say how many without a reader counting.

  **`inputs`, since #429.** Every entry written from a gate run records what the run read, one
  `{source, as_of, digest}` per source, `digest` being `unpinned` for a read with no pin sidecar.
  `data_digest` folds the run's pins into one string and is `unpinned` as soon as one is, so on its
  own it cannot say *which* read could not be named; this can. It is what let #429 say that the
  draft gate reads twelve unpinned `player_stats` cache entries, and what a replay is diffed
  against. Optional and additive: absent on an older entry, which is unrecorded, not empty.

  **Restated 2026-10-07 (#434, rule 13): `inputs` are stored once, beside the ledger.** The
  paragraph above says every entry carries the list; that is true of the three rows written
  before this note and no longer of what the writer does. Inline, the draft gate's 36 reads
  were about 3 KB of an entry whose other fields are about 1 KB, and the ledger's cap was sized
  without them. A file-backed `Ledger` now writes the run's reads once to
  `state/inputs/<digest>.json` -- `{"inputs": [...]}`, sorted by `(source, as_of, digest)`, the
  digest being the first 16 hex characters of the SHA-256 of that canonical text -- and the row
  carries `"inputs_digest"` instead of `"inputs"`. Runs that read the same pins hash alike and
  share one file. `Ledger.inputs_of(entry)` reads either form back; a stored set that is missing
  or whose content no longer hashes to its name reads as *unrecorded*, never as another run's
  reads, and a row whose set could not be written keeps `inputs` inline. **Old rows were not
  migrated**: the ledger is append-only, so the three that carry `inputs` inline keep them,
  byte for byte; only rows written from here use the compact form. The files
  under `state/inputs/` are as append-only as the ledger -- do not edit or delete one a row
  names.

  **`code_digest`, since #435 (2026-10-07).** The key above is `(name, recipe, config_digest,
  data_digest)` and `config_digest` hashes the config and the fitted constants, **not code**, so a
  change to a gate's arms with config and data unchanged produced an entry the ledger took as
  comparable to the ones before it: #361 swapped the injury retention baseline from a
  within-season lookahead to a strictly prior expanding mean, and the new `injury_type` interval
  ([-0.0041, +0.0867]) sat at the same `c4606f91`/`3028f320` as the old one ([-0.0150,
  +0.0602]). The key is now `(name, recipe, config_digest, data_digest, code_digest)`:
  `code_digest` is 8 hex characters of a SHA-256 over the name and source bytes of the modules
  the gate runs (`hub.ledger.code_digest`). **Since #442 that list is derived, not hand-kept:** a
  `Harness` declares `arm_roots` (its own module) and `Harness.arm_modules` is the first-party
  import closure of those roots (`hub.closure.import_closure`: the AST, module-level and
  function-local `hub.*` imports, stopping at `hub.closure.CLOSURE_EXEMPT`, each exemption with
  its reason: the shared rule, `hub.fetch.*`, config, I/O and CLI plumbing). Deriving it
  reproduced every hand-kept list exactly, so the derivation itself moved no gate's module set
  (the lane's own edits to `margin`, `coverage` and `weekly_gate` moved the digests of the gates
  that run them, as any source edit does); the consequence,
  intended, is that a new first-party import in an arm module now moves that gate's digest
  without anyone editing a list. `test_every_gate_declares_the_code_it_runs` holds every harness
  to naming its own module, every exemption to being reached by some arm, and `src/hub` to no
  relative imports. The first (#439) hand-kept declarations omitted
  `hub.exhibits.championship_equity` from the draft gate and `weekly_gate_data`, `weekly` and
  `panel` from the weekly gate, so an edit there kept the old history comparable. A direct
  `run_gate` call that declares no modules is not a "no modules declared" run: it is of unknown
  code, like a row without the key. It is raw source: a comment
  edit moves it, which errs toward *not compared*. It deliberately leaves out `hub.models.
  experiment` -- the shared rule, which every gate runs -- since naming it would end every
  gate's history on any edit there; a change to the rule is a change the repository's tests and
  `docs/method.md` have to catch, not this key. **An entry with no `"code_digest"` key** -- every
  one written before this note, whatever its recipe -- reads as *of unknown code*: named
  (`earlier run(s) of this gate of unknown code`), never compared, not even against a run that
  declares no modules (`"code_digest": null`, "no modules declared", which compares equal to
  another `null` as `"recipe": null` does), and written back without a `code_digest` key so a
  rewrite of the file does not turn it into one. A changed source is named apart
  (`on other arm source`). **The first run of each gate after this has nothing to compare
  against**, by design, as after #384; none of the existing rows is rewritten.

  **Noted 2026-10-14 (#403): eight gates' `code_digest` moved, on purpose.** #403 gave each
  gate's `main` its input reader and ledger as keyword arguments, an edit to the module (and so
  to its closure) with no change to what any arm computes. `config_digest` is `96fee74f` before
  and after. The next run of each gate below reads **"on other arm source"** against its earlier
  rows; that is expected and comes from #403's refactor, not from a change of arm. Old to new:
  `hub.models.coverage` and `hub.models.margin` (one shared closure) `8920d138` to `f51a790e`;
  `hub.draft.backtest` `60607b4d` to `90c95fd3`; `hub.models.component_error` `cf441c49` to
  `4e5457f6`; `hub.models.spread` `496bb95b` to `e3a97b9a`; `hub.models.injury` `f2299bcd` to
  `cbd7a13b`; `hub.models.favourite_longshot` `dd61ab28` to `099cc43f`; `hub.season.weekly_gate`
  `d9efea7b` to `892cc04f`; `hub.season.lineup_gate` `ecb95cbf` to `9a6c6909`.
  `hub.models.starter_change` (`01c492db`) did not move.

  **Why it moved off one record per gate.** The dict shape it replaced held exactly one row
  per gate name, overwritten on every run — so the file could never say how many times a gate
  had been run, and two runs whose numbers disagreed left only the second one behind. #362
  found this as the mechanism behind #B2's forking paths: not only across anchors and bases,
  but across re-runs nothing could count.

  **The two `requires_review: true` flags this ledger inherited, discharged.** Both predate
  #362 and are carried forward as the ledger's first entries, read off `git log --follow` on
  the old file (the pre-#362 shape recorded no `config_digest`/`data_digest`/timestamp, so
  those three fields on the pre-#362 entries below say so rather than guess):

  - **`draft`, commit `7e6625f` (2026-09-16).** The hold-out re-run of ADR-0009's figure:
    −13.21 [−18.76, −7.67], narrowed from the prior entry's 11.69 to 11.10 (ratio 0.95).
    **Published and reviewed**: ADR-0009 quotes both the before and after intervals side by
    side and its own text acknowledges the narrowing explicitly ("inside the noise of four
    ...") — the review this flag asks for was already done in prose on 2026-09-16, just never
    reflected by clearing the flag, because nothing before #362 could clear one without
    overwriting the record the review was about.
  - **`weekly`, commit `fb68c4e` (2026-09-12), never re-run since.** −0.825 [−1.152, −0.541].
    `fb68c4e`'s own message says `WIDTH_STATE` "was sitting untracked" before that commit --
    the file already existed locally, so this entry's `requires_review: true` most likely
    reflects a narrowing against an earlier, untracked local run this ledger never recorded
    (git holds no earlier commit for the file, so there is no way to recover what that run
    was). Carried forward as recorded on disk rather than reconstructed, per `docs/method.md`
    rule 13: what cannot be re-run is restated as unestablished, not guessed at. **Published**:
    `docs/weekly-blend-gate.md` quotes the identical interval and its REMOVE, 0-of-4 verdict --
    the number stands regardless of what its own `requires_review` flag was reacting to.

  Both historical entries' numbers are unchanged from what shipped before #362; this ledger
  only changes how many rows hold them and what each row can now say about itself.
- `interval_coverage.json` — what `hub.models.coverage --measure --survivor --write` last
  measured: whether the weekly player interval covers at nominal, and the survivor
  favourite's price. `hub.publish` carries it into `track_record.json` and the slate commits
  it before gating on it (#273). Since #309 the graded interval is the conformalised one over
  the whole scored board; each group row carries its `position`, `n`, `n_cal`, deviation and
  sigma, and the parametric interval it replaced is kept under `parametric`. Since #423 the
  file's top level is the closed 2021-2025 backtest, measured once per `backtest_key` and read back
  by every later run (`--remeasure` forces it); `current_season` is the current season's completed
  weeks as a separate out-of-sample row, which looks 2 and 3 of the claim read; floats are written
  at six places and a run that changes nothing writes nothing, so the slate commits no noise.

**Committed on purpose.** Both lived under `data/raw/`, which `.gitignore` excludes as
redistributed third-party data — correct for a cached payload and fatal for a counter. Every
scheduled run therefore started with no record of what had been spent, so the odds floor could
never refuse and the CFBD counter reset on every run. A guard that cannot fire reads as a guard.

Not an Actions cache, for the same reason: a cache can be evicted, and a cache miss resets a
counter silently — the same failure arriving by a different route.

Nothing here is third-party data. These are counts and a balance about this repo's own
accounts; `tests/contracts/test_quota_state_survives_a_runner.py` holds that line.

> **Restated 2026-10-06 (#428).** The line above predates #383. `odds/` *is* derived from
> third-party data: the betting market's consensus spread per game as The Odds API reported it,
> medianed across books. The maintainer adopted committing it in #383 (option (a)) because a
> lookahead price that is not kept cannot be recovered, and a capture on an ephemeral runner was
> never kept. The rest of this directory is still counts and balances about this repo's own
> accounts. `test_the_state_directory_carries_no_third_party_payload` still holds its mechanical
> line (small JSON records, nothing outside `state/*.json` and this file); its docstring and the
> sentence above are the ones out of date.
>
> **Back-filled 2026-10-06 (#428):** `odds/2026/wk01`–`wk18`'s files stamped 2026-08-25 to
> 2026-09-06 (8 polls, 144 files, 1,834 rows) were *not* written by a CI poll. They were copied
> from the maintainer's local store (`data/processed/lines`, gitignored), the only place the
> season's pre-#383 polls survived, by `hub.store.write_snapshot` keyed on each poll's own
> `captured_at`. They predate #211, so they carry `close_spread` only; every other snapshot
> column reads null.
>
> **Basis, checked 2026-10-07:** The Odds API's terms (https://the-odds-api.com/terms-and-conditions.html)
> list "storing our data and retaining it indefinitely" and "calculating and displaying values you
> derive from our data" as permitted uses, and prohibit redistributing the data "as a standalone
> data product". `odds/` holds derived values (medians across books) in a private repository. The
> terms are silent on private storage specifically and do not differ by plan. **If this repository
> is ever made public, re-examine `odds/` first**: a public archive of these medians starts to read
> as a data product.
