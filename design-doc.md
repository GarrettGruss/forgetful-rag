# Forgetful RAG

A CLI tool that manages a "memory bank" — a CSV of text chunks, each with a freshness score. Retrieval boosts the freshness of what it returns; every retrieval also decays every memory in the bank by a small amount. Memories that decay below a threshold are purged. The goal: a self-curating memory store where frequently-useful facts persist and stale/unused ones age out.

### Phasing

- **Phase 1 (this doc)**: keyword/lexical retrieval only. No embedding
  model, no vector DB, no sidecar files — pandas + CSV is the entire stack.
  Ships the full freshness/decay/promote/purge mechanic end-to-end before
  any semantic-search investment.
- **Phase 2 (future)**: swap §3.2's lexical scoring for embedding-based
  cosine similarity, once the decay mechanics from Phase 1 are validated.
  The module boundary in §4 (`scoring.py` is the only place ranking logic
  lives) is deliberately drawn so this swap doesn't touch `store.py`,
  `decay.py`, or the CLI surface in §2 — `get` still takes keywords/a query
  string and returns ranked rows either way. Phase 2 would add an
  `embeddings.npy` sidecar (per the original design) and a dependency on an
  embedding model; out of scope until Phase 1 is built and tuned.

## 1. Data model

One CSV per memory bank, e.g. `memories.csv`:

| column | type | description |
|---|---|---|
| `id` | str (uuid4) | unique per chunk, assigned at insert |
| `text` | str | the chunk's content |
| `freshness` | float | current freshness score |
| `created_at` | ISO8601 | chunk creation time |
| `last_retrieved_at` | ISO8601 or empty | updated on each `get` hit |
| `retrieval_count` | int | lifetime hit count |

No embeddings sidecar — retrieval is lexical (§3.2), so there's nothing to
store beyond the row itself. The whole CSV is read into a DataFrame, mutated
in memory, and rewritten on every command. That's the entire persistence
layer; fine at the scale a CSV implies (thousands of chunks), not designed
to scale past it.

## 2. CLI surface

Expose the app as a CLI + skill.md for easy usage with an agent. Abbreviate the product from forgetful-rag -> FR for simple invocation.

```
FR create <bank.csv>
FR use    <bank.csv>
FR add    "<text>"
FR get    <keyword> [<keyword> ...] [-n N]
FR purge  [--id ID]
```

### `create <bank.csv>`

Scaffolds a new, empty memory bank: writes `<bank.csv>` with just the header
row from §1. Errors if the file already exists (no silent overwrite of an
existing bank). Does **not** also call `use` — creating a bank and selecting
it as the active one are separate, deliberate steps, so scripting "scaffold
several banks, pick one later" doesn't require throwaway `use` calls.

### `use <bank.csv>`

`add`/`get`/`purge` no longer take a bank path — they operate on whichever
bank was last selected with `use`. This matters for the agent-skill use case
(§8): an agent shells out to `FR` repeatedly across a session and shouldn't
have to thread the bank path through every call.

1. Validate `<bank.csv>` exists and its header matches §1's schema exactly
   (column names and order). Reject anything else — a CSV that merely
   *looks* compatible but is missing/reordering columns would corrupt
   `add`/`get`/`purge`'s assumptions silently otherwise.
2. Write the resolved, absolute path of `<bank.csv>` to a state file at
   `.fr/active_bank` in the current working directory. Scoped to cwd (not a
   global `~/.config` path) so multiple projects/repos can each have their
   own active bank without `use` calls in one clobbering another.
3. Fail with a clear error (and leave the existing state file, if any,
   untouched) if validation fails — a bad `use` call shouldn't silently
   unset whatever bank was previously active.

`add`, `get`, and `purge` each read `.fr/active_bank` at startup and error
immediately with "no active bank — run `FR use <bank.csv>`" if it's missing
or points at a file that no longer exists.

### `get <keyword>... [-n N]`

1. Match: keep only chunks containing at least one keyword, case-insensitive
   substring match (§3.2). Zero matches → empty result, nothing decays
   except via the global decay step below (decay still fires — a `get` that
   misses is still a retrieval *event*).
2. Score and rank matches (§3.2), take top `N` (default `N=5`).
3. **Decay**: subtract `GLOBAL_DECAY` from every row's freshness (clamped at
   0) — the whole bank, not just matches.
4. **Promote**: add `RETRIEVAL_BOOST` to the freshness of the top-`N` rows
   actually returned (clamped at `MAX_FRESHNESS`), update their
   `last_retrieved_at`/`retrieval_count`.
5. Rewrite CSV.
6. Print `id` and `text` for each of the top-`N` rows.

Decay always fires before promotion, same reasoning as before: a returned
memory's net change is `RETRIEVAL_BOOST - GLOBAL_DECAY`, guaranteed positive
as long as boost > decay, which keeps parameter reasoning simple.

### `purge [--id ID]`

- **No `--id`**: threshold purge. Delete every row where `freshness <=
  PURGE_THRESHOLD` and `now - created_at > GRACE_PERIOD`. Print the id and
  text of everything removed (this is the audit trail — without it, a
  silently-deleted memory is unrecoverable and unexplained).
- **`--id ID`**: force-delete that one row immediately regardless of its
  freshness or grace period. This is the "the agent knows this fact is wrong
  right now" path — it doesn't wait for decay. Errors if `ID` doesn't exist.
  Prints the deleted row's text for confirmation before it's gone.

`purge` (no `--id`) is the only place idle decay can happen — a memory that
nobody `get`s again never decays on its own, since decay is only triggered
by a `get` event. Running `purge` periodically (e.g. cron) is how a memory
that's stopped being relevant but is also never queried for eventually gets
removed. Without scheduling `purge`, idle memories live forever — call this
out in the CLI's `--help` text, not just this doc.

## 3. Algorithms

### 3.1 Chunking (`add`)

Keep it simple and swappable — this is the part most likely to need tuning
once there's real usage data:

1. Split `text` on blank lines (paragraph breaks) first.
2. Any resulting paragraph longer than `CHUNK_MAX_CHARS` gets further split
   on sentence boundaries (`.`, `!`, `?` followed by whitespace), greedily
   packing sentences into chunks up to `CHUNK_MAX_CHARS`.
3. Discard whitespace-only chunks.

A single short fact (one sentence, one paragraph) becomes one chunk and
isn't split further — the goal is one chunk ≈ one atomic fact, not uniform
chunk sizes.

### 3.2 Keyword matching and ranking (`get`)

No embedding model — match is lexical:

- A chunk is a **candidate** if any keyword appears as a case-insensitive
  substring of `text`.
- **Match score** = count of keyword occurrences summed across all
  keywords (repeated/multiple keyword hits in one chunk score higher than a
  single hit).
- **Combined score** = `match_score * (freshness / MAX_FRESHNESS) ** ALPHA`
  — same freshness-weighting idea as a semantic design would use, just with
  lexical match score standing in for cosine similarity. This is what keeps
  a stale-but-keyword-matching chunk from always winning over a fresher,
  equally-relevant one.
- Sort candidates by combined score descending, take top `N`.

`ALPHA` defaults to `0.5`; tune per §5.

## 4. Module layout

```
forgetful_rag/
  cli.py        # argparse entrypoint (binary name: FR), dispatches to commands below
  store.py      # load/save CSV, create_bank(), add_chunks(), get(), purge()
  state.py      # get_active_bank() / set_active_bank() against .fr/active_bank
  chunking.py   # pure function: chunk(text) -> list[str]
  scoring.py    # pure function: score(chunks_df, keywords) -> ranked rows
  decay.py      # pure functions: decay(df), promote(df, ids)
  config.py     # dataclass: INITIAL_FRESHNESS, MAX_FRESHNESS,
                #            RETRIEVAL_BOOST, GLOBAL_DECAY,
                #            PURGE_THRESHOLD, GRACE_PERIOD,
                #            CHUNK_MAX_CHARS, ALPHA, default N
skill.md        # agent-facing skill definition, see §8
```

`chunking.py`/`scoring.py`/`decay.py` are pure functions over strings/
DataFrames — unit-testable without touching disk. `store.py` is the only
module that reads/writes the CSV; `state.py` is the only module that reads/
writes `.fr/active_bank`, kept separate so bank-selection state and
bank-content state can be reasoned about (and tested) independently.

## 5. Tuning / validation plan

1. Build a small synthetic bank with a "stale" fact and a "fresh" fact about
   the same topic that share keywords (e.g. "the rate limit is 100/min" vs.
   a later "the rate limit is 500/min").
2. Run a scripted sequence of `get` calls — some hitting the topic, some
   unrelated noise queries (to drive decay without promoting the target
   facts) — and observe: does the stale fact get purged before it stops
   outranking the fresh one in `get` results?
3. Sweep `RETRIEVAL_BOOST`, `GLOBAL_DECAY`, `PURGE_THRESHOLD`, `ALPHA`.
   Optimize for: low false-purge rate (a fact queried rarely but
   legitimately shouldn't vanish) and bounded time-to-purge for a truly
   abandoned fact (e.g. "unused for 50 `get` calls ⇒ gone").
4. Lock in defaults from the sweep.

## 6. Edge cases

- **Idle memories**: covered in §2 (`purge`) — decay only fires on `get`,
  so memories untouched by any `get` never decay; scheduled `purge` runs are
  the only way they age out.
- **Contradiction, not just staleness**: two keyword-overlapping but
  contradictory chunks (old fact, new fact) can coexist until the old one's
  freshness decays out — `add` doesn't dedup or detect contradiction against
  existing chunks. If an agent knows it's adding a correction, the expected
  workflow is `purge --id <old-id>` immediately, not waiting on decay (which
  is exactly the manual-override behavior already specified).
- **No-keyword-match `get`**: still counts as a retrieval event and still
  decays the whole bank (§2), even though nothing gets promoted. This is
  intentional — repeated empty `get` calls are still "time passing" for the
  bank.
- **Concurrent CLI invocations**: no file locking. Two `add`/`get`/`purge`
  calls against the same bank at once can clobber each other's CSV write.
  Out of scope for a CSV-backed CLI tool; note as the reason to migrate to
  SQLite if concurrent callers become a real requirement.
- **`purge --id` on a pinned/just-promoted memory**: force-delete should
  work regardless of freshness or recency — it's an explicit override, not
  subject to grace period or threshold logic.

## 7. Open questions for next iteration

- Should match scoring account for keyword density relative to chunk length
  (a short chunk that's mostly keyword matches vs. a long chunk with the
  same raw count)?
- Should `add` warn (not block) when a new chunk has high keyword overlap
  with an existing chunk, as a lightweight nudge toward manual
  contradiction review?
- Linear vs. multiplicative decay — multiplicative gives a cleaner
  "half-life in `get` calls" framing and may be easier to tune than a fixed
  subtraction.

## 8. Agent skill (`skill.md`)

The CLI is the product; `skill.md` is a thin wrapper so a coding agent
(Claude Code or similar) discovers and invokes it correctly without
re-deriving the command surface from scratch each session.

- Standard skill frontmatter (`name`, `description`) describing when to
  invoke it — e.g. "use when the user wants to save a fact for later
  recall, or recall previously saved facts, across sessions in this
  project."
- Body documents the four commands from §2 verbatim (agents should call the
  real CLI via Bash, not a paraphrased version of it) plus two things a raw
  `--help` wouldn't convey:
  - `purge --id` exists specifically so the agent can self-correct: if a
    `get` result turns out to be wrong or superseded, delete it immediately
    by id rather than waiting on decay (§2, §6).
  - `use` is session/directory state, not a one-time setup step — if `get`/
    `add`/`purge` fail with "no active bank," the fix is `use`, not `create`
    (a bank from an earlier session in the same directory is probably still
    there).
- No new mechanics beyond §2–§7 — `skill.md` is documentation/discovery,
  not a second implementation of the CLI's behavior.
