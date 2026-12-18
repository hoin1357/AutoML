# One actual hosted Dot-only Studio development run

This carrier starts the Windows-guarded Studio only on the
`ci/automl-hosted-dot-studio` branch when a commit changes its one-run public
authorization file, `.github/dot-relay-studio.public.json`. A reply-inbox commit
does not trigger another run. Do not place private keys in this file. Absent
valid authorization and an active relay, this carrier cannot use any fallback
LLM or fabricate a response. Install and startup errors do not count as runs.

The input is UCI **Dry Bean** (M. Koklu and I. A. Ozkan, 2020, DOI
[10.24432/C50S4B](https://doi.org/10.24432/C50S4B),
[UCI catalog and CC BY 4.0](https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset)).
The allowlisted publisher ZIP and exact XLSX member are both SHA-256 verified.
The app's ordinary XLSX intake imports the first data sheet, validates the full
13,611 rows and 17 columns, and emits the expected multi-sheet warning. The
citation sheet remains in the original workbook, which is not changed. The
carrier checks the actual application-generated CSV digest before the app is
allowed to emit its first role request. It does not pick an experiment,
selection, split, or candidate. Real source rows and both input files are never
added to Git or uploaded as workflow artifacts.

GitHub credentials are present only in the Node action. The bounded Python
worker receives an allowlisted environment with no provider keys, no GitHub
token, and an exact private stdin/stdout relay. The app sends its own original
messages/schema, and the Dot turns respond via verified ciphertext. The
workflow never publishes raw requests, raw replies, local launch/session
credentials, row-level logs, or the contents of the report. GitHub logs state
only the classified phase, claim count, and whether the app issued a
development-only report.

The run is capped before the carrier's absolute expiry. If the app asks a question needing the actual user, the runner stops as
`awaiting_user` unless the explicitly enabled one-run operator lane receives
a signed response to the exact displayed scope offer. The authorized human
operator sees the offer via the encrypted channel, not through the model.
A signed acceptance can post the ordinary Studio loopback reply only to the
same project, turn, and unchanged offer. There is no automatic acceptance, and
an absent, changed or declined offer cannot be approved. No general operator
prompt, model editing, or authority beyond that offer is sent through the lane.

Official Holdout and predictions stay off. `reported` requires actual completed
Studio Search, emitted HTML/MD/JSON, and a disabled Holdout receipt. The
allowlisted report evidence is the exact app JSON byte count/SHA-256, whether a
selected candidate has a completed Search receipt, completed Search candidate
evaluations and measured candidate-fold receipts. These counts do not include
internal model fits, screening, unmeasured folds, or proposals; unavailable
counts remain unknown, never guessed. The evidence does not assert an official
score or one completed dataset in the 100-dataset campaign.

## Bounded retry and incomplete results

Use a fresh authorization with new nonce and keys. The existing ceiling is
900 seconds for one development-only attempt; changing it does not authorize
any extra provider, official evaluation, or prediction. Do not resume a
previously bound GitHub run or replay its responses.

On cooperative stop this carrier reports the first observed enum cause, not a
model failure inferred from the elapsed clock. Under a tight time limit it can
also report independent Search evidence when no development report exists:
only completed candidate entries with a stock registry-anchored Search
receipt and measured folds may count. Unavailable or changed receipts stay
unknown. A durable, no-Holdout development report that finished just before
cancellation may be hashed without relabeling the run as completed. The
absolute runner limit remains in force and no paths, scores or texts are
included in terminal facts.
