# Consultation follow-ups (Dec 17 QA)

These observations do not change the fixed assisted test build.

## Initial spoken input list can be missing from the signed terms

The first interactive offer filters named inputs with a literal-name and
immediately attached request pattern. A valid request may use ordinary
language, e.g. “수량·경과 시간·높이를 활용해 분류하고 싶어요,” or name
canonical fields in a larger sentence whose main verb is “...을 추정합니다.”
The proposed explanation can retain the inputs while `decision_terms.signal_columns`
is cleared. In the two-table assisted smoke case, this occurred after
a finite list and an explicit key-only constraint were given. The ontology
identified only the intended five inputs, and the package and split contract
both preserved them. The target, observation grain, key-only column, and
data availability scope also stayed intact. This is a consent traceability
gap; it is not an outcome leak or an assertion of incorrect final features
in that run.

Reproduce with unrelated synthetic data and a natural-language explicit
feature list. Test direct literal commands and contextual quoted mappings,
negative mentions, ambiguous names, forbidden/late fields, and a never-mentioned
extra column. Preserve safe deferral to ontology when the selection really
is open; a mere availability statement should not become consent.

## Preserving other conditions should not negate a directed restoration

In a separate synthetic replay, “...포함하고 나머지는 유지해 주세요” was
matched as keeping the entire original scope, even after a linked clarification
gave exact field names and withdrew the input exclusion. Equivalent wording
with “나머지 조건은 그대로입니다” passes. Match the “remaining conditions”
reference independently from the requested edit, without confusing “keep
the inputs unchanged” or a refusal with permission.

## Withdrawing an input exclusion is not cancelling the study

In the fixed assisted Balance run, the customer explicitly cancelled only
the earlier condition excluding two inputs. The stop predicate treated
that sentence as cancelling work; the next linked clarification lost the
revision schema. An otherwise matching full counteroffer was also rejected,
and QA stopped that run during intake. That recorded candidate remains
unchanged and did not reach modeling.

The follow-up interprets a cancellation of an explicit exclusion condition
only as non-stopping. A new offer still needs the existing exact input set
or named evidence, retained exclusions, unmodified unrelated terms, and
separate final acceptance. A bare or project-level cancellation, incomplete
scope, a negated cancellation, and post-cutoff inputs still fail.

## Exact field names inside spoken labels

A separately confirmed set can include both a friendly label and the schema
name, e.g. “무게(weight)” after “네 가지를 모두 사용해 주세요.”
The actual third assisted Balance transcript used that spelling. The frozen
candidate rejected it; the isolated follow-up accepts its exact field set
without adding dataset names or stripping arbitrary chat text. The same
transcript and an equivalent constructed proposal were replayed against both
candidates: scope and receipt checks rejected the old spelling path and
accepted the new one. A new offer still needs separate consent. Quoted or
nested labels, duplicate or inadequate names, inconsistent counts and
negative permission are not equivalent to exact confirmation.

## Independent equivalence regression

The interactive intake test uses two synthetic transcripts and test-only
structured role envelopes. Direct permission and late withdrawal after
a linked clarification lead to the same accepted decision terms. Both retain
a distinct post-decision column exclusion. Even naming that column as a
fifth input during the later clarification fails the normal eligibility gate.
The test checks scope equivalence, not equality of provenance or live-model
behavior. It does not alter Studio or any recorded assisted test.
