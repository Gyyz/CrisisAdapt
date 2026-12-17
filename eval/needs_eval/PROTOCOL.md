# Reported-needs evaluation: protocol

Written on 2026-12-17 before any judgement was run. Deviations are listed at the end.

**Question.** Do the items a language model adds name problems that were later
reported for that event, beyond what the fixed layers and rules name? The
rule-derived reference cannot answer this, because it holds almost no
crisis-specific item and counts free text as wrong.

**Reference.** For each of the 120 test crises: the English Wikipedia article
cited by the row, else the first Wikipedia search result for its name. Judge A
says whether the article covers this event; otherwise the crisis is dropped.
Judge A then lists up to 12 concrete problems or response needs the article
reports, each with a verbatim quote, without seeing any system output. A need is
kept only if its quote is found in the article.

**Lists judged.** Item names only. The judge is not told where a list comes from.
* `own`: items written by the model for this crisis (provenance "llm", Layer 3 and warnings).
* `swapped`: items the same model wrote for the next test crisis of the same category
  that is a different event. It has the same style and kind of content, so it shows
  what longer lists and typical items gain by chance. Crises without such a partner
  are left out of this comparison.
* `offline`: the complete list without a model (fixed layers, rule items, rule warnings).
* `online`: the complete list with the model.
* `cot`: the names proposed by the chain-of-thought prompt of the same model.

**Judgement.** For every need: "specific" (an item names this problem or a measure
directly aimed at it), "general" (an item only names the broad sector it falls
in) or "none".

**Measures.** Share of needs with a specific match, per crisis, averaged over crises.

**Primary comparisons** (Qwen2.5-7B, mean of three seeds, judge A = Llama-3.3-70B):
* H1 `own` minus `swapped`: the model adapts to the event.
* H2 `online` minus `offline`: the model adds reported needs to the list.
Paired bootstrap 95% CI over crises and Wilcoxon signed-rank test, Holm-corrected for two.
H2 alone is not evidence of adaptation, since a longer list can only gain; it is
read together with H1.

**Secondary.** The other 15 models; `online` minus `cot`; "specific or general";
the share of `own` items that match a need; crises of 2024 or later (less likely
to be in the training data); judge B = Gemma-4-31B on the same needs.

**Reporting.** All of the above are reported whatever the result.

**Known limits.** Judges are language models. Wikipedia reports what happened and not
what planners needed. The models may have seen the articles in training, so a
match can be recall and not foresight.

## Additions and deviations (2026-12-17, after the judge A results were seen)

* Two needs extractions failed (rows 297 and 429) and 14 articles did not cover the event: 104 crises remain.
* Two of 7,592 judgements by judge A failed and are left out.
* Exploratory, not in the plan: `gain` is the share of needs that no item of the `offline` list names
  specifically but an item of `own` does, minus the same share for `swapped`.
* Exploratory, not in the plan: H1 repeated with place and event names removed from the items of both lists,
  since a judge could match an item by its place name alone. The names were removed by judge B's model; judge A
  repeated this for Qwen2.5-7B and Qwen3.8-27B, judge B for all models.
* Exploratory, not in the plan: the eight universal aspects alone and the fixed layers (Layers 1 and 2) alone
  are judged by both judges, to see what Layer 2 adds on this reference. Control for list length: the universal
  aspects with the Layer 2 template of the next test crisis of another category that shares no item.
* Exploratory, not in the plan: the range of `online` and `cot` over models. The `cot` lists of Qwen2.5-0.5B and
  Qwen2.5-1.5B consist only of section headings ("Universal Needs") for 61 and 92 of the 104 crises. Judge A
  calls 18% and 42% of the needs of those crises specifically covered, judge B 5% and 8%, so judge A is too generous
  on such lists. Both models are left out of the range given for `cot`.
