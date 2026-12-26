# Analysis plan: condition loss in chunked RAG

Written 2026-11-14, before any system was run on the evaluation questions.
Committed to git before the first evaluation cell; the commit hash is the
record of what was decided in advance. Anything below that later changes is
listed under *Deviations*, with the reason, and the paper reports it.

## Question sets (fixed: `study/splits.json`, seed 0)

* **Tuning**: every question on 40 randomly drawn ConditionalQA training pages
  (209 questions; 205 after removing the four used as worked examples in the
  prompt). Prompts, thresholds and operator settings are chosen here only.
* **Evaluation**: from all other pages (train and dev splits of ConditionalQA
  v1.0; the test split's answers are not public): all 560 conditional
  questions, all 101 unanswerable questions, and 400 unconditional questions
  sampled at random. 1,061 questions on 416 pages.
* **Contrast**: all 500 RAMDocs questions.

## Fixed pipeline settings

* Chunking: whole HTML elements packed greedily to 150 words, page title and
  section heading prefixed for retrieval (`study/cqa.py`).
* Retrieval: BM25 + Contriever, reciprocal-rank fusion, over all 6,365
  chunks of all 652 pages (`study/retrieve.py`). Default context: top 8.
* Generator: one prompt, one JSON output contract (answer, evidence lines,
  condition lines), four worked examples from the tuning set, temperature 0
  (`study/reader.py`). The prompt hash is recorded in every cell file.

## Metrics

* **Primary: F1 with conditions** (`F1c`), per question, computed by
  ConditionalQA's official `evaluate.py`, unchanged.
* Secondary: answer F1 and EM (conditions ignored), EM with conditions,
  element-level condition precision and recall, share of answers citing any
  condition, tokens and model calls per question.
* RAMDocs: strict accuracy (every gold answer present, no wrong answer
  present, after SQuAD normalisation), gold-answer recall, wrong-answer rate.

## Models

Full matrix: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, local, Q4_K_M,
temperature 0, seed 0. Replication on a stratified subsample (150 conditional,
100 unconditional, 50 unanswerable, drawn with seed 0 from the evaluation set)
on gpt-oss-20b, Qwen 27B and gpt-oss-120b via Groq. Hosted results are reported
as replication of direction, not as confirmatory tests.

## Inference

* Unit of resampling: the **page** (document). Questions on one page share
  chunks and retrieval behaviour.
* Paired differences: mean difference with a BCa bootstrap interval over
  pages (2,000 resamples) and a page-level sign-flip permutation p-value
  (20,000 flips).
* Family-wise error: Holm over the confirmatory family below, separately per
  model, at alpha = 0.05.

## Confirmatory family (per local model, evaluation set)

| ID | Comparison | Population | Direction tested |
|----|------------|------------|------------------|
| C1 | `gold` vs `gold_nocondel` (condition elements deleted) | conditional | two-sided; validity check that F1c measures condition use |
| C2 | `gold` vs `gold_nocondchk` (condition-only chunks removed) | conditional questions with at least one condition-only chunk | two-sided |
| C3 | `goldpad8` vs `top8` (the retrieval gap at equal budget) | conditional | two-sided |
| C4 | `rr8to3` vs `top8` | conditional | two-sided |
| C5 | `nli` vs `top8` | conditional | two-sided |
| C6 | `crs` vs `top8` | conditional | two-sided |
| C7 | `qc` vs `top8` | conditional | two-sided |
| C8 | `qc` vs `top8` | unconditional | non-inferiority, margin 2.0 F1c points: the lower 95% bound of (qc - top8) must exceed -0.02 |

C8 is not in the Holm family (it is a one-sided bound, not a p-value).

## Exploratory (reported, not tested for confirmation)

* Retrieval: answer-chunk vs condition-chunk recall at k = 3..50, three
  rankers, three chunk sizes, two chunking strategies.
* `grade` (per-passage relevance grading) and `select` (listwise selection),
  local models only.
* `adj` (adjacent chunks), `page` (whole page), `qc0` (untrained scorer),
  `top3/5/12/20`.
* The 88 evaluation questions whose gold contains both "yes" and "no": the
  rule-and-exception subset.
* RAMDocs: every reducer vs full context; oracle discard; the operator-by-
  regime contrast (change on ConditionalQA conditional vs change on RAMDocs
  questions with misinformation).
* Error taxonomy of condition failures, computed from cell files: condition
  omitted, wrong condition cited, condition cited where gold has none, answer
  wrong.
* Out-of-distribution: qualifier scores on the project's own 128-instance
  corpus (refinement vs no-conflict pairs).

## Gates

* G2: if `gold` F1c on conditional questions is below 15 for both local
  models, the stage-attribution comparisons move to gpt-oss-120b on the
  hosted subsample and the local results are reported as a floor effect.
* Remedy claims are made only from C7/C8; if C7 is not significant, the paper
  reports that and does not claim the remedy works.

## Decisions taken on the tuning set (2026-11-14, before any evaluation run)

**Generator prompt.** Four wordings of the condition instruction were run with the `gold`
context on the tuning set (205 questions; hosted models on a fixed 60-question sample,
`study/probe.py`). F1c on conditional / unconditional questions:

| Prompt | Instruction for "conditions" | Qwen-7B | Llama-8B | Qwen3.8-27B (probe) |
|---|---|---|---|---|
| v1 | lines stating unresolved requirements (no evidence field) | 12.5 / 6.2 | 14.0 / 12.0 | - |
| v2 | "usually []", evidence field added | 7.6 / 42.1 | - | 12.7 / 82.2 |
| v3 | "list every one of them" | 8.2 / 16.9 | - | - |
| v4 | the benchmark's definition: a requirement that must be satisfied for the answer to be true and that the scenario does not mention | 9.8 / 31.0 | 12.6 / 55.1 | 13.8 / 62.2 |

Under the official metric a stated condition scores zero whenever the gold has none, and
77% of questions have none, so the wording that discourages conditions (v2) scores best
overall. Choosing by overall score would select a generator that cannot lose a condition
because it rarely states one, which biases every stage comparison towards no effect.
**v4 is frozen**: it states the benchmark's own definition of a condition and steers in
neither direction. All four tuning results are reported in the paper.

**Gate G2 is triggered.** `gold` F1c on conditional tuning questions is below 15 for both
local models (9.8 and 12.6). As specified, the generation-level stage comparisons (C1-C3,
C7) are also run on the hosted models over the hosted subsample, and the local results
are reported with the floor effect stated. Even Qwen3.8-27B recovers under 7% of gold
condition elements from gold context, so the generation stage is reported as the
dominant point of loss, with this caveat: the metric credits a condition only when the
exact element is cited.

**Added secondary metric (deterministic).** *Condition noticed*: the share of gold
condition elements present in the context that the generator cites anywhere (as evidence
or as a condition). It separates "the condition was in context and ignored" from "it was
used but not marked as a condition".

**Local matrix, trimmed.** `top5`, `top12`, `top20` (retrieval depth is analysed without
generation) and per-passage `grade` on ConditionalQA (nine calls per question) are dropped
from the local generation matrix. Everything in the confirmatory family is kept.

**Hosted cells.** Per hosted model: `gold` and `top8` and `qc` on the 300-question
subsample; `gold_nocondchk` on its 150 conditional questions.

## Deviations

1. **Hosted serving providers (2026-11-15, after 118 hosted answers, before any hosted
   analysis).** Groq's per-model daily cap made the hosted replication a two-week run. The
   two gpt-oss models are open weights served by other providers, so when Groq's quota for
   one is spent, the same model is called on NVIDIA's API (gpt-oss-20b) or Ollama's cloud
   (both), with identical settings (temperature 0, reasoning effort low, same prompt and
   token limit). Every answer records the provider in `served_by`; the paper reports the
   share served by each and the gold-context F1c by provider. Qwen 27B is served only by
   Groq and is unchanged. No system, question, metric or test changes.
2. **Hosted models (2026-11-15, same day, before any hosted analysis).** Ollama's cloud
   turned out to be paid-only for this account, leaving gpt-oss-120b and Qwen 27B on Groq
   alone (about twelve more days each). Both are replaced in the hosted replication by
   models NVIDIA serves: Gemma-4-31B (`google/gemma-4-31b-it`, dense) and Mistral-Large-4
   (`mistralai/mistral-large-4-1t-a52b`, mixture of experts, 52B active), with the frozen
   prompt, temperature 0 and no other change. The ladder becomes three model families
   instead of two. gpt-oss-120b had answered no hosted question; Qwen 27B had answered 9 of
   them, which are not analysed. Qwen 27B's tuning-set probe (Table 2) is unaffected. The
   hosted results were replication of direction before this change and remain so. NVIDIA
   requests go through a primary key and, if it is limited or failing, a standby key
   (`served_by` says `nvidia` or `nvidia2`); both reach the same hosted model.
3. **Third hosted rung (2026-11-15, before any hosted analysis).** Mistral-Large-4 reasons
   before answering, and on NVIDIA's endpoint its reasoning used up the 3,072-token limit with
   no answer on 55 of its first 86 questions; a low reasoning effort still used 2,959 tokens
   on one of them, reasoning cannot be switched off, and longer limits drop the connection. Its
   answers are not analysed. The rung is Nemotron-3-Ultra (`nvidia/nemotron-3-ultra-550b-a55b`,
   550B mixture of experts, 55B active) with its reasoning mode off, chosen before any of its
   answers were scored because it was the largest model the endpoint served that answered in
   seconds and returned a parseable answer on the two questions tried.
4. **Diagnostics added in revision (2026-11-15, after every confirmatory result was computed).**
   In answer to reviewers, four exploratory analyses were added; none changes or replaces a
   planned test, and all are reported as exploratory: (i) a condition-verification second pass
   over the frozen generator's answers (`study/revision.py`, cells `<system>_verify`); (ii) oracle
   completion (`qcoracle`); (iii) `top8` and `gold` with section-aware chunks end to end, with fixed
   70-word chunking as a size-matched separation control; (iv) every gpt-oss-20b gold-context
   question served by Groq asked again on NVIDIA's API. Also added, from existing outputs only:
   the decomposition of gold conditions in context (stated / evidence only / not cited), the
   completion candidate pool's ceiling, and the scorer's threshold sweep on the evaluation set.
   In the third review round, also from existing outputs: an audit of exact element matching
   (`report.metric_audit`), which credits a missed gold condition when the generator stated another
   element restating it (token F1 >= 0.5, and a loose bound at 1/3), on the gold-context cells.
   In the fourth round, also from existing outputs: the local models' C2 and E1 contrasts restricted to
   the hosted subsample's questions (`confirm.confirmatory`, key `on_hosted`), so that local and hosted
   generators are compared on identical populations.
   Two Qwen2.5-7B `page` answers aborted by the server as repetition loops are scored as
   unanswered, the same rule as for truncated output.
5. **Analyses added in the sixth review round (2026-11-18, after every earlier result was
   computed).** All exploratory and unadjusted; none changes or replaces a planned test.
   (i) *Prompt robustness* (`study/prompts.py`): with the gold context and with the condition-only
   chunks removed (C2's ablation), the hosted subsample is answered under five condition-aware
   prompting strategies besides the frozen v4 wording (direct condition extraction, explicit
   answer-condition pairing, chain-of-condition reasoning, scenario-condition applicability checks,
   structured evidence first), by Qwen2.5-7B, Llama-3.1-8B and Nemotron-3-Ultra. The five prompts
   reuse the frozen lines, worked examples and output contract, were written before any of them was
   run on evaluation questions, and were checked on 12 tuning questions for valid JSON only; none
   was tuned. (ii) *Context-preserving retrieval designs* (`study/baselines.py`): sentence window,
   parent-child, hierarchical (page then chunk) retrieval and query expansion with condition cue
   words, at the top 8's word budget, measured model-free and end to end with both local
   generators on the evaluation set. (iii) *Clean threshold protocol* for completion
   (`study.qualifier clean`, system `qcclean`): each fold's scorer is trained on the other four
   evaluation folds only and its threshold is chosen on the tuning questions under that same
   scorer, so no evaluation label shapes any threshold; the pre-registered C7 and C8 stay as run.
   (iv) *Semantic condition matching* (`study/semantic.py`): a missed gold condition is credited
   when a stated non-gold condition and it entail each other under the study's NLI model (and, as a
   lenient bound, when either entails the other).
6. **Primary completion analysis (2026-11-18, seventh review round).** In the pre-registered protocol the
   threshold for completion was chosen under a scorer trained on all five evaluation folds, so evaluation
   labels shaped the threshold. The clean protocol of deviation 5 (iii) is therefore reported as the primary
   completion analysis: C7 and C8 in the paper use `qcclean`, with Holm over C1-C7 recomputed with that C7.
   The pre-registered protocol is reported beside it as C7^p and C8^p (Holm over C1-C6 with the original C7),
   as a disclosed deviation rather than as independent evidence. The conclusion is the same under both.
7. **Journal revision, TCSST-26-797 (2026-12-09).** In answer to the journal's first review the following
   exploratory, unadjusted analyses were added; C1-C8 are unchanged. (i) *Chunking variants*
   (`study/cqa.py`, `study/round7.py chunking_designs`): rule-exception chunks (headings, list lead-ins and
   condition-cue elements kept with what they qualify) and semantic chunks (breaks below the 2nd
   percentile of consecutive-element Contriever similarity), packed to 150 words, measured against the
   annotation and at the top 8's word budget; rule-exception chunks also end to end (`top8`, `gold`, local
   generators, evaluation set). (ii) *Budget curve*: top-k up to 24, sentence windows and parent-child
   sections passed as whole units with no word limit. (iii) *Operator validation*: reranker against the
   retriever's top 3; contradiction filter with four NLI backbones and thresholds 0.3-0.9, each backbone
   checked on 2,000 MultiNLI validation-matched items; resolver with entropy and equal weights and margins
   0-0.20. (iv) *Power*: minimum detectable paired difference as 2.8 page-clustered standard errors.
   (v) *Single- and multi-answer strata*. (vi) *Condition precision and recall*, the classification of
   spurious conditions, and a post-hoc rule dropping conditions also cited as evidence. (vii) *Generation
   controls* (`study/controls.py`): extract-judge-verify (hosted subsample, gold context, Qwen2.5-7B,
   Llama-3.1-8B, Nemotron-3-Ultra); two further demonstration sets from the tuning pages (seeds 1, 2);
   8-bit Qwen2.5-7B and Llama-3.1-8B (`gold`, `top8`, hosted subsample) against the 4-bit runs; and
   Nemotron-3-Ultra's gold-context answers to 100 seeded questions requested again without the cache.
   (viii) *Human validation of exact condition matching* (`study/human_eval.py`): 151 stratified pairs of a
   missed gold condition and the nearest stated non-gold condition, labelled independently by three
   annotators from the study's field, none of them an author (sheets A, B and C, identical items);
   credited when a majority of the three says "same requirement", with "any annotator" as the lenient bound.
   (ix) *Token-matched budgets and chunker curves* (`round7 budget_sensitivity`): every curve also in
   Qwen2.5 tokenizer tokens, and section-aware, rule-exception and semantic chunks at 3-24 chunks against
   fixed chunks at equal words; chunking-pass timings (`round7 time-chunkers`). (x) *Completion scorer
   inputs* (`round7 variants`, CPU): the untrained reranker with question only, question+scenario+anchor,
   the candidate with its neighbouring chunks, and anchor and candidate read jointly. (xi) *Structural
   missing-caveat flag* (`round7 caveat_flag`): three model-free rules against whether a gold condition
   chunk is missing from the top 8. (xii) *Output budgets* (`round7 output_budgets`): truncation and
   invalid-output counts per model. (xiii) *Operator validation on RAMDocs labels* (`round7
   operator_validation`): contradiction flags by document-type pair, reranker pairwise AUC, and the
   documents relevance grading and listwise selection keep, by type. (xiv) *Size and precision ladder*:
   Qwen2.5 3B, 7B, 14B (Q4_K_M) and 3B at Q8_0 and FP16, `gold` and `top8`, hosted subsample.
   (xv) *Second set of generation controls* (`controls local2`, `hosted2`): extraction and
   extract-judge-verify on the top 8; extraction with the two further demonstration sets; Nemotron-3-Ultra
   with the further demonstration sets; completion under the clean protocol for the hosted generators.
   (xvi) *Other collections* (`study/domains`): HousingQA (US housing statutes), TrialGPT criterion
   annotations on the SIGIR 2016 cohort, and doc2dial, measured model-free exactly as ConditionalQA
   (separation, condition-only chunks, hybrid retrieval at k=8 within each question's scope, the three
   operators on a seeded sample of at most 1,000 conditional questions; intervals bootstrapped over
   documents); gold-context generation on a seeded sample of each (`study/domains/generate.py`).
   (xvii) *Scorer transfer* (`study/domains/scorer_transfer.py`): the trained completion scorer and the
   untrained reranker on four independently annotated collections (Defeasible NLI test, ShARC dev+test,
   argumentative microtexts, CONFLICTS), AUC with Hanley-McNeil intervals; it replaces the author-labelled
   transfer check, which is no longer reported.

8. **Provider withdrawals (2026-12-09, after every earlier hosted cell was complete).** NVIDIA withdrew
   `openai/gpt-oss-20b` on 2026-11-18 and `google/gemma-4-31b-it` on 2026-11-24 (HTTP 410 on both keys), before
   their clean-protocol completion cells (deviation 7, xv) had run. gpt-oss-20b's cell runs on Groq, which
   already served part of its earlier answers (deviation 1); its free tier allows 200,000 tokens a day, about
   a hundred of these calls, so the cell and its rerun take several days. Gemma-4-31B's cell runs on Google's
   Gemini API, which serves the same open weights. That API thinks by default, a reasoning preamble that used up
   the 1,024-token budget in a five-question test, so requests set `reasoning_effort: minimal`, its lowest
   setting for Gemma ("none" and a zero thinking budget are rejected), which returns no reasoning text, as
   NVIDIA's serving did. The seven answers NVIDIA gave before the withdrawal are
   kept apart in `study/runs/provider_check/`. Both models' top-8 cells, mostly served by NVIDIA, are asked again on the
   new provider (`controls.run_top8_rerun`), so that the completion effect compares answers from one provider
   and the two providers' top-8 answers measure the change itself.

9. **Second journal round, TCSST-26-797 (2026-12-19 to 2026-12-20, after every earlier result was computed).**
   All exploratory, unadjusted:
   (i) *Adaptive chunking* (`study/round8.py`, `cqa.chunk_doc`): `dependency` chunks end at the first weak
   link between an element and the three before it (certain where `rulex` glues them or the filter's NLI
   model gives entailment or contradiction of at least 0.5, neither element a heading; otherwise Contriever
   similarity), with the cut-off chosen on the tuning pages only so that segments average the fixed chunks'
   size there (0.735 on a 0.005 grid), segments over 300 words cut at their weakest link and those under 20
   merged; `llmseg` chunks start where local Qwen2.5-14B (Q4_K_M, temperature 0) places a passage start on
   each page shown as numbered elements (pages over 2,000 words in parts ending at a heading; an unusable
   answer packs that part as `fixed`); `oracle` chunks, as many per page as `fixed`, place cuts with the
   annotation to split the fewest gold spans. Measured as the earlier chunkers (separation, condition-only
   chunks, coverage within the top 8's word budget with paired page-bootstrap intervals, top-k curves);
   `dependency` also end to end with the local generators, `top8` and `gold`, evaluation set. NVIDIA's
   Nemotron-3-Ultra, planned as the LLM segmenter, was not being served when segmentation ran.
   (ii) *Five demonstration sets*: seeds 3 and 4 added, drawn excluding every example of the earlier sets
   (`controls.DISJOINT_FROM`); frozen and extraction prompts for the local generators, frozen for
   Gemma-4-31B and Nemotron-3-Ultra; summarised per generator and prompt (mean, SD, range, identical stated
   conditions, every pairwise F1c difference with its interval) against the SD across the six prompting
   strategies (`round8.demo_variability`, Table 5). Gemma-4-31B's five sets, its published set included,
   were asked on the Gemini API (`controls.DEMO_ROUTE`), since NVIDIA no longer serves it (deviation 8);
   Nemotron-3-Ultra's sets 4 and 5 were to be asked on NVIDIA, where its other sets ran, whenever the
   endpoint answered; it was reported degraded from 2026-12-19 and not found from 2026-12-21 23:05, answered
   again on 2026-12-22, and sets 4 and 5 were asked there that night, so all five of its sets come from NVIDIA.
   Asking them on another provider would have confounded the set with the provider.
   (iii) *Agreement on every collection* (`study/domains/agreement.py`): the three non-author annotators
   label a blind sample of 30 lines from each of ConditionalQA, HousingQA, TrialGPT and doc2dial, and 20
   pairs from each of the four scorer-transfer collections, under one guide; Fleiss' kappa with a bootstrap
   interval over items, and the majority against each collection's own label. The three sheets came back
   complete on 2026-12-22 and were analysed as stated, with all three annotators. Added after seeing them,
   as description only: the kappa of the closest pair of annotators per collection (one annotator labels
   far fewer lines "neither" than the other two).
10. **Conditions confirmed by four annotators (fixed 2026-12-23, before any sheet was sent).** Round 1
   (deviation 9 (iii)) found that independent annotators confirm only part of the collections' condition
   labels. This round re-tests the headline stage measures on the conditions they confirm. Module
   `study/domains/confirmed.py`; exploratory, unadjusted; reported beside, never instead of, the results on
   the collections' labels.
   *Annotators.* A, B and C of round 1 and a fourth, D: a non-author from the field, not otherwise involved
   in the study. Each labels the same items alone, in a seeded order of their own, under round 1's guide for
   lines (labels `answer`, `condition`, `neither`), without seeing any collection label.
   *Items* (seed 20261223). (a) ConditionalQA: 80 of the 150 conditional questions of the hosted subsample,
   drawn at random; every condition line of each, as one item per question and line, and as many other lines
   of the same questions' gold chunks, half answer lines and half lines that are neither. Condition lines
   that cannot be shown (headings, lines with fewer than three letters) keep the collection's label.
   (b) TrialGPT, HousingQA and doc2dial: 20 condition lines and 20 other lines (10 answer, 10 neither, as
   round 1's pools allow) from each generation sample, spread over questions, none drawn in round 1.
   (c) 20 of these items shown a second time in each sheet, at least 100 rows from their first showing.
   *Confirmation.* A labelled condition line is confirmed when at least three of the four annotators label it
   `condition`. An unconfirmed one becomes answer evidence, or leaves the gold if at least three label it
   `neither`. Sensitivity: confirmed when at least two of the four label it `condition`.
   *Measures*, on the 80 questions, each computed with the collection's labels and with the confirmed ones,
   with their paired difference and a page-cluster bootstrap interval: (1) separation, fixed 150-word chunks:
   gold over more than one chunk, and a condition-only chunk; (2) retrieval, hybrid ranker, top 8: recall of
   condition chunks against answer chunks; (3) generation with the gold chunks and the frozen prompt, all five
   generators: condition recall, and F1 with conditions by the official metric against the adjusted
   reference; (4) the cost of losing condition-only chunks (C2), on the questions whose removed chunks hold a
   confirmed condition, both cells scored against the adjusted reference. A question left without a confirmed
   condition counts as unconditional and leaves the conditional population; how many do is reported.
   *Agreement.* Fleiss' kappa over the four with an item-bootstrap interval and pairwise Cohen's kappa, per
   collection; the share of condition lines confirmed, with a Wilson interval, per collection; each
   annotator's agreement with themselves on the repeated items.
   *Use.* Every headline claim is restated with its value on confirmed conditions beside its value on the
   collection's labels. A claim stands as worded only where its direction holds on confirmed conditions and,
   where it rested on an interval excluding zero, that interval still excludes zero; otherwise it is revised.
   The recurrence on the other collections is claimed only for a collection whose labels the four confirm
   in the majority.
   *Added 2026-12-23, after the four sheets were sent and before any came back* (a simulated run showed that
   the C2 questions with a confirmed condition may number under 20): C2 also pooled over the five
   generators (each question's loss averaged over them), judged by the same rule; and every value on
   confirmed conditions is reported beside the collection's labels on the same questions, so that a claim
   that fails for want of questions can be told from one that fails on the labels.
   *Added 2026-12-26, after the four sheets came back and the annotators' agreement with each other was
   computed, before any comparison with the collection's labels and before any measure:* A and B give the
   same label to 94% of the lines (Cohen's kappa 0.91; every other pair 0.19 to 0.45), so a further
   sensitivity counts them once: B's sheet left out, a condition is confirmed when at least two of A, C and
   D label it so and leaves the gold when at least two label it `neither`.
   *Correction, 2026-12-26:* the four annotators of this round are four people new to the study, all non-authors
   from the field and not otherwise involved, none of whom labelled in round 1 (the design above planned to
   ask round 1's three again). Each worked independently, as the guide asked, and none used an AI tool; for
   similar rows some copied their own earlier note.
