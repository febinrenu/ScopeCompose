---
title: "Response to Reviewers — Manuscript TCSST-26-797 (second round)"
---

**Manuscript:** TCSST-26-797, *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study*

**Decision:** Major Revision

Dear Editor and Reviewers,

We thank the editor and the reviewers for the second report. Each of its three comments has been answered with new evidence in the manuscript, not only with new wording. All changes since the previous submission are highlighted in yellow in the accompanying highlighted copy (PDF and Word); the clean manuscript stays within 25 pages, and the references follow the Chicago format. To make room for the new material within the page limit, some earlier passages were shortened, a few sentences that repeated another section or a table were removed, and two minor details (the share of doc2dial conditions already named in the user's turns, and the count of answers cut off by the output budget) are now reported only in the released results; shortened sentences are highlighted like the new ones.

As before, every number in the paper and in this letter is produced by script from the released outputs (`study/report.py` writes `paper/numbers.tex`, from which this letter is rendered), and the analyses added here are exploratory and recorded as dated deviations in the analysis plan (`study/ANALYSIS_PLAN.md`).

---

## Comment 1: Cross-domain annotation reliability

**Comment.** *Although three additional collections are evaluated, the authors should explicitly distinguish independently annotated benchmark labels from annotations newly validated in this study. Inter-annotator agreement is not consistently established across all domains. Additional demonstration sets and their corresponding performance results are provided. However, a more explicit summary of variability across demonstration configurations would improve the analysis. Additional domain-specific datasets and independent annotation sources are incorporated. Nevertheless, the study does not establish consistent inter-annotator agreement across all the cross-domain collections.*

**Response.** The manuscript now separates, for every collection, the labels its own annotators made from the agreement measured in this study, in a new Table 12 (Section 4.10). Because that first check confirmed only part of ConditionalQA's condition labels, a second and larger annotation round, by four further annotators, tested those labels directly and re-measured the main findings on the conditions they confirm. Its result changes one claim of the paper, and the manuscript now says so.

### First round: agreement on every collection

- **The collections' own labels, used unchanged.** Table 12 lists who made each collection's labels and the agreement its sources report for them. Reading the source papers showed that none of the four collections used for the stage measurements reports a chance-corrected agreement for these labels: ConditionalQA reports the performance of people answering a sample of questions, HousingQA's source database reports raw coder divergence, TrialGPT reports each physician's accuracy against the majority label, and doc2dial's labels are derived automatically, with crowd workers reviewing only dialogue flows. Of the four transfer collections, Defeasible NLI, ShARC and the microtexts report agreement and CONFLICTS does not. Table 9 now points to Table 12 instead of repeating this.
- **Agreement measured here, the same way on all eight collections.** The three annotators who validated exact condition matching (none of them an author) labelled, under one written guide and blind to the collection's label, a stratified sample of every collection: 30 lines from each stage collection as answer, condition or neither, and 20 candidate pairs from each transfer collection as qualifying the anchor or not (Sections 3.7 and 4.10).
- **What the agreement shows.** Fleiss' kappa among the three annotators ranges from 0.08 to 0.69 across the collections (Table 12, with 95% intervals over items):
  - **TrialGPT:** substantial agreement (kappa 0.69), and the annotators' majority confirms 100.0% of the collection's conditions.
  - **ConditionalQA:** kappa 0.28; the majority confirms 41.7% of the benchmark's conditions as open conditions and labels most of the others as part of the answer, since a line often states both.
  - **doc2dial and HousingQA:** kappa 0.12 and 0.08; the majority confirms only 8.3% of doc2dial's and 0.0% of HousingQA's conditions. The annotators' notes give the reasons: doc2dial's preconditions have mostly been settled earlier in the dialogue, and HousingQA's caveat provisions mostly address a different point of law from the question.
  - **Transfer collections:** kappa 0.47 to 0.68. The majority agrees with the labels of Defeasible NLI, ShARC and the microtexts (Cohen's kappa 0.70, 0.50 and 0.50) but rejects every CONFLICTS pair labelled as qualifying (kappa −0.30), so Table 9 does not test qualification on CONFLICTS; Section 4.10 says so.
  - **The annotators themselves:** on ConditionalQA and doc2dial most of the disagreement comes from one annotator, who labels few lines as "neither"; the other two agree with kappa 0.79 and 0.80. All three annotators are reported, as planned.

### Second round: are the benchmark's conditions confirmed, and do the findings hold on those that are?

- **Design, fixed before any sheet was sent** (analysis plan, deviation 10; repository commits 3aba6c8 and 2ddcfef). Four further annotators from the study's field, none an author and none involved in the first round or otherwise in the study, each labelled 486 lines as answer, condition or neither, blind to the labels and working independently under a written guide, without discussing items with one another: every condition line of 80 random conditional questions of the hosted subsample (173 lines), as many other lines from the same gold chunks, 40 new lines from each of TrialGPT, HousingQA and doc2dial, and 20 repeated lines to measure self-agreement. A condition counts as confirmed when at least three of the four call it one. The sample, this rule and the analysis code were committed before the sheets went out; the key linking lines to labels stayed out of the repository until the sheets were back, and its SHA-256 fingerprint, recorded in the plan beforehand, is checked by the tests.
- **Agreement.** On ConditionalQA, Fleiss' kappa is 0.32 (95% interval 0.28 to 0.37), and 0.18 for condition against not a condition; on the other stage collections it is 0.40 (TrialGPT), 0.31 (HousingQA) and 0.52 (doc2dial). Two annotators agree far more closely with each other (kappa 0.90) than any other pair (0.08 to 0.40). Each annotator gave the same label to 100% of their own repeated lines. All four worked independently and none used an AI tool; for similar lines some reused their own earlier wording in the free-text notes, which no measure uses. Because the close pair's agreement stands apart, a sensitivity analysis that counts them once (one of the pair left out, and two of the remaining three confirming) was added to the plan, dated and committed (ebecb88) after agreement was computed and before any measure was compared with the labels.
- **Few of ConditionalQA's condition labels are confirmed.** Three of four confirm 16.8% (95% CI 11.9 to 23.0) of the 173 labelled conditions, call 35 neither, and call most of the rest part of the answer; two of four confirm 48.0%, in line with the first round's majority of three (41.7%). Elsewhere three of four confirm 95% of TrialGPT's conditions, 15% of doc2dial's (35% with two of four) and 0% of HousingQA's (15%). The cross-collection claims now rest on TrialGPT alone.
- **Re-measured on the confirmed conditions** (Table R1; Table 13 and Section 4.10). On the 25 questions that keep a confirmed condition:
  - chunking separates the gold as often as on the labels (64.0% either way), and a condition sits in a chunk of its own for 20.0% of questions instead of 32.0%;
  - retrieval is still not biased against conditions: the condition–answer gap (−7.2 points, 95% CI −23.2 to +0.7) includes zero;
  - the generators state more of the confirmed conditions than of the labelled ones (by +3.5 to +9.2 points, each interval including zero; +3.5 to +9.6 with two of four, each excluding zero), yet at most 40.5%, so the generation deficit holds.
- **The cost of losing condition-only chunks (C2) is not confirmed.** On the labels, removing condition-only chunks from the gold costs +10.5 points (95% CI +4.0 to +20.0) of F1 with conditions, averaged over the five generators on the 28 sampled questions with such a chunk. Only 7 of them keep a condition-only chunk whose condition three of four confirm; there the cost is +3.8 points (95% CI −5.6 to +14.4), against +4.7 points (95% CI +0.1 to +16.6) on the same questions' labels. With two of four (14 questions) it is +7.1 points (95% CI +0.5 to +16.6); counting the close pair once (12 questions), +3.9 points (95% CI −2.2 to +11.1). No single generator's cost is confirmed under the primary rule (Table R2). The estimates stay positive, but too few questions remain to confirm the cost, and the manuscript now states the C2 finding as a finding on the benchmark's labels.

**Table R1.** Stage measures on the 80 sampled ConditionalQA questions with the collection's labels, and on the 25 keeping a condition that three of four annotators confirm, with the labels and with the confirmed conditions (%, or points for C2, whose rows cover the 28 questions with a condition-only chunk and the 7 keeping a confirmed one; 95% intervals over pages, coarse where questions are few).

| Measure | Labels, all 80 questions | Labels, 25 kept | Confirmed | Difference |
|---|---|---|---|---|
| *Chunking (fixed 150 words)* |  |  |  |  |
| gold in more than one chunk | 67.5 [56.8, 76.9] | 64.0 [40.0, 76.0] | 64.0 [40.0, 76.0] | 0.0 [0.0, 0.0] |
| a condition-only chunk | 35.0 [24.4, 45.9] | 32.0 [12.0, 48.0] | 20.0 [4.0, 36.0] | −12.0 [−32.0, −4.0] |
| *Retrieval (hybrid, top 8): chunks found* |  |  |  |  |
| condition chunks | 72.1 [61.5, 80.7] | 68.0 [46.0, 80.0] | 64.0 [40.0, 76.0] | −4.0 [−16.0, −2.0] |
| answer chunks | 70.3 [60.6, 79.2] | 66.7 [44.9, 81.2] | 68.1 [48.6, 82.6] | 1.4 [−1.4, 8.7] |
| *Generation, gold chunks: condition recall* |  |  |  |  |
| Qwen2.5-7B | 20.4 [11.9, 33.1] | 28.9 [11.1, 50.0] | 32.4 [13.6, 56.4] | 3.5 [−16.1, 16.7] |
| Llama-3.1-8B | 12.7 [7.5, 20.4] | 13.3 [5.3, 30.6] | 18.9 [8.7, 35.5] | 5.7 [−1.8, 14.5] |
| gpt-oss-20b | 17.7 [11.6, 25.7] | 24.1 [12.9, 40.0] | 29.7 [17.1, 45.7] | 5.6 [−2.9, 17.8] |
| Gemma-4-31B | 18.2 [11.0, 27.0] | 24.1 [13.2, 41.7] | 32.4 [18.6, 51.4] | 8.3 [−0.3, 20.6] |
| Nemotron-3-Ultra | 21.5 [13.1, 34.7] | 31.3 [15.5, 56.0] | 40.5 [21.4, 64.7] | 9.2 [−1.1, 25.2] |
| *Loss without condition-only chunks (C2), points of F1 with conditions* |  |  |  |  |
| Qwen2.5-7B | 6.7 [1.7, 18.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Llama-3.1-8B | 12.2 [2.0, 25.2] | 2.4 [−14.3, 16.7] | 13.9 [−0.9, 28.6] | 11.5 [0.0, 25.8] |
| gpt-oss-20b | 12.4 [3.5, 24.5] | 8.7 [0.0, 14.6] | 8.6 [0.0, 14.3] | −0.1 [−0.5, 0.0] |
| Gemma-4-31B | 7.2 [−0.6, 20.1] | 3.6 [0.0, 7.1] | −3.6 [−28.6, 3.6] | −7.1 [−35.7, −7.1] |
| Nemotron-3-Ultra | 13.9 [3.0, 27.5] | 9.1 [0.0, 25.4] | 0.2 [−21.0, 21.6] | −8.9 [−35.7, −1.8] |
| mean of the five | 10.5 [4.0, 20.0] | 4.7 [0.1, 16.6] | 3.8 [−5.6, 14.4] | −0.9 [−11.4, 3.4] |

**Table R2.** The C2 loss per generator under each rule, on the questions that keep a confirmed condition-only chunk (points of F1 with conditions; 95% intervals over pages). "Stands" applies the rule fixed in the plan: the confirmed estimate has the labels' direction and, where the labels' interval excludes zero, its own interval excludes zero on the same side. With 7 to 14 questions the page bootstrap has few distinct resamples, so some intervals are coarse.

| Rule | Generator | Questions | Labels, same questions | Confirmed | Stands |
|---|---|---|---|---|---|
| three of four (primary) | Qwen2.5-7B | 7 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
|  | Llama-3.1-8B | 7 | 2.4 [−14.3, 16.7] | 13.9 [−0.9, 28.6] | no |
|  | gpt-oss-20b | 7 | 8.7 [0.0, 14.6] | 8.6 [0.0, 14.3] | no |
|  | Gemma-4-31B | 7 | 3.6 [0.0, 7.1] | −3.6 [−28.6, 3.6] | no |
|  | Nemotron-3-Ultra | 7 | 9.1 [0.0, 25.4] | 0.2 [−21.0, 21.6] | no |
|  | mean of the five | 7 | 4.7 [0.1, 16.6] | 3.8 [−5.6, 14.4] | no |
| two of four | Qwen2.5-7B | 14 | 0.4 [0.0, 1.2] | 0.0 [0.0, 0.0] | no |
|  | Llama-3.1-8B | 14 | 6.0 [−4.8, 21.4] | 9.5 [−2.4, 23.8] | no |
|  | gpt-oss-20b | 14 | 7.9 [2.9, 18.7] | 7.9 [2.9, 18.7] | yes |
|  | Gemma-4-31B | 14 | 8.9 [0.0, 30.4] | 5.4 [−7.1, 25.0] | yes |
|  | Nemotron-3-Ultra | 14 | 16.5 [3.6, 36.9] | 12.9 [−3.6, 33.9] | no |
|  | mean of the five | 14 | 7.9 [2.5, 17.4] | 7.1 [0.5, 16.6] | yes |
| two of A, C and D | Qwen2.5-7B | 12 | 0.5 [0.0, 1.4] | 0.0 [0.0, 0.0] | no |
|  | Llama-3.1-8B | 12 | 1.4 [−8.3, 12.5] | 8.1 [−0.5, 20.8] | no |
|  | gpt-oss-20b | 12 | 5.1 [1.7, 10.2] | 5.0 [0.0, 8.3] | no |
|  | Gemma-4-31B | 12 | 2.1 [0.0, 6.2] | −2.1 [−18.8, 2.1] | no |
|  | Nemotron-3-Ultra | 12 | 13.7 [1.2, 38.7] | 8.5 [−8.1, 33.5] | no |
|  | mean of the five | 12 | 4.5 [0.7, 13.0] | 3.9 [−2.2, 11.1] | no |

The manuscript's new Table 13 gives the round's agreement and confirmed shares for every stage collection and these measures on ConditionalQA, with the five generators' condition recall as a range and their C2 loss as a mean, under the primary rule and with two of four; Tables R1 and R2 give every generator separately. The four sheets, the key, the analysis code and its output are in the repository (`paper/annotation/confirm_items_annotator_A.xlsx` to `_D.xlsx`, `study/artifacts/human_eval/confirm_key.json`, `study/domains/confirmed_analysis.py`, `study/artifacts/human_eval/confirm_results.json`).

### What changed in the manuscript

- **Section 4.10** reports both rounds: Table 12 with the first round's agreement, and a new paragraph, "Conditions confirmed by four further annotators", with a new Table 13 giving the second round's agreement, the confirmed shares and the re-measured findings.
- **The C2 finding is stated on the benchmark's labels** in the abstract, the introduction, Section 4.10, the Limitations and the conclusion, each adding that too few independently confirmed conditions remain to confirm it. The first sentence of the Limitations now gives the confirmed share.
- **The abstract, the introduction and the conclusion** say that the pattern recurs on clinical-trial eligibility, the only other collection whose condition labels the annotators confirm, and the introduction adds that on the housing and service pages the labels mark lines that annotators seldom judge open conditions.
- **The ethical statement and the contributions** now count seven non-author annotators.

The labels made in this study are thus of three kinds, by seven annotators, none an author: the 151 ConditionalQA pairs that validate exact condition matching (Section 3.7) and the 30 lines per stage collection and 20 pairs per transfer collection of the first round, all by the same three annotators, and the 486 lines each of the second round's four. Every label used in a measurement is still the collection's own; the two checks show how far each can be trusted, and where the evidence does not reach, as for the C2 cost, the manuscript now says so.

The part of this comment on demonstration configurations is answered under Comment 3.

---

## Comment 2: Adaptive chunking

**Comment.** *The revised experiments compare several structure-aware chunking strategies, but adaptive segmentation based on semantic dependencies between answers, rules, and exceptions remains unexplored. The authors should acknowledge this limitation more explicitly. Section-aware, rule–exception, and semantic chunking strategies have been evaluated. However, adaptive chunking and deeper semantic dependency preservation remain unexplored.*

**Response.** Adaptive, dependency-aware segmentation is now tested directly, and what remains untested is stated explicitly. Three chunkers were added (Section 3.2, Table 3), all keeping whole page elements so that separation and coverage stay exact:

1. **Dependency-linked chunks** fill no word budget. Each element is linked to the most similar of the three elements before it, and a chunk ends where that link is weak. A link is certain where the rule–exception chunker would join the two elements (a heading with what follows, a list with its lead-in, a condition cue such as "unless") or where the study's NLI model finds entailment or contradiction between them, so an exception that contradicts its rule stays with it; otherwise the link is the two elements' embedding similarity. The cut-off (0.735) was set on the tuning pages only, so that chunks match the fixed chunks' mean size there.
2. **LLM-segmented chunks:** Qwen2.5-14B reads each page as numbered elements and chooses where each passage starts, instructed to keep every rule with its conditions, exceptions and limits, a list with its lead-in and a heading with what follows.
3. **An oracle** that reads the annotation: as many chunks per page as fixed packing makes, with the cuts placed to split the annotated gold as little as possible. No system could build it; it bounds what any segmentation of that size could gain.

The results (Section 4.1, Figure 2b) are:

- **Dependency-linked chunking keeps rules with their exceptions.** Dependency-linked chunks (mean 138 words, against 134 for fixed chunks) split the gold of 56.9% of conditional questions, against 72.1% (−15.2 points (95% CI −19.2 to −11.7; p<0.001)), and leave a condition in a chunk of its own for 26.1%, against 38.7%. LLM-segmented chunks (mean 76 words) give 69.0% and 35.7%, not reliably different from fixed chunks (−3.1 points (95% CI −7.5 to +0.5; p = 0.155)); the model returned a usable segmentation for every part of all 652 pages.
- **It does not retrieve more conditions at equal context size.** Within the top 8's word budget, condition coverage changes by −0.2 points (95% CI −4.0 to +3.0; p = 0.904) for dependency-linked and −0.3 points (95% CI −3.3 to +2.8; p = 0.845) for LLM-segmented chunks, and along the top-k curve both stay within −1.1 to +5.6 points of fixed chunks at equal words.
- **Segmentation alone cannot close the gap.** Even the oracle, which leaves 35.4% split, changes coverage by only +1.2 points (95% CI −2.3 to +4.1; p = 0.492), although it puts all the gold in context for +8.0 points more questions. Condition chunks are therefore lost mainly in ranking, not where chunks are cut.
- **End to end, keeping conditions with their answers does not change the answers.** The top 8 dependency-linked chunks show the generators 79.4% of the gold conditions, against 72.7% for fixed chunks, yet F1 with conditions on conditional questions changes by −0.7 points (95% CI −2.0 to +0.8; p = 0.326) for Qwen2.5-7B and 0.0 points (95% CI −1.4 to +1.5; p = 0.977) for Llama-3.1-8B; with the gold chunks the changes are −0.5 points (95% CI −2.4 to +1.5; p = 0.621) and −0.6 points (95% CI −2.4 to +1.2; p = 0.531). This agrees with the generation finding: conditions that reach the generator are still mostly left unstated.

The limitation is now stated explicitly in Section 4.12: "Adaptive segmentation was tested with structural, cue, entailment and embedding links and with one LLM segmenter; segmenters trained on annotated rule–exception or discourse relations, and segmentation optimised jointly with retrieval, remain untested, although the oracle bounds what segmentation alone can add at equal size." Implication (i) in Section 4.11 now says that comparisons should be made at equal context size and that the remaining loss lies in ranking.

---

## Comment 3: Demonstration-set variability

**Comment.** *The additional demonstration configurations are useful, but a consolidated comparison of their variability would strengthen the reproducibility of the generation findings.*

**Response.** The comparison is now consolidated in a new Table 5, and it rests on five demonstration sets instead of three. Two further sets were drawn from the tuning pages with fixed seeds, excluding every example used by an earlier set; the caption states that sets 2 and 3 share two of their four examples and sets 4 and 5 share none. The per-set rows were removed from Table 4.

For every generator and prompt, Table 5 gives:

- the mean and standard deviation over the sets of condition precision and recall, F1 with conditions on conditional and unconditional questions, and unconditional answers that name a condition;
- the share of conditional questions whose stated conditions are identical in every set;
- the largest difference between two sets, with its 95% interval over pages.

It covers both local generators under the frozen and the direct-extraction prompts, and two hosted generators, Gemma-4-31B and Nemotron-3-Ultra, each with all five sets asked on one provider. NVIDIA no longer serves Gemma, so its five sets, the published one included, were asked on the Gemini API. Nemotron's five sets all come from NVIDIA, which served its published set; its endpoint was unavailable from 19 to 22 December, and sets 4 and 5 were asked once it answered again.

The findings (Section 4.4) are:

- F1 with conditions on conditional questions varies with an SD of 1.1 to 2.3 points across sets (largest range 5.4 points). This is close to its SD across the six prompting strategies of Table 4 (2.2 to 2.8 points).
- 10 of the 60 pairwise differences between sets have an interval excluding zero.
- The share of unconditional answers naming a condition moves by up to 27.0 points.
- Only 16.0% to 53.3% of conditional questions receive the same conditions from every set.

The manuscript therefore treats differences between prompting strategies of that size as not reliable. The generation finding itself does not depend on the demonstrations: condition recall stays at or below 39.5% under every set. Table 5's F1 values are rescored per set with the benchmark's official scorer from the raw outputs (`paper/check_tables.py`).

---

We hope these changes address the reviewers' concerns, and we thank them again for their time.
