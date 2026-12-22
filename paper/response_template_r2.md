---
title: "Response to Reviewers — Manuscript TCSST-26-797 (second round)"
---

**Manuscript:** TCSST-26-797, *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study*

**Decision:** Major Revision

Dear Editor and Reviewers,

We thank the editor and the reviewers for the second report. Each of its three comments has been answered with new evidence in the manuscript, not only with new wording. All changes since the previous submission are highlighted in yellow in the accompanying highlighted copy (PDF and Word); the clean manuscript stays within 25 pages, and the references follow the Chicago format. To make room for the new tables within the page limit, some earlier passages were shortened without changing what they report, and a few sentences that repeated another section were removed; shortened sentences are highlighted like the new ones.

As before, every number in the paper and in this letter is produced by script from the released outputs (`study/report.py` writes `paper/numbers.tex`, from which this letter is rendered), and the analyses added here are exploratory and recorded as dated deviations in the analysis plan (`study/ANALYSIS_PLAN.md`).

---

## Comment 1: Cross-domain annotation reliability

**Comment.** *Although three additional collections are evaluated, the authors should explicitly distinguish independently annotated benchmark labels from annotations newly validated in this study. Inter-annotator agreement is not consistently established across all domains. Additional demonstration sets and their corresponding performance results are provided. However, a more explicit summary of variability across demonstration configurations would improve the analysis. Additional domain-specific datasets and independent annotation sources are incorporated. Nevertheless, the study does not establish consistent inter-annotator agreement across all the cross-domain collections.*

**Response.** The manuscript now separates, for every collection, the labels its own annotators made from the agreement measured in this study, in a new Table 12 (Section 4.10).

- **The collections' own labels, used unchanged.** Table 12 lists who made each collection's labels and the agreement its sources report for them. Reading the source papers showed that none of the four collections used for the stage measurements reports a chance-corrected agreement for these labels: ConditionalQA reports the performance of people answering a sample of questions, HousingQA's source database reports raw coder divergence, TrialGPT reports each physician's accuracy against the majority label, and doc2dial's labels are derived automatically, with crowd workers reviewing only dialogue flows. Of the four transfer collections, Defeasible NLI, ShARC and the microtexts report agreement and CONFLICTS does not. Table 9 now points to Table 12 instead of repeating this.
- **Agreement measured here, the same way on all eight collections.** The three annotators who validated exact condition matching (none of them an author) labelled, under one written guide and blind to the collection's label, a stratified sample of every collection: {{agLinesPer}} lines from each stage collection as answer, condition or neither, and {{agPairsPer}} candidate pairs from each transfer collection as qualifying the anchor or not (Sections 3.7 and 4.10).
- **What the agreement shows.** Fleiss' kappa among the three annotators ranges from {{agFleissMin}} to {{agFleissMax}} across the collections (Table 12, with 95% intervals over items):
  - **TrialGPT:** substantial agreement (kappa {{agTrFleiss}}), and the annotators' majority confirms {{agTrConfirmed}}% of the collection's conditions.
  - **ConditionalQA:** kappa {{agCqaFleiss}}; the majority confirms {{agCqaConfirmed}}% of the benchmark's conditions as open conditions and labels most of the others as part of the answer, since a line often states both.
  - **doc2dial and HousingQA:** kappa {{agDdFleiss}} and {{agHqFleiss}}; the majority confirms only {{agDdConfirmed}}% of doc2dial's and {{agHqConfirmed}}% of HousingQA's conditions. The annotators' notes give the reasons: doc2dial's preconditions have mostly been settled earlier in the dialogue, and HousingQA's caveat provisions mostly address a different point of law from the question.
  - **Transfer collections:** kappa {{agMicroFleiss}} to {{agConfFleiss}}. The majority agrees with the labels of Defeasible NLI, ShARC and the microtexts (Cohen's kappa {{agDnliVsBench}}, {{agSharcVsBench}} and {{agMicroVsBench}}) but rejects every CONFLICTS pair labelled as qualifying (kappa {{agConfVsBench}}).
  - **The annotators themselves:** on ConditionalQA and doc2dial most of the disagreement comes from one annotator, who labels few lines as "neither"; the other two agree with kappa {{agCqaPairMax}} and {{agDdPairMax}}. All three annotators are reported, as planned; the majority label, which the comparisons with the collections' labels use, rests mostly on the two who agree.
- **What changed in the manuscript as a result.** Section 4.10 reports these findings. The Limitations now state that independent annotators confirm only part of ConditionalQA's conditions, and that on HousingQA and doc2dial the stage pattern concerns labelled lines that the annotators seldom judge to be open conditions. The abstract, the introduction and the conclusion now say that the other collections' condition labels are confirmed only for the clinical one. Section 4.10 also notes that Table 9's CONFLICTS result does not test qualification, because the annotators do not read that collection's labels as qualification.

The labels validated in this study are thus of two kinds, both made by the same three non-author annotators: the {{heN}} ConditionalQA pairs that validate exact condition matching (Section 3.7), and the {{agLinesPer}} lines per stage collection and {{agPairsPer}} pairs per transfer collection above. Every label used in a measurement is still the collection's own; the new check shows how far each can be trusted.

The part of this comment on demonstration configurations is answered under Comment 3.

---

## Comment 2: Adaptive chunking

**Comment.** *The revised experiments compare several structure-aware chunking strategies, but adaptive segmentation based on semantic dependencies between answers, rules, and exceptions remains unexplored. The authors should acknowledge this limitation more explicitly. Section-aware, rule–exception, and semantic chunking strategies have been evaluated. However, adaptive chunking and deeper semantic dependency preservation remain unexplored.*

**Response.** Adaptive, dependency-aware segmentation is now tested directly, and what remains untested is stated explicitly. Three chunkers were added (Section 3.2, Table 3), all keeping whole page elements so that separation and coverage stay exact:

1. **Dependency-linked chunks** fill no word budget. Each element is linked to the most similar of the three elements before it, and a chunk ends where that link is weak. A link is certain where the rule–exception chunker would join the two elements (a heading with what follows, a list with its lead-in, a condition cue such as "unless") or where the study's NLI model finds entailment or contradiction between them, so an exception that contradicts its rule stays with it; otherwise the link is the two elements' embedding similarity. The cut-off ({{chDepTau}}) was set on the tuning pages only, so that chunks match the fixed chunks' mean size there.
2. **LLM-segmented chunks:** Qwen2.5-14B reads each page as numbered elements and chooses where each passage starts, instructed to keep every rule with its conditions, exceptions and limits, a list with its lead-in and a heading with what follows.
3. **An oracle** that reads the annotation: as many chunks per page as fixed packing makes, with the cuts placed to split the annotated gold as little as possible. No system could build it; it bounds what any segmentation of that size could gain.

The results (Section 4.1, Figure 2b) are:

- **Dependency-linked chunking keeps rules with their exceptions.** Dependency-linked chunks (mean {{chDepWords}} words, against {{chFixedWords}} for fixed chunks) split the gold of {{chDepSep}}% of conditional questions, against {{chFixedSep}}% ({{chDepSepDiff}}), and leave a condition in a chunk of its own for {{chDepOnly}}%, against {{chFixedOnly}}%. LLM-segmented chunks (mean {{chLlmWords}} words) give {{chLlmSep}}% and {{chLlmOnly}}%, not reliably different from fixed chunks ({{chLlmSepDiff}}); the model returned a usable segmentation for every part of all {{nPages}} pages.
- **It does not retrieve more conditions at equal context size.** Within the top 8's word budget, condition coverage changes by {{chDepCovDiff}} for dependency-linked and {{chLlmCovDiff}} for LLM-segmented chunks, and along the top-k curve both stay within {{chAdaMinGain}} to {{chAdaMaxGain}} points of fixed chunks at equal words.
- **Segmentation alone cannot close the gap.** Even the oracle, which leaves {{chOraSep}}% split, changes coverage by only {{chOraCovDiff}}, although it puts all the gold in context for {{chOraCompleteDiffPt}} more questions. Condition chunks are therefore lost mainly in ranking, not where chunks are cut.
- **End to end, keeping conditions with their answers does not change the answers.** The top 8 dependency-linked chunks show the generators {{adETopCtxQwen}}% of the gold conditions, against {{adETopCtxBaseQwen}}% for fixed chunks, yet F1 with conditions on conditional questions changes by {{adETopCFullQwen}} for Qwen2.5-7B and {{adETopCFullLlama}} for Llama-3.1-8B; with the gold chunks the changes are {{adEGoldCFullQwen}} and {{adEGoldCFullLlama}}. This agrees with the generation finding: conditions that reach the generator are still mostly left unstated.

The limitation is now stated explicitly in Section 4.12: "Adaptive segmentation was tested with structural, cue, entailment and embedding links and with one LLM segmenter; segmenters trained on annotated rule–exception or discourse relations, and segmentation optimised jointly with retrieval, remain untested, although the oracle bounds what segmentation alone can add at equal size." Implication (i) in Section 4.11 now says that comparisons should be made at equal context size and that the remaining loss lies in ranking.

---

## Comment 3: Demonstration-set variability

**Comment.** *The additional demonstration configurations are useful, but a consolidated comparison of their variability would strengthen the reproducibility of the generation findings.*

**Response.** The comparison is now consolidated in a new Table 5, and it rests on five demonstration sets instead of three. Two further sets were drawn from the tuning pages with fixed seeds, excluding every example used by an earlier set; the caption states that sets 2 and 3 share two of their four examples and sets 4 and 5 share none. The per-set rows were removed from Table 4.

For every generator and prompt, Table 5 gives:

- the mean and standard deviation over the sets of condition precision and recall, F1 with conditions on conditional and unconditional questions, and unconditional answers that name a condition;
- the share of conditional questions whose stated conditions are identical in every set;
- the largest difference between two sets, with its 95% interval over pages.

It covers both local generators under the frozen and the direct-extraction prompts, and two hosted generators: Gemma-4-31B, whose five sets were all asked on one provider, and Nemotron-3-Ultra, with its first three sets only. NVIDIA, which served those three, reported the model degraded from 19 December and withdrew it on 21 December before sets 4 and 5 could be asked; asking them on another provider would have confounded the demonstration set with the provider, so Table 5 marks the row instead.

The findings (Section 4.4) are:

- F1 with conditions on conditional questions varies with an SD of {{dvSdMin}} to {{dvSdMax}} points across sets (largest range {{dvRangeMax}} points). This is close to its SD across the six prompting strategies of Table 4 ({{dvStratSdMin}} to {{dvStratSdMax}} points).
- {{dvPairsSig}} of the {{dvPairs}} pairwise differences between sets have an interval excluding zero.
- The share of unconditional answers naming a condition moves by up to {{dvAnyURangeMax}} points.
- Only {{dvSameMin}}% to {{dvSameMax}}% of conditional questions receive the same conditions from every set.

The manuscript therefore treats differences between prompting strategies of that size as not reliable. The generation finding itself does not depend on the demonstrations: condition recall stays at or below {{dvRecallMax}}% under every set. Table 5's F1 values are rescored per set with the benchmark's official scorer from the raw outputs (`paper/check_tables.py`).

---

We hope these changes address the reviewers' concerns, and we thank them again for their time.
