---
title: "Response to Reviewers — Manuscript TCSST-26-797"
---

**Manuscript:** TCSST-26-797, now titled *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study*

**Decision:** Revise and resubmit

Dear Editor and Reviewers,

We thank the editor and both reviewers for careful and constructive reports. We have revised the manuscript throughout. All revised text is highlighted in yellow in the accompanying highlighted copy (PDF and Word); new or rebuilt tables and figures are marked by a highlighted caption. The clean manuscript is 25 pages, its references follow the Chicago author-date style, the title has nine words, the conclusion is a single paragraph, the figure and table captions have been shortened, and personal pronouns have been removed.

Every number in the paper is still produced by script from the released model outputs (`study/report.py` writes `paper/numbers.tex`), so no value was typed by hand. All analyses added for this revision are exploratory, are labelled as such in the text, and are recorded as a dated deviation in the analysis plan (`study/ANALYSIS_PLAN.md`), which was committed before the first evaluation run. The pre-specified confirmatory tests (C1–C8) are unchanged.

Reviewer comments are summarised in bold; our responses follow. Section, table and figure numbers refer to the revised manuscript.

---

## Reviewer 1

**R1.1 The novelty relative to existing chunking, retrieval, evidence-filtering and conditional-QA work should be clarified.**

Section 2 now ends with a methodological comparison, and Table 1 has been rebuilt for it. Instead of describing each line of work, the table marks for each work five design features: condition-level human gold; chunked open retrieval; stage measurements made against the gold without a language model; evidence reduction tested where the removed passage can be a valid condition; and generation scored on conditions. Each feature exists somewhere in prior work, and the text says so. No prior work we found combines them. The novelty claim is therefore limited to that combination and to the findings it makes possible. The introduction states the contributions in these terms, and the closest work (Chain of Condition, Wan et al., Kumar) is set against them directly.

**R1.2 The conclusions may not generalise beyond UK government guidance; evaluate other domains.**

We searched for a public corpus in another domain (legal, financial or health) whose conditions or exceptions are annotated as spans of the source, which is what the model-free stage measurements require. We found none that is usable. Benchmarks of legal provisions annotate a rule and its defeaters within one provision, not across a document that can be chunked. Contract and policy QA datasets annotate answer spans, not conditions. Annotating a second domain to the standard of ConditionalQA was not feasible within the revision period.

We have therefore narrowed the claims instead of extending them without evidence:

- the abstract, the scope statements and the Limitations subsection (now Section 4.11) say that the quantitative results concern structured English policy guidance;
- the Limitations subsection explains that the method transfers unchanged to any corpus with span-annotated conditions;
- the conclusion names further annotated domains as the first direction for future work.

**R1.3 Compare adaptive or semantic chunking, semantic-dependency chunking, and chunkers that keep rules with their exceptions, with their compute and budget costs.**

Section 3.2 adds two chunkers and Section 4.1 reports them, beside the section-aware chunks and fixed sizes (70, 100 and 300 words) already reported:

- a **rule–exception** chunker, which keeps a heading with what follows, a list with its lead-in sentence, and every element that opens with a condition cue (if, unless, only, except, provided, but, however) with the element before it;
- a **semantic** chunker, which also breaks where the embedding similarity of consecutive elements drops, size-matched to the baseline.

Both reduce separation only modestly. Neither raises condition coverage when the context is held to the same word budget, because the units they keep whole are longer and fewer of them fit. Section 4.1 also gives their costs:

- both are linear passes over the page;
- the semantic chunker needs one embedding per page element;
- the index grows by up to about 11%.

[Rule–exception chunks end to end with both local generators: result to be added when the run completes.]

**R1.4 The evidence-reduction operators are partial or simplified; validate the implementations and limit the claims.**

We validated each implementation where a check was possible:

- **Reranker** (Section 4.3): it does its own job. It keeps 81.0% of the retrieved gold chunks of conditional questions, against 70.1% for the retriever's own top 3.
- **Contradiction filter:** we repeated it with four NLI backbones and four thresholds, 0.3 to 0.9. Each backbone's accuracy on MultiNLI was checked against its model card.
- **ConflictRAG-style resolver:** we varied its weighting scheme and decision margin.

Section 3.3 explains why the resolver scores only three of ConflictRAG's five credibility criteria (the other two need cross-source agreement and citation metadata that the pages do not carry), and that on this corpus it reduces to specificity. The text now states that the results concern these implementations, not the published systems. The Limitations subsection repeats this, and adds that grading and listwise selection are single-call reductions.

**R1.5 Generation shows a precision–recall trade-off; test structured extraction, explicit applicability checks and verification.**

Three analyses were added.

1. **Extract–judge–verify pipeline** (Sections 3.6 and 4.4). Extracted requirement lines and the answer's cited conditions are judged one call per answer as met, not met, open or not a condition, given the scenario. Only the open ones are kept. [Result to be added when the runs complete.]
2. **Condition precision and recall** for every generator and prompt (Figure 4b, Section 4.6).
3. **Root causes of spurious conditions**, with a post-hoc consistency rule (Section 4.6).

Together with the earlier verification pass and the applicability-check prompt, these show the same trade-off: steps that recover more conditions also attach conditions to unconditional answers. The Implications subsection (Section 4.10) recommends separating extraction from the applicability judgement.

**R1.6 Statistical comparability across quantisation, providers and models; distinguish confirmatory from exploratory analyses.**

- **Quantisation:** we added a control that runs both local generators at 8-bit against their 4-bit runs, on the hosted subsample with the gold chunks and the top 8 (Section 4.8). [Result to be added when the runs complete.]
- **Providers:** we added a repeat of Nemotron-3-Ultra's gold-context answers to 100 questions with the response cache disabled. The Groq–NVIDIA check for gpt-oss-20b is reported beside it.
- **Confounds:** the text states that model family, size and serving remain confounded across generators, so no ordering by parameter count is supported.
- **Confirmatory versus exploratory:** Section 3.6 now has an explicit evidential-status paragraph. Only C1–C8 are confirmatory, with the clean threshold protocol primary for C7 and C8. Everything else is exploratory and unadjusted. Table 2 marks every exploratory system.

**R1.7 Completion: the scorer's AUC of 0.72 limits the conclusion, and the oracle shows an interaction with generation; do not generalise the negative result.**

Section 4.7 now states the interaction explicitly. Completion's ceiling is set by the generator: an oracle that adds exactly the missed condition chunks raises coverage substantially but recall only a little. The section adds that, with a generator that stated what it was given, the same retrieval gain could matter. The negative result is now worded throughout as specific to this scorer, these generators and this corpus, and not as evidence against qualifier-aware retrieval in general. The section also explains why the scorer is weak (see R2.12).

**R1.8 The transfer corpus is small and author-labelled; use independent annotation with agreement statistics.**

We agree that the transfer corpus cannot support a claim. An independently annotated transfer corpus was not feasible within the revision period, so we removed the claim. The transfer check is no longer used as evidence. The manuscript mentions it in one sentence as indicative only, with the details left to the repository, and lists its limits in the Limitations subsection. The human validation added for R1.9 has three independent annotators, none of them an author, and agreement statistics.

**R1.9 Exact element matching may understate performance; add a human-validated assessment of semantic equivalence and an error-type analysis.**

We added a human validation (Section 3.6, Section 4.6):

- **Sample:** 151 pairs, each a missed gold condition and the closest condition the same generator stated for the same question. They were drawn from all five generators and stratified by the automatic proxies' scores, so that high-, mid- and low-similarity pairs are all represented.
- **Annotation:** three annotators from the study's field, none of them an author or otherwise involved in the study, labelled every pair independently, blind to generator and stratum, following a written guide. The labels are: the same requirement; the same requirement with narrower or broader scope; a different requirement; not a requirement.
- **Reported:** Fleiss' κ over the three annotators and Cohen's κ for each pair of them, the recall that human-credited matches would add for each generator, how well each proxy agrees with the human verdict, and the distribution of error types.

The section also reports that for most missed gold conditions (68.2%) the generator stated no other condition for that question at all, so they cannot have been paraphrased. [κ and the human-credited recall to be added when the labels are returned.]

**R1.10 Give practical recommendations for deployment.**

A new subsection, Implications for pipeline design (Section 4.10), gives five recommendations, each bounded by the evidence:

1. Chunk by structure, but judge it end to end.
2. Test evidence reducers on conditional data, and do not remove passages of one authoritative source because they appear to contradict each other.
3. Separate requirement extraction from the judgement of applicability.
4. Flag answers whose structurally linked caveat chunk was not retrieved.
5. Report scores separately for conditional and unconditional questions, with condition precision and recall.

**R1.11 Reproducibility: document settings, and make the clean threshold protocol the primary analysis.**

A new reproducibility table (Table 3) lists:

- model identifiers, providers and quantisation;
- context and output budgets;
- prompt version and demonstration sets;
- chunking and retrieval parameters, including the fusion constant;
- operator checkpoints and revisions, and thresholds;
- the completion folds and threshold protocols;
- the inference procedures.

The clean threshold protocol is the primary completion analysis in the text, in Table 6 and in the evidential-status paragraph. The pre-registered protocol is reported beside it for transparency only. All code, prompts and outputs remain public.

**R1.12 Presentation: make the denominators explicit, and avoid a causal decomposition.**

Figure 1 now gives each stage's headline measurement with its denominator. Section 3.1 states that each share has its own denominator, that the shares rank the measured deficits but are not additive, and that in multi-answer questions a lost chunk can affect several answers at once (see R2.1). It defines attribution as stage-wise diagnosis through controlled comparisons, not a causal decomposition. The conclusion uses the same wording.

---

## Reviewer 2

**R2.1 Stage shares are not additive, especially in multi-answer questions.**

We agree, and say so in Section 3.1. Section 4.5 adds a stratified analysis of single- and multi-answer conditional questions. The cost of losing condition-only chunks (C2) is concentrated in single-answer questions, 7.3 and 7.7 points against 2.6 and 3.3, and their gold more often has a condition-only chunk (42.9% against 34.2%). With several answers, a lost chunk may affect one answer while another still scores. The shares are presented only as a ranking of measured deficits.

**R2.2 Justify 150-word element packing over structure-aware chunking.**

Section 3.2 now explains the choice:

- greedy packing to a word budget is the default chunker of common RAG toolkits;
- it needs no knowledge of the corpus;
- because elements are never cut, separation and condition-only chunks follow exactly from the annotation.

Its sensitivity is reported at 70, 100 and 300 words and against three structure-aware chunkers: section-aware, rule–exception and semantic (see R1.3). The structure-aware chunkers reduce separation only modestly and do not raise coverage at equal budget, so the baseline's choice does not drive the conclusions.

**R2.3 Justify the top-8 word budget; consider fixed unit counts and token-matched budgets.**

Section 3.2 gives the rationale. The top 8 (about 1,100 words) leaves room for the instructions, four demonstrations and the output in the local models' 8,192-token window, and holding designs to the same words per question prevents a design from gaining coverage merely by passing more text.

Section 4.2 and Figure 4a now relax that constraint:

- sentence windows and parent–child sections are passed as fixed numbers of whole units with no word limit;
- the top-k chunk curve is extended to k = 24.

At equal words every design lies within about three points of the top-k curve, so the budget was not what held them back.

**R2.4 Report NLI threshold and backbone sensitivity.**

Section 4.3 now reports the filter with four NLI backbones (the study's DeBERTa-v3-base, DeBERTa-v3-large, RoBERTa-base and a DeBERTa-v3-large trained on MNLI, FEVER, ANLI, LingNLI and WANLI) at thresholds from 0.3 to 0.9, with each backbone's MultiNLI accuracy. The backbones reach 87.1% to 90.0% on MultiNLI. Across all sixteen settings, the filter removes 0.3% to 13.8% of condition chunks and 0.3% to 13.4% of answer chunks, never more than 1.6 points apart. A stricter threshold or a weaker backbone removes fewer chunks of both kinds, never fewer conditions alone. At the default threshold it still changes 36.8% to 79.1% of contexts, although every passage comes from one consistent body of guidance. The conclusion that the filter does not distinguish conditions therefore holds across thresholds and backbones.

**R2.5 Justify Entropy-TOPSIS and explain how the CRAG and Astute RAG simplifications limit validity.**

Section 4.3 now reports what the sensitivity analysis showed. Between two passages of gov.uk guidance, specificity is the only criterion that differs, so the TOPSIS closeness of the two candidates is always 1 and 0. As a result:

- entropy and equal weights, and every decision margin from 0 to 0.20, give identical decisions;
- raising the contradiction threshold to 0.9 lowers condition-chunk removal only from 17.4% to 14.4%;
- without specificity the resolver removes nothing.

On this corpus the resolver therefore reduces to keeping the more specific passage, and the text says so. Section 3.3 states that grading and listwise selection keep the published decision but replace the multi-step procedure by one call. The Limitations subsection says that these results concern these reductions, not the published systems.

**R2.6 Report variance across demonstration sets.**

We added two further demonstration sets, drawn from the tuning pages with fixed seeds in the same four slots. The frozen prompt was run with each, with both local generators, on the hosted subsample with the gold chunks (Section 4.4). The range and standard deviation of condition recall and of F1 with conditions across the three sets are reported. [Values to be added when the runs complete.]

**R2.7 Analyse the root causes of spurious conditions, and why the verification pass over-generates.**

Section 4.6 now classifies every stated condition that is not gold. Between 26% and 58% on conditional questions, and between 28% and 75% on unconditional ones, are lines that state the answer itself. Most of the rest are other requirement-like lines on the page. The generators thus confuse the evidence that an answer holds with a requirement that must also hold.

A post-hoc rule that drops any condition a generator also cites as evidence:

- raises F1 with conditions on unconditional questions by 1.2 to 15.8 points;
- lowers it on conditional questions by 1.4 to 8.5 points, because the same double citation also hits true conditions.

The verification pass over-generates for the same reason: asked only for requirements, it adds answer lines and requirements the scenario already settles, at lower precision.

**R2.8 F1 with conditions can distort comparisons; report condition precision and recall.**

Section 3.6 defines condition precision and recall beside the official metric. Section 4.6 and Figure 4b report them for every generator and prompt. The text shows how the metric's zero score for any condition on an unconditional question lets precision dominate the overall score: two generators with similar recall differ by more than twenty points on unconditional questions. Throughout, results are read on conditional and unconditional questions separately, which Section 4.10 recommends as a reporting practice.

**R2.9 Human annotation of false negatives.**

See R1.9. A stratified sample of 151 pairs was labelled independently by three annotators who are not authors, with agreement statistics, and the human-credited matches are re-weighted to each generator's missed conditions.

**R2.10 Separate quantisation from model family, and report provider variance.**

The new 8-bit control varies quantisation within each local model, holding family, size and prompt fixed (Section 4.8). The text states that across the five generators family, size and serving remain confounded. Provider variance is reported by the Groq–NVIDIA repeat for gpt-oss-20b and by a repeat of Nemotron-3-Ultra's answers with the cache disabled. [Values to be added when the runs complete.]

**R2.11 Report power and the minimum detectable effect for the hosted subsample.**

Section 3.6 defines the minimum detectable paired difference at 80% power and a two-sided 5% level from page-clustered standard errors. Section 4.8 reports it:

| Comparison | Hosted subsample | Full evaluation set |
|---|---|---|
| Gold chunks against the top 8 | 6.0–6.9 points | 2.8–3.3 points |
| C2 | 10.1–10.4 points | 4.3–4.7 points |

The text states that smaller effects on the subsample are not evidence of no effect.

**R2.12 Explain why the pairwise scorer underperforms the untrained reranker; consider scenario-conditioned and multi-chunk scoring.**

Section 4.7 gives three reasons:

1. Positives are rare among the candidates (201 against 17,674), so fine-tuning teaches page position and topic more than qualification.
2. Condition chunks share page, topic and vocabulary with their neighbours, which removes the lexical signal a relevance model uses.
3. Whether a chunk is a condition depends on whether the scenario leaves it open. That is a relation to the whole answer, which a scorer of one candidate against one anchor chunk sees only indirectly, although the scenario is part of its input.

Listwise selection, in which the reader judges all candidates together, was the only policy that gained for both generators. The section points to multi-chunk, scenario-conditioned scoring as the more promising design, and states that it was not tested here.

---

## Minor comments

1. **Title of 8–10 words.** The title is now *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study* (nine words).
2. **Replace outdated references.** The three pre-2020 references were replaced with post-2020 sources that describe the same methods:
   - BM25: Lin, Nogueira and Yates (2022), which gives the Okapi BM25 formula the implementation uses;
   - reciprocal rank fusion: Bruch, Gai and Ingber (2024, ACM TOIS), which analyses RRF with the constant used here;
   - Holm's step-down procedure: Menyhart, Weltz and Győrffy (2021, PLOS ONE).

   Every reference is now dated 2020 or later and was checked against its publisher or arXiv record. The list is formatted in Chicago author-date style with full given names.
3. **Conclusion as a single paragraph.** Done. The Limitations, formerly part of the conclusion, are now Section 4.11.
4. **Concise figure captions.** All figure and table captions were shortened to one or two sentences, with definitions moved into the text.
5. **Avoid personal pronouns.** All first-person pronouns were removed, and an automated check now rejects them.

We thank the reviewers again. We believe the revision answers each point, and where a request could not be met in full (a second annotated domain, an independently labelled transfer corpus), we explain why and have narrowed the claims accordingly.

Sincerely,
The authors
