---
title: "Response to Reviewers — Manuscript TCSST-26-797"
---

**Manuscript:** TCSST-26-797, now titled *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study*

**Decision:** Revise and resubmit

Dear Editor and Reviewers,

We thank the editor and both reviewers for careful and constructive reports, which have led to a substantially stronger study. Every comment has been addressed in the manuscript, most with new experiments. All revised text is highlighted in yellow in the accompanying highlighted copy (PDF and Word). The clean manuscript has 25 pages; references are cited by number in order of first appearance, as the journal's template shows, and each entry follows the Chicago format the template asks for; the title has eight words (hyphenated compounds counted as one); the conclusion is a single paragraph; the figure and table captions have been shortened; and personal pronouns have been removed.

Every number in the paper, and in this letter, is produced by script from the released model outputs (`study/report.py` writes `paper/numbers.tex`, and this letter is rendered from the same file), so no value was typed by hand. All analyses added in response to the reviews are exploratory, are labelled as such in the text, and are recorded as dated deviations in the analysis plan (`study/ANALYSIS_PLAN.md`), which was committed before the first evaluation run. The pre-specified confirmatory comparisons C1–C8 are retained; for C7 and C8 the corrected clean threshold protocol is now primary, and the results under the originally pre-registered protocol are reported beside it for transparency.

Reviewer comments are summarised in bold; our responses follow. Section, table and figure numbers refer to the revised manuscript.

---

## Reviewer 1

**R1.1 The novelty relative to existing chunking, retrieval, evidence-filtering and conditional-QA work should be clarified.**

Section 2 now ends with a methodological comparison, and Table 1 has been rebuilt for it. Instead of describing each line of work, the table marks for each of the closest studies five design features: condition-level human gold; chunked open retrieval; stage measurements made against the gold without a language model; evidence reduction tested where the removed passage can be a valid condition; and generation scored on conditions. Each feature exists somewhere in prior work, and the text says so; no prior work combines them. The novelty claim is therefore limited to that combination and to the three measurements it makes possible, which the text names: the cost of losing a separately chunked condition while everything else the answer needs is present (C2); whether evidence reducers delete valid conditions, scored against condition-level gold where removal is wrong; and an oracle that adds exactly the missing condition chunks, separating a weak scorer from a generation ceiling. The introduction states the contributions in these terms, and the closest work (Chain of Condition, Wan et al., Kumar) is set against them directly.

**R1.2 The conclusions may not generalise beyond UK government guidance; evaluate other domains.**

The stage measurements are now repeated on three public collections from other domains whose annotation places an answer and the conditions it depends on in the source text (Section 3.6, Section 4.10, Table 10):

- **HousingQA** (legal): United States state housing law, answered from statutes; the quoted excerpts are answer elements and the provisions cited in a caveat are conditions;
- **TrialGPT** (clinical): patient notes from the SIGIR 2016 collection paired with trials whose every eligibility criterion physicians labelled for that patient; criteria met are answer elements and criteria the note leaves open are conditions;
- **doc2dial** (United States public services): agency pages whose spans are labelled as the solution an agent gives or the precondition it depends on.

On each collection the chunking, retrieval and evidence-reduction measurements are repeated with the same code, retriever, operators and thresholds, and both local generators answer a seeded sample with the gold chunks under the frozen prompt. With 150-word chunks the gold of 26.4% to 84.8% of conditional questions no longer fits in one chunk. As on ConditionalQA, HousingQA and doc2dial retrieve condition chunks about as often as answer chunks and condition-only chunks less often, and there the operators remove condition and answer chunks at similar rates (reranking to 3: 45.8% against 43.9% in HousingQA, 17.8% against 18.2% in doc2dial). In TrialGPT, whose queries are patient notes, the top 8 seldom reach the gold trial, so its chunk types are not compared and its operator rows are marked as not estimated rather than reported from one question. The comparison across every stage is therefore made on HousingQA and doc2dial; TrialGPT contributes its chunking and gold-context generation measurements only. With the gold chunks in context the two generators state 2.4% to 19.0% of the gold conditions. Because the three annotation designs differ, the text compares the pattern across collections, not the levels, and says that doc2dial's automatically derived labels are weaker gold (Section 4.12).

**R1.3 Compare adaptive or semantic chunking, semantic-dependency chunking, and chunkers that keep rules with their exceptions, with their compute and budget costs.**

Section 3.2 adds two chunkers and Section 4.1 reports them beside the section-aware chunks and the fixed sizes (70, 100 and 300 words):

- a **rule–exception** chunker, which keeps a heading with what follows, a list with its lead-in sentence, and every element that opens with a condition cue (if, unless, only, except, provided, but, however) with the element before it;
- a **semantic** chunker, which also breaks where the Contriever similarity of consecutive elements falls, size-matched to the baseline.

Rule–exception chunks split the gold of 67.7% of conditional questions and semantic chunks 70.0%, against 72.1% for the baseline; condition-only chunks fall from 38.7% to 33.1% and 37.4%. At equal context words, from 5 to 24 chunks, every chunker stays within −1.0 to +3.8 points of the condition coverage of fixed chunks (Figure 2b), because the units they keep whole are longer and fewer of them fit. A chunking pass over the corpus takes 0.14 to 0.27 seconds. End to end, with both local generators on the evaluation set, rule–exception chunks change F1 with conditions on conditional questions against fixed chunks by −1.2 points (Qwen2.5-7B) and +1.3 points (Llama-3.1-8B) with the top 8, and by +0.1 points and −1.3 points with the gold chunks.

**R1.4 The evidence-reduction operators are partial or simplified; validate the implementations and limit the claims.**

Section 4.3 now validates each implementation where its published job can be checked:

- **Reranker:** it keeps 81.0% of the retrieved gold chunks of conditional questions, against 70.1% for the retriever's own top 3, and on RAMDocs ranks correct documents above noise in 84.1% of pairs.
- **Relevance grading:** it keeps 64.9% and 68.2% of correct RAMDocs documents and only 10.7% and 14.0% of noise.
- **Contradiction filter:** rerun with four NLI backbones, each 87.1% to 90.0% accurate on 2,000 MultiNLI pairs, in line with its model card, at thresholds from 0.3 to 0.9 (see R2.4).
- **ConflictRAG-style resolver:** rerun with entropy and equal weights and decision margins from 0 to 0.20 (see R2.5).

None of them separates misinformation from correct evidence: the reranker ranks correct documents above misinformation in only 40.5% of pairs, and the filter's model flags 32.2% of correct–misinformation pairs against 28.5% of correct–correct ones. The negative findings therefore concern what relevance and sentence-level contradiction detect, not a broken implementation. Section 3.3 explains why the resolver scores three of ConflictRAG's five credibility criteria (the other two need cross-source agreement and citation metadata that the pages lack) and that grading and listwise selection are single-call reductions; the text and Section 4.12 state that the results concern these implementations, not the published systems.

**R1.5 Generation shows a precision–recall trade-off; test structured extraction, explicit applicability checks and verification.**

Three analyses were added (Sections 4.4 and 4.6).

1. **Extract–judge–verify pipeline.** Extracted requirement lines and the answer's cited conditions are judged, one call per answer, as met, not met, open or not a condition given the scenario, and only open ones are kept. The judgement removes spurious conditions only together with true ones: for Qwen2.5-7B the share of unconditional answers naming a condition falls from 46.0% to 11.0%, but condition recall falls from 15.1% to 4.9%; for Llama-3.1-8B the share rises from 45.0% to 56.0%. Against the frozen prompt, F1 with conditions on conditional questions changes by −3.4 points, +0.9 points and −0.1 points for Qwen2.5-7B, Llama-3.1-8B and Nemotron-3-Ultra with the gold chunks, and by −3.0 points, −1.4 points and +0.2 points with the top 8.
2. **Condition precision and recall** (Section 4.6, Figure 2c): under the frozen prompt with the gold chunks, condition precision across the five generators ranges from 22.6% to 55.7%, while condition recall ranges from 18.2% to 32.1%. Figure 2c adds the precision–recall trade-off of the other prompting strategies on the hosted subsample.
3. **Root causes of spurious conditions**, with a post-hoc consistency rule (see R2.7).

Together with the condition-verification pass and the five condition-aware prompts (Table 4), these show the same trade-off: steps that recover more conditions also attach conditions to unconditional answers, because the generators cannot reliably tell a requirement the scenario leaves open from one it settles. The Implications subsection (Section 4.11, item iii) recommends separating extraction from the applicability judgement and testing the judgement itself.

**R1.6 Statistical comparability across quantisation, providers and models; distinguish confirmatory from exploratory analyses.**

- **Quantisation:** both local generators were rerun at 8-bit on the hosted subsample (Section 4.8). With the gold chunks Qwen2.5-7B states 20.8% of the gold conditions at 8-bit against 21.6% at 4-bit, and Llama-3.1-8B 11.2% against 18.1%; the gap between the gold chunks and the top 8 is +8.5 points and +1.8 points at 8-bit (+4.7 points and +7.2 points at 4-bit). Precision thus moves the levels, for Llama-3.1-8B substantially, but not the direction: at both precisions both generators state a minority of the gold conditions and score higher with the gold chunks than with the top 8.
- **Size and precision within one family:** Qwen2.5 at 3B, 7B and 14B parameters, served alike, states 3.0%, 21.6% and 22.7% of the gold conditions, and the 3B model at 4-, 8- and 16-bit precision 3.0%, 5.5% and 5.5%.
- **Providers and repeated runs:** asked again on NVIDIA, 67.2% of the questions Groq answered for gpt-oss-20b received the same answers, and F1 with conditions differed by −2.7 points (95% CI −7.7 to +1.7; p = 0.252); with the response cache disabled, Nemotron-3-Ultra repeated its answers and conditions exactly for 86.0% of 100 questions, and F1 with conditions differed by −0.6 points. NVIDIA withdrew gpt-oss-20b and Gemma-4-31B from its API during the revision period, so their last control ran on Groq (gpt-oss-20b) and on Google's Gemini API (Gemma-4-31B), which serve the same open weights. Their top-8 cells were asked again there: 66.7% of gpt-oss-20b's and 88.7% of Gemma-4-31B's answers matched NVIDIA's, with F1 with conditions differing by −0.3 points and −0.6 points. This control therefore compares two providers serving the same weights, and completion for these two generators is tested against the top 8 from the same provider (Table 9).
- **Confounds:** the text states that family, size, quantisation, serving, reasoning and output budget vary together across the five generators, so their differences are not read as a controlled comparison of scale; the within-family Qwen2.5 ladder is the evidence on size.
- **Confirmatory versus exploratory:** Section 3.7 has an explicit evidential-status paragraph. C1–C8 are the pre-specified confirmatory comparisons, with the clean threshold protocol primary for C7 and C8 and the pre-registered analysis beside it; everything else is exploratory, reported with unadjusted intervals, and listed as a documented deviation. Table 2 marks every exploratory system.

**R1.7 Completion: the scorer's AUC limits the conclusion, and the oracle shows an interaction with generation; do not generalise the negative result.**

Section 4.7 now states the interaction explicitly. An oracle that adds exactly the missed condition chunks raises condition coverage from 72.7% to 89.1%, yet condition recall rises only from 13.0% to 18.8% for Qwen2.5-7B and from 7.1% to 11.2% for Llama-3.1-8B, and not at all for Nemotron-3-Ultra and Gemma-4-31B: completion's ceiling is set by generation. The section also explains why the scorer is weak (see R2.12). Under the clean protocol, which is now primary, completion changes F1 with conditions against the top 8 by −0.7 points and +1.6 points for the local generators and by +0.9 points (95% CI −3.4 to +5.0; p = 0.682), −3.5 points (95% CI −6.9 to −1.3; p = 0.006) and −0.3 points (95% CI −3.0 to +1.4; p = 0.781) for the hosted ones; for Gemma-4-31B completion lowers the score, with an unadjusted interval that excludes zero. The negative result is worded throughout as specific to this scorer, these generators and this corpus, not as evidence against qualifier-aware retrieval in general, and scenario-conditioned, multi-chunk scoring and listwise selection are named as promising directions for further study.

**R1.8 The transfer corpus is small and author-labelled; use independent annotation with agreement statistics.**

The author-labelled transfer set has been removed. The scorer's transfer is now measured on four public collections whose labels were produced by their own annotators, independently of this study; nothing was annotated anew, and every pair is built from the published labels by a fixed, documented rule (Section 4.7 and the new Table 8; sources, licences and pinned versions in the data statement). The collections cover different domains and kinds of qualification: defeasible commonsense inference, government benefit rules, argumentation and web search results.

| Collection | Qualifying vs other candidate | Pairs (qualifying) | Labels and published agreement | Trained scorer AUC [95% CI] | Untrained reranker AUC [95% CI] |
|---|---|---|---|---|---|
| Defeasible NLI | update that weakens vs strengthens an inference | 15,398 (7,525) | crowd writers, three validators per update; Krippendorff's α 0.62–0.69 | 0.48 [0.47, 0.49] | 0.44 [0.43, 0.45] |
| ShARC | rule unit a follow-up question asks about vs other units | 800 (421) | crowd workers, three per rule text; Fleiss' κ 0.71 | 0.39 [0.35, 0.43] | 0.56 [0.52, 0.60] |
| Argumentative microtexts | undercut vs support, example or rebuttal | 464 (64) | experts; Fleiss' κ 0.83 for three experts on a sample | 0.24 [0.19, 0.30] | 0.57 [0.49, 0.65] |
| CONFLICTS | complementary results vs no conflict, opposing views, outdated or misinformation | 6,798 (1,720) | two linguists, reconciled, third-expert review; no statistic published | 0.42 [0.40, 0.43] | 0.49 [0.47, 0.50] |

The trained scorer ranks qualifying passages below the others on all four collections, and every 95% interval lies wholly below chance; the untrained reranker scores 0.44 to 0.57. The agreement figures are those the datasets' authors published: ShARC's refers to the construction of its dialogues, the microtexts' to three experts on a sample before one expert annotated the rest, and CONFLICTS describes a reconciliation and review procedure without a statistic. These collections test whether the scorer recognises qualification outside gov.uk guidance. The human validation added for R1.9 is a separate experiment, on the metric, and is not offered as agreement evidence for them. The transfer result is consistent with the in-domain analysis, which finds that the scorer rewards similarity to the answer rather than qualification of it; the negative completion result is therefore stated for this scorer, not for completion in general.

**R1.9 Exact element matching may understate performance; add a human-validated assessment of semantic equivalence and an error-type analysis.**

A human validation was added (Section 3.7, Section 4.6):

- **Sample:** 151 pairs, each a missed gold condition and the closest condition the same generator stated for that question, drawn from the gold-context outputs of all five generators and stratified by the automatic proxies' scores.
- **Annotation:** three annotators from the study's field, none of them an author or otherwise involved in the study, labelled every pair independently, blind to generator and stratum, following a written guide: the same requirement; the same requirement with narrower or broader scope; a different requirement; not a requirement.
- **Agreement:** all three gave the same label to 66.9% of the pairs (Fleiss' κ 0.57, moderate; Cohen's κ between any two 0.55 to 0.59), and agreed more on the decision that matters, same requirement or not (κ 0.63).
- **Effect on the metric:** pairs a majority judged the same requirement, re-weighted to each generator's missed conditions, add an estimated 0.3 points of condition recall at most, and 1.3 if one annotator's judgement suffices; exact binomial limits per stratum give 95% upper bounds of 2.7 and 4.3 points.
- **Error types:** of the labels all three gave alike, 73.3% were a different requirement, 13.9% not a requirement, 8.9% the same requirement with different scope and 4.0% the same requirement. For 68.2% of the missed gold conditions the generator stated no other condition at all.
- **Proxies:** the mutual-entailment proxy has precision 50.0% and recall 80.0% against the majority label.

On this sample, exact matching thus understates condition recall by an estimated 1.3 points under the most lenient rule, and by under 4.3 at 95% confidence: the missed conditions are mostly omitted, not paraphrased. Section 4.6 adds the error-type breakdown of the generation loss (Table 7: conditions stated, cited only as evidence, or not cited).

**R1.10 Give practical recommendations for deployment.**

A new subsection, Implications for pipeline design (Section 4.11), gives five recommendations, each bounded by the evidence:

1. Chunk by structure, but compare chunkers at equal size.
2. Test evidence reducers on conditional data, and do not let contradiction between passages of one authoritative source trigger removal (an exception contradicts its rule in up to 11.3% of condition–answer pairs).
3. Separate extraction from the applicability judgement, and test the judgement.
4. Do not rely on a structural flag for missing caveats: flagging an answer when the chunk after the top-ranked one is missing catches 65.5% of contexts that lack a condition chunk but fires on 44.2% of unconditional questions.
5. Report F1 with conditions separately for conditional and unconditional questions, with condition precision and recall.

**R1.11 Reproducibility: document settings, and make the clean threshold protocol the primary analysis.**

A new reproducibility table (Table 3) lists model identifiers and digests, providers, quantisation, context and output budgets, prompt and demonstration sets, chunking and retrieval parameters (including the fusion constant), operator checkpoints, revisions and thresholds, and the completion folds and threshold protocols. The clean threshold protocol is the primary completion analysis in the text, in Table 6 and in the evidential-status paragraph; the pre-registered protocol is reported beside it for transparency. All code, prompts, model outputs and the scripts that produce every number are public.

**R1.12 Presentation: make the denominators explicit, and avoid a causal decomposition.**

Figure 1 now gives each stage's headline measurement with its denominator. Section 3.1 states that each share has its own denominator, that the shares rank the measured deficits but are not additive, and that in multi-answer questions a lost chunk can affect several answers at once (see R2.1). It defines attribution as stage-wise diagnosis through controlled comparisons, not a causal decomposition, and Section 4.5 says that the contrasts are not shares of one gap. The conclusion uses the same wording.

---

## Reviewer 2

**R2.1 Stage shares are not additive, especially in multi-answer questions.**

Agreed, and Section 3.1 now says so. Section 4.5 adds a stratified analysis of single- and multi-answer conditional questions. The cost of losing condition-only chunks (C2) is concentrated in single-answer questions (+7.3 and +7.7 points, against +2.6 and +3.3 with several answers), whose gold more often has a condition-only chunk (42.9% against 34.2%). With several answers, a lost chunk may affect one answer while another still scores. The shares are presented only as a ranking of measured deficits.

**R2.2 Justify 150-word element packing over structure-aware chunking.**

Section 3.2 now explains the choice: greedy packing to a word budget is the simplest chunker that needs no knowledge of the corpus, and because elements are never cut, separation and condition-only chunks follow exactly from the annotation. Its sensitivity is reported at 70, 100 and 300 words and against three structure-aware chunkers (section-aware, rule–exception and semantic; see R1.3). Section-aware chunks split 68.5% of conditional questions and rule–exception chunks 67.7%, against 72.1% for the baseline, and no chunker raises condition coverage by more than +3.8 points at equal words, so the baseline's choice does not drive the conclusions. The same pattern is measured on three further collections (see R1.2).

**R2.3 Justify the top-8 word budget; consider fixed unit counts and token-matched budgets.**

Section 3.2 gives the rationale: the top 8 (about 1084 words) leaves room for the instructions, four demonstrations and the output in the local models' 8,192-token window, and holding designs to the same words per question prevents a design from gaining coverage merely by passing more text. Section 4.2 and Figure 2b now relax that constraint: sentence windows and parent–child sections are passed as fixed numbers of whole units with no word limit, and the top-k curve is extended to k = 24. At equal words these designs lie within −3.3 to +2.9 points of the top-k curve, and at equal tokens within −3.7 to +2.5, so the budget was not what held them back.

**R2.4 Report NLI threshold and backbone sensitivity.**

Section 4.3 reports the filter with four NLI cross-encoders (the study's DeBERTa-v3-base, DeBERTa-v3-large, RoBERTa-base and a DeBERTa-v3-large trained on MultiNLI, FEVER, ANLI, LingNLI and WANLI; 87.1% to 90.0% accurate on MultiNLI) at thresholds of 0.3, 0.5, 0.7 and 0.9. Gold condition–answer pairs are judged contradictory in 6.3% to 11.3% of cases at 0.3 and 0.0% to 6.9% at 0.9. Across the sixteen settings the filter removes 0.3% to 13.8% of condition chunks and 0.3% to 13.4% of answer chunks, never more than 1.6 points apart: a stricter threshold or a different backbone removes fewer chunks of both kinds, never fewer conditions alone. The conclusion that the filter does not distinguish conditions therefore holds across thresholds and backbones.

**R2.5 Justify Entropy-TOPSIS and explain how the CRAG and Astute RAG simplifications limit validity.**

Section 4.3 reports the sensitivity analysis. Between two passages of gov.uk guidance, specificity is the only criterion that differs, so the TOPSIS closeness of the two candidates is always 1 and 0. As a result every weighting (entropy or equal) and every decision margin from 0 to 0.20 gives identical decisions; raising the contradiction threshold to 0.9 lowers condition-chunk removal only from 17.4% to 14.4% (answer chunks: 16.8% to 13.6%); and without specificity the resolver removes nothing. On this corpus the resolver therefore reduces in effect to keeping the more specific passage. Section 3.3 states that relevance grading (after CRAG) and listwise selection (after Astute RAG) keep the published decision but replace the multi-step procedure by one call, and that the results concern these implementations, not the published systems (also Section 4.12).

**R2.6 Report variance across demonstration sets.**

Two further demonstration sets were drawn from the tuning pages with fixed seeds, in the same four slots, and the frozen prompt was run with each on the hosted subsample with the gold chunks (Section 4.4, Table 4). Across the three sets condition recall ranges from 21.6% to 30.1% for Qwen2.5-7B (SD 4.6), 18.1% to 27.4% for Llama-3.1-8B (SD 4.7) and 32.1% to 39.5% for Nemotron-3-Ultra (SD 3.8); under direct extraction it ranges from 15.1% to 21.9% and 27.7% to 28.5%. Unconditional F1 with conditions varies more (12.9 to 30.7 for Qwen2.5-7B). The text therefore presents the scores as estimates for these prompts, not upper bounds.

**R2.7 Analyse the root causes of spurious conditions, and why the verification pass over-generates.**

Section 4.6 now classifies every stated condition that is not gold. Between 25.8% and 58.0% on conditional questions, and between 27.6% and 75.4% on unconditional ones, are lines that state the answer itself; most of the rest are other requirement-like lines on the page. The generators thus confuse the evidence that an answer holds with a requirement that must also hold. A post-hoc rule that drops any condition also cited as evidence changes unconditional F1 with conditions by +1.2 to +15.8 points and conditional F1 with conditions by −1.4 to −8.5 points, because the same double citation also hits true conditions. The verification pass over-generates for the same reason: with the gold chunks it raises Qwen2.5-7B's condition recall from 21.0% to 44.0%, but attaches a condition to 77.8% of unconditional answers (from 39.0%).

**R2.8 F1 with conditions can distort comparisons; report condition precision and recall.**

Section 3.7 defines condition precision and recall beside the official metric, and Section 4.6 and Figure 2c report them for every generator and prompt. The text shows how the metric's zero score for any condition on an unconditional question lets precision dominate the overall score: Qwen2.5-7B and Llama-3.1-8B have similar recall (21.0% and 18.2%), yet their unconditional F1 with conditions differs by more than twenty points. Throughout, results are read on conditional and unconditional questions separately, which Section 4.11 recommends as a reporting practice.

**R2.9 Human annotation of false negatives.**

See R1.9: a stratified sample of 151 pairs was labelled independently by three annotators who are not authors, with Fleiss' κ 0.57 (0.63 for same requirement or not), and the human-credited matches, re-weighted to each generator's missed conditions, add an estimated 1.3 points of condition recall at most under the most lenient rule (95% upper bound 4.3).

**R2.10 Separate quantisation from model family, and report provider variance.**

Two controls now vary one factor at a time (Section 4.8): the 8-bit runs vary quantisation within each local model, holding family, size and prompt fixed, and the Qwen2.5 ladder varies size (3B, 7B, 14B) and precision (4-, 8- and 16-bit) within one family served alike (values under R1.6). Provider variance is reported by the Groq–NVIDIA repeat for gpt-oss-20b (same answers for 67.2% of questions), the repeats of gpt-oss-20b's and Gemma-4-31B's top 8 on Groq and the Gemini API (same answers for 66.7% and 88.7%) and a repeat of Nemotron-3-Ultra with the cache disabled (answers and conditions identical for 86.0%). The text states that across the five generators family, size and serving remain confounded.

**R2.11 Report power and the minimum detectable effect for the hosted subsample.**

Section 3.7 defines the minimum detectable paired difference at 80% power and a two-sided 5% level from page-clustered standard errors, and Section 4.8 reports it for the hosted subsample; the full evaluation set is shown here for comparison:

| Comparison | Hosted subsample | Full evaluation set |
|---|---|---|
| Gold chunks against the top 8 | 6.0–6.9 points | 2.8–3.3 points |
| C2 | 10.1–10.4 points | 4.3–4.7 points |

The text states that the hosted comparisons test direction only; smaller effects on the subsample are therefore not read as evidence of no effect.

**R2.12 Explain why the pairwise scorer underperforms the untrained reranker; consider scenario-conditioned and multi-chunk scoring.**

Section 4.7 now tests the explanations directly, by scoring the candidates of the 160 conditional evaluation questions that have a condition chunk among them with the untrained reranker under different inputs:

1. Positives are rare among the candidates (201 against 17,674), which may make qualification hard to learn; this role is not isolated.
2. Condition chunks share page, topic and vocabulary with the anchor: adding the anchor to the question and scenario lowers the AUC from 0.78 to 0.63, because the comparison then rewards similarity to the answer rather than qualification of it.
3. Multi-chunk input helps: reading each candidate with its neighbouring chunks ranks best within a question, placing 61.7% of condition chunks among the 3 highest-scored candidates, against 47.8% for the trained scorer.

Of the exploratory policies, only listwise selection, in which the reader judges all candidates together, gains for both generators, distinguishably from zero only for Llama-3.1-8B. The section points to scenario-conditioned, multi-chunk scoring as the more promising design.

---

## Minor comments

1. **Title of 8–10 words.** The title is now *Conditional-Answer Fidelity in Retrieval-Augmented Generation: A Stage-Wise Study* (eight words, hyphenated compounds counted as one).
2. **Replace outdated references.** The three pre-2020 references were replaced: BM25 is now cited to Lin, Nogueira and Yates (2022), which gives the Okapi BM25 formula the implementation uses; reciprocal rank fusion is defined by its formula in Section 3.2; and Holm's step-down procedure is cited to Menyhart, Weltz and Győrffy (2021, PLOS ONE). Every reference is dated 2020 or later and was checked against its publisher or arXiv record. Citations are numbered in order of first appearance, as in the journal's template, and each entry follows the Chicago format the template asks for, with full given names.
3. **Conclusion as a single paragraph.** Done. The limitations, formerly part of the conclusion, are now Section 4.12.
4. **Concise figure captions.** The figure captions are now single short phrases (Figure 1: *Stage-wise condition loss and measurement denominators*; Figure 2: *Retrieval recall (a), context coverage (b) and generation precision–recall (c)*; Figure 3: *Evidence reduction on ConditionalQA (left) and RAMDocs (right)*), and the table captions were shortened to one or two sentences; sample sizes, legends and definitions moved into the text.
5. **Avoid personal pronouns.** All first-person pronouns were removed from the manuscript, and an automated check now rejects them.

We thank the reviewers again for comments that substantially improved the study.

Sincerely,

The authors
