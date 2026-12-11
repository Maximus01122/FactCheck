# Planned Methodology & Experimental Setup

**Evidence-conditioned trust over verifier signals** — SFT and DPO for an LLM judge that uses heterogeneous verifier scores as *fallible* evidence, with the **source text as the authority**.

This document is the working plan for Thesis **Chapter 3 (Methodology)** and **Chapter 4 (Experimental Setup)**. It reflects the current dataset and RQ design (VitaminC, WiCE, RAGTruth, SciFact; optional HaluEval samples). It does **not** use HoVer, LLM-AggreFact, or FEVER as benchmarks.

**Status:** planning / pre-implementation checklist. Implementation details that still depend on frozen split manifests are marked *TBD*.

---

## End-to-end architecture

Evidence and gold labels come from fixed benchmarks. A **verifier panel** scores each `(claim, evidence)` pair once; results are stored and reused. The **LLM judge** is evaluated and trained under prompt-only (RQ1), SFT (RQ2), and DPO (RQ3) conditions. RQ4 adds **corrupted signals**, **conflicts**, and **held-out datasets** without changing evidence or gold.

```mermaid
flowchart TB
  subgraph part1 [Part I: Verifier-augmented dataset]
    DS[(Benchmarks:\nVitaminC, WiCE,\nRAGTruth, SciFact)]
    DS --> PAIR[Normalize to claim c +\nevidence text E +\ngold label y]
    PAIR --> VP[Verifier panel:\n7 scorers]
    VP --> CACHE[(Frozen verifier\nfeatures + manifest)]
    CACHE --> AUG[Optional curriculum variants:\nclean / noisy / missing /\nconflicting / misleading]
  end

  subgraph part2 [Part II: LLM judge]
    CACHE --> JIN[Judge input:\nE, c, scores S,\noptional semantics]
    JIN --> RQ1[RQ1: Prompt only\nM0 to M2]
    JIN --> RQ2[RQ2: SFT\nM3 to M5]
    RQ2 --> RQ3[RQ3: DPO\nM6]
    RQ3 --> JOUT[Structured output:\nper-signal assessment,\nverdict, confidence]
  end

  subgraph eval [Evaluation]
    JOUT --> ID[in-domain test bundle]
    JOUT --> OOD[out-of-domain tests]
    JOUT --> CAUS[causal score interventions]
    JOUT --> FUSE[classical fusion baselines]
  end
```

**Design choice:** This is an **oracle-evidence** claim-verification setting. There is **no retrieval subsystem** in scope; \(E\) is the annotator-provided passage(s), not a live retriever output.

#### Architecture sources (what each block is grounded in)

| Block in diagram | Role | Primary sources |
|------------------|------|-----------------|
| **Benchmarks → normalize \((c,E,y)\)** | Oracle claim–evidence pairs; split discipline | Dataset papers (§4.1); adapter rules aligned with [VitaminC](https://aclanthology.org/2021.naacl-main.52/) pair format; per-corpus binarization where a benchmark is natively binary (e.g. WiCE) |
| **Verifier panel (7 scorers)** | Fixed, heterogeneous signals \(S\) | Selection rationale: [project README](../README.md) (literature table); implementations: [§3.1 verifier table](#verifier-panel-fixed-for-all-rqs) below |
| **Frozen features + manifest** | Reproducibility; same \(S\) for RQ1–RQ4 | Eval runs: `manifest.json`, feature cache ([README](../README.md)); model pins: [configs/models.lock.json](../configs/models.lock.json) |
| **Reliability curriculum** | Perturb \(S\) only; fixed \((E,c,y)\) | Thesis proposal *Learning Evidence-Conditioned Trust over Verifier Signals* (Part I / reliability curriculum); local copy: [Project_4 PDF](../../../../Documents/ChatGPT/Masterarbeit/Project_4_Evidence_Conditioned_Trust_SFT_DPO_UPDATED.pdf) |
| **LLM judge (M0–M6)** | Evidence-conditioned verdict + (later) trust fields | Judge LM: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B); prompt ladder M0–M2: [prompts/](../prompts/) + thesis proposal; structured SFT/DPO targets: thesis proposal §Stage 1–2 |
| **RQ1 prompt-only** | Signal ablation without judge training | [configs/base.yaml](../configs/base.yaml) conditions M0–M2, [docs/methodology.md](../docs/methodology.md) |
| **RQ2 SFT / RQ3 DPO** | Competence then preference alignment | SFT: standard instruction tuning; DPO: [Rafailov et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) — thesis proposal pairs (blind trust vs evidence check) |
| **Causal interventions** | Change one score; hold \(E,c,y\) | Thesis proposal §Key evaluation: causal signal intervention |
| **Fusion baselines** | Score-only vs LLM | Thesis proposal §Experimental ladder (logistic, CatBoost, MLP, gating) |
| **Conflict analysis (diagnostics)** | Natural verifier disagreement | [configs/base.yaml](../configs/base.yaml) `conflict_analysis`; [docs/methodology.md](../docs/methodology.md) |

```text
Part I  ──►  thesis proposal (verifier-augmented dataset, score semantics)
Part II ──►  thesis proposal (SFT → robust SFT → DPO → causal eval)
Engine  ──►  FactCheck repo (workers, locks, prompts, metrics)
```

---

## Chapter 3: Methodology

Organized to mirror RQ1 → RQ3. Section numbers below map to both the generic thesis outline and the RQ-centric outline.

### 3.1 Problem formulation & verifier signals (RQ1)

#### Task inputs and outputs

For each instance \(i\):

| Symbol | Meaning |
|--------|---------|
| \(c_i\) | **Claim** (or text to verify): a sentence, answer, summary span, or full model response depending on the benchmark adapter. |
| \(E_i\) | **Evidence**: the supplied grounding text (Wikipedia sentence, cited web sentences, RAG context, scientific abstract, etc.). Multiple evidence blocks are concatenated with documented separators; no gold is shown to verifiers or the judge. |
| \(y_i\) | **Gold verdict** (dataset-native, then mapped for analysis). |
| \(S_i\) | **Verifier signals**: frozen outputs \(\{s_{i,1},\ldots,s_{i,7}\}\) with status (`ok` / `missing` / `error`), raw score, native label where applicable, and provenance. |

**Primary judge target (VitaminC-style evaluation):**

- Labels: `SUPPORTS` | `REFUTES` | `NOT ENOUGH INFO`
- Required JSON fields (judge schema): `label`, `explanation`, `evidence_ids` (subset of configured source ids, e.g. `["source"]`).

**SFT/DPO extended target (structured trust, RQ2+):** concise fields such as per-verifier trust / evidence-consistency, final `verdict`, `confidence`, and optional `evidence_span` — *no* unrestricted chain-of-thought; reasoning is auditable and short (per thesis proposal).

**Binary auxiliary layer** (for some benchmarks and verifier diagnostics): supported vs not supported (TRUE-style), applied only at **evaluation** time with a documented rule; three-way gold is retained where available.

#### Verifier panel (fixed for all RQs)

| Verifier | Role | Notes | Architecture / training sources |
|----------|------|--------|--------------------------------|
| MiniCheck (Bespoke-7B) | Generative document–claim support | Sentence-level aggregation per [project adapter](../README.md#verifier-und-signale) | [Tang et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/); [Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B) (ANLI + synthetic C2D/D2C); [Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck) |
| Lynx-8B | Faithfulness PASS/FAIL | Fixed question per [configs/base.yaml](../configs/base.yaml); not dataset-native questions | [Quinn et al., Lynx, arXiv:2407.08488](https://arxiv.org/html/2407.08488); [HF model card](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct) (FT on RAGTruth/DROP/CovidQA/PubMedQA train samples) |
| QAFactEval | QA + LERC pipeline | Legacy stack; regression score, prompt-normalized for judge | [Fabbri et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.187/); [salesforce/QAFactEval](https://github.com/salesforce/QAFactEval); LERC: [Chen et al., MOCHA, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.595/) |
| RefChecker | Triplet extraction + NLI | Mistral extractor + RoBERTa-NLI checker | [Hu et al., EMNLP 2024 (Knowledge-Centric)](https://aclanthology.org/2024.emnlp-main.395/); [amazon-science/RefChecker](https://github.com/amazon-science/RefChecker); NLI checkpoint: [ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli](https://huggingface.co/ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli) |
| AlignScore | NLI-style alignment score | Paper chunking / `scoring: paper` in config | [Zha et al., ACL 2023](https://aclanthology.org/2023.acl-long.634/); [yuh-zha/AlignScore](https://github.com/yuh-zha/AlignScore) (training mix includes VitaminC train — overlap note in §4.1) |
| Entities | spaCy entity presence | Project heuristic, not exact [Nan et al., EACL 2021](https://aclanthology.org/2021.eacl-main.235/) replication | [en_core_web_lg](https://spacy.io/models/en#en_core_web_lg) (OntoNotes-based NER) |
| Similarity | MiniLM cosine | Helper signal; windowing in [src/factcheck/verifiers/hf.py](../src/factcheck/verifiers/hf.py) | [Reimers & Gurevych, EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1410/); [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

Scores are **raw in storage**; judge prompts may apply fixed normalizations (e.g. QAFactEval clip) declared in config, not fit on test.

#### Prompt ladder (RQ1 / baselines for later RQs)

| ID | Condition | What the judge sees |
|----|-----------|---------------------|
| **M0** | Evidence + claim only | \(E, c\) |
| **M1** | + raw verifier scores | \(E, c, S\) |
| **M2** | + score semantics & limitations | \(E, c, S\) + description per signal |
| **M3** | SFT control | \(E, c\) only (trained judge) |
| **M4** | Verifier-augmented SFT | \(E, c, S\) (+ semantics as in training recipe) |
| **M5** | Robust SFT | M4 on **reliability curriculum** (noisy / missing / conflicting / misleading signals) |
| **M6** | DPO on top of M5 | Same inputs; preference loss on chosen vs rejected structured completions |

**RQ1 rule:** M0–M2 use the **base** (prompt-only) judge checkpoint — **no** judge SFT. Same frozen \(S\) as later stages.

#### Signal formatting

- Judge receives **final numeric/token scores and short `scale` strings** only (no verifier rationales, triplets, or gold).
- Missing verifier output → `null` in JSON, never imputed as 0.
- Technical verifier failure → documented `error` / `missing`; excluded from “all-seven” analyses separately.

---

### 3.2 Claim decomposition & preprocessing

| Benchmark | Decomposition |
|-----------|----------------|
| **WiCE** | Prefer **subclaim** split for training volume; report **claim-level** metrics on held-out claim split where defined. |
| **VitaminC** | One claim per row; respect **`case_id`** contrast groups when splitting. |
| **RAGTruth** | Full **response** as \(c\); span labels used only for **gold construction**, not fed to models. |
| **SciFact** | One claim vs **oracle abstract** (rationales optional for analysis). |
| **HaluEval samples** *(optional)* | One row per sampled QA/summary; no decomposition. |

**Preprocessor outputs:** `benchmark.jsonl` rows: `example_id`, `dataset`, `split`, `claim`, `evidence`, `gold_label`, `metadata` (ids, hop counts, quality flags). Length audit (especially Lynx 7 400 input tokens) before full verifier runs.

---

### 3.3 Evidence retrieval

**Not applicable** to the planned experiments.

All benchmarks use **given evidence** (oracle document setting). HoVer-style oracle documents and FEVER-style retrieval are explicitly out of scope.

**Implication for Chapter 3:** Do not report Recall@k / MRR for the main RQs. If a reviewer asks, state that RQ1–RQ4 isolate **verification and trust given \(E\)**, not retrieval quality.

---

### 3.4 LLM verification & reasoning module

#### Judge model

- Primary: **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (checkpoint/revision pinned in `manifest.json`; config: [configs/base.yaml](../configs/base.yaml) `judge`).
- Deterministic decoding for evaluation unless a sensitivity appendix is requested (*TBD* temperature ablation).
- Task formulation (3-class JSON verdict): aligned with [VitaminC](https://aclanthology.org/2021.naacl-main.52/) and project schema [prompts/judge.schema.json](../prompts/judge.schema.json).

#### RQ1 — prompting only

- System templates: `prompts/m0.txt` (M0), `prompts/m1.txt` (M1), `prompts/m2.txt` (M2); optional `prompts/m2_error.txt` for error-profile ablations.
- Strict JSON; no repair pass (invalid JSON = format error).

#### RQ2 — SFT

- **Data:** train portions of VitaminC (`real`), RAGTruth (QA+Summary, `quality=good`), WiCE (subclaim train), SciFact train; optional HaluEval train slice.
- **Objective:** teach task, JSON schema, score semantics, structured per-verifier fields.
- **Setup:** *TBD* — LoRA/QLoRA vs full fine-tune on cluster; loss masking on assistant turn only.
- **Controls:** M3 (no signals) vs M4 (with signals) on **identical** train examples.

#### RQ3 — DPO

- **Preferences** on **same** \((E, c, S)\) as M5:
  - **Chosen:** evidence-checked trust (reject misleading high scores; use helpful signals when evidence is ambiguous).
  - **Rejected:** blind score following, ignore-all signals, or score-parroting rationales.
- Pairs built from (1) template-based contrast completions on curated train ids, (2) corruption curriculum instantiations.
- **Objective:** standard DPO (or variant *TBD*) on structured completions; base init = M5 checkpoint.

#### Multi-step agents

Not planned. Single-shot structured generation only.

---

### 3.5 Post-processing & calibration

1. **Parse** model output JSON; compute `json_valid_rate`, `schema_valid_rate`.
2. **Map** `label` to gold enum; invalid or missing label → counted in metrics per project rules (coverage, accuracy on valid only reported separately).
3. **Verifier trust fields** (SFT/DPO): evaluated for consistency with causal interventions (RQ4), not used to override gold automatically.
4. **Calibration:** ECE, Brier, NLL on **valid** verdicts; temperature scaling *optional appendix*.
5. **No** post-hoc threshold tuning on the **final** test bundle.

---

### 3.6 Supervised fine-tuning — detail (RQ2 cross-ref)

See §3.4 and dataset table in Chapter 4. **Critical:** frozen **test bundle** never appears in SFT or DPO.

---

### 3.7 Preference alignment — detail (RQ3 cross-ref)

See §3.4 and **reliability curriculum** (Part I):

| Stage | Perturbation | Gold \(y\) and \((E,c)\) |
|-------|--------------|--------------------------|
| Clean | None | Fixed |
| Value noise | Scores jittered | Fixed |
| Conflict | Experts disagree | Fixed |
| Missing | Drop one or more verifiers | Fixed |
| Misleading | Flip strong score vs evidence | Fixed |
| Wrong consensus | Correlated experts jointly wrong | Fixed |

---

## Chapter 4: Experimental setup

### 4.0 RQ-to-experiment matrix

| RQ | Focus | Comparison / setup | Primary metrics |
|----|--------|-------------------|-----------------|
| **RQ1** | Signal augmentation | M0 vs M1 vs M2 on **frozen test bundle** | Verdict Macro-F1 / balanced accuracy; calibration (ECE, Brier); coverage; signal ablation gain |
| **RQ2** | SFT competence | M1/M2 vs M3 vs M4 vs M5 (same tests) | Schema compliance; verdict F1; alignment of stated trust with score semantics |
| **RQ3** | DPO trust behavior | M5 vs M6 | Preference criteria: blind-trust rate, ignore-all rate, selective accuracy, overstated confidence |
| **RQ4** | Robustness & causality | Stress on **M6** (and M5 ablation): corrupted \(S\), missing experts, cross-dataset **OOD** | \(\Delta\) F1 under corruption; counterfactual flip rate when one score changes; OOD drop vs in-domain |

---

### 4.1 Datasets

#### Inventory

| Dataset | Adapter (oracle) | Official splits used | Role |
|---------|------------------|----------------------|------|
| **VitaminC** | `claim` + `evidence`; `real` only | train / dev / test | In-domain anchor; large SFT pool; AlignScore **training overlap** on train → report test separately |
| **WiCE** | `claim` + joined `evidence[]` | train / dev / test (subclaim) | **Verifier-OOD** + judge OOD test |
| **RAGTruth** | `response` + serialized `source_info`; QA+Summary; `quality=good` | train / test (`split` field) | RAG domain; Lynx **trained on RAGTruth-train** → primary eval on **test** |
| **SciFact** | claim + oracle abstract from corpus | train / dev (dev = **locked thesis test**); public test **unlabeled** → not used | Scientific OOD; Lynx **PubMedQA domain** overlap |
| **HaluEval** `qa_samples` + `summarization_samples` *(optional)* | knowledge→E, answer/summary→c | custom 80/10/10 *TBD* | Synthetic robustness; AlignScore CNN/DM overlap on summaries |

#### Frozen test bundle (RQ1 / final eval)

Shared across RQs for comparable numbers:

- VitaminC **test** (`real`)
- WiCE **test**
- RAGTruth **test**
- SciFact **dev** (as SciFact holdout)

Dev from VitaminC/WiCE may be used for **development only**, not for headline test numbers, once splits are frozen.

#### Label handling

| Dataset | Native | Analysis |
|---------|--------|----------|
| VitaminC | 3-class | Primary |
| WiCE | 3-class | Map to binary for auxiliary AUROC; keep partial for RQ3 |
| RAGTruth | span → response faithful / not | Binary + span stats in appendix |
| SciFact | Support / Refute / NoInfo | 3-class or mapped binary — document in manifest |
| HaluEval | hallucination Yes/No | Binary supported |

#### Per-dataset × RQ usage

| Dataset | RQ1 | RQ2 | RQ3 | RQ4 |
|---------|-----|-----|-----|-----|
| VitaminC | Test: M0–M2 | Train: M3–M5 | Train pairs | In-domain causal + \(\Delta\) under corruption |
| WiCE | Test: M0–M2 | Train mix M4–M5 | Train: partial + conflicts | **Primary OOD** test + causal |
| RAGTruth | **Test** M0–M2 (Lynx footnote) | Train M4–M5 | Train pairs | RAG OOD + Lynx in-domain on train |
| SciFact | Dev M0–M2 | Train M4–M5 | Train (small) | Domain OOD |
| HaluEval *(opt.)* | Holdout test | Train robust | Optional pairs | Shortcut / corruption controls |

#### Verifier training overlap (reporting requirement)

Document per verifier whether each benchmark is **in-domain** or **OOD** for that scorer (see thesis notes on Lynx↔RAGTruth-train, AlignScore↔VitaminC-train, RefChecker↔FEVER-NLI). Headline **verifier-OOD** claims lean on **WiCE test** (+ SciFact).

---

### 4.2 Baselines

| Baseline | Description |
|----------|-------------|
| **M0–M2** | Prompt-only judge (RQ1) |
| **M3–M6** | SFT / robust SFT / DPO ladder |
| **Logistic regression** | Gold label ~ vector of verifier scores |
| **CatBoost / MLP** | Nonlinear score fusion |
| **Instance-dependent gate** | Learned mixture over verifiers |
| **Scores-only LLM** | Same judge LM, input = scores without \(E\) *(sanity check)* — *optional* |

**Not in scope:** end-to-end retrieval-augmented generation pipelines as a competing system.

---

### 4.3 Implementation details

| Component | Planned pinning |
|-----------|-----------------|
| Judge | `Qwen/Qwen3.5-4B` + revision in manifest |
| Verifiers | `configs/models.lock.json` + worker commits (AlignScore repo, QAFactEval Docker, MiniCheck venv, Lynx BF16) |
| Seeds | Global seed + per-dataset split seed *TBD* |
| Hardware | Uni Slurm (CPU workers + GPU judge/verifiers); optional Vast for GPU-heavy verifier backfill |
| Artifacts | SQLite per run, `manifest.json`, frozen `features_snapshot/`, verifier precompute hash |

Decoding: greedy / near-greedy for judge; verifier-specific defaults from repo configs.

---

### 4.4 Evaluation metrics

#### Verdict / judge quality

- Accuracy, macro-F1, balanced accuracy, per-class recall (especially REFUTES vs NEI false accepts)
- `json_valid_rate`, `schema_valid_rate`, coverage
- Calibration: ECE, Brier, NLL (on valid outputs)
- Paired comparisons across conditions on same `example_id` with article/group bootstrap where applicable

#### Verifier layer (diagnostics, not thesis headline)

- AUROC / availability per dataset (where binary gold exists)
- Seven-way “all verifiers attempted” cohort
- Conflict rate (e.g. MiniCheck vs AlignScore) on stored raw scores

#### Retrieval metrics

**N/A** (oracle evidence).

#### RQ4-specific

- **Helpful signal gain:** M2 vs M0 on subsets where verifiers agree with gold
- **Misleading susceptibility:** performance under score flips vs clean \(S\)
- **Counterfactual flip rate:** fraction of verdicts changing when only \(s_k\) is intervened
- **OOD drop:** test bundle vs in-domain subset

---

### 4.5 Planned ablation studies

| Ablation | Isolates |
|----------|----------|
| M0 → M1 → M2 | Value of scores vs semantics |
| M3 vs M4 | Value of signals when judge is SFT-trained |
| M4 vs M5 | Robustness curriculum |
| M5 vs M6 | DPO trust shaping |
| Leave-one-verifier-out | Dominant expert / drop-one signal |
| With vs without \(E\) in DPO rejected wins | Signal avoidance vs grounding |
| Corruption type (single vs wrong consensus) | Failure modes from proposal table |
| In-domain vs WiCE/SciFact OOD | Generalization vs memorized score rules |
| Lynx / AlignScore overlap strata | Whether gains are driven by in-domain verifiers |

**Not planned:** gold vs retrieved evidence (no retriever).

---

## Reproducibility checklist

- [ ] Publish `split_manifest.json` (example_ids per train/dev/test/bundle)
- [ ] Publish `verifier_features` SHA256 and `models.lock.json`
- [ ] Single precompute job; all RQs read same cache
- [ ] Separate git tag or manifest per thesis milestone (RQ1 complete, SFT, DPO)
- [ ] Document Lynx/RAGTruth and AlignScore/VitaminC overlap in README or limitation paragraph

---

## File layout (planned)

```text
planning/
  README.md                 # this file
  split_manifest.json       # TBD — frozen IDs
  datasets_rq_matrix.md     # TBD — optional export from chat table
configs/
  thesis_judge.yaml         # TBD — M0–M6 profiles
```

---

## References

### Thesis & project documentation

| Resource | Description |
|----------|-------------|
| [Project_4_Evidence_Conditioned_Trust_SFT_DPO_UPDATED.pdf](../../../../Documents/ChatGPT/Masterarbeit/Project_4_Evidence_Conditioned_Trust_SFT_DPO_UPDATED.pdf) | RQs, Part I/II pipeline, M0–M6 ladder, reliability curriculum, causal eval, fusion baselines |
| [planning/README.md](./README.md) | This planning doc (Ch. 3–4) |
| [README.md](../README.md) | Verifier selection, CLI, Lynx/MiniCheck adapters |
| [docs/methodology.md](../docs/methodology.md) | Metric and protocol detail |
| [docs/validation.md](../docs/validation.md) | Cluster readiness and verifier integration status |
| [configs/models.lock.json](../configs/models.lock.json) | Pinned HF revisions |
| [prompts/](../prompts/) | Judge templates (M0–M2 variants) |

### Benchmarks (evaluation corpora)

| Dataset | Citation | Code / data |
|---------|----------|-------------|
| VitaminC | [Schuster et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.52/) | [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) |
| WiCE | [Kamoi et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.470/) | [ryokamoi/wice](https://github.com/ryokamoi/wice) |
| RAGTruth | [Wu et al., ACL 2024](https://aclanthology.org/2024.acl-long.585/) | [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth) |
| SciFact | [Wadden et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.609/) | [allenai/scifact](https://github.com/allenai/scifact) |
| HaluEval *(optional)* | [Li et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.397/) | [RUCAIBox/HaluEval](https://github.com/RUCAIBox/HaluEval) |

### Verifier & signal methods

| Component | Citation | Artifact |
|-----------|----------|----------|
| MiniCheck / Bespoke-7B | [Tang et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/) | [HF](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B), [GitHub](https://github.com/Liyan06/MiniCheck) |
| Lynx | [Quinn et al., arXiv:2407.08488](https://arxiv.org/html/2407.08488) | [HF Lynx-8B](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct) |
| AlignScore | [Zha et al., ACL 2023](https://aclanthology.org/2023.acl-long.634/) | [GitHub](https://github.com/yuh-zha/AlignScore) |
| QAFactEval | [Fabbri et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.187/) | [GitHub](https://github.com/salesforce/QAFactEval) |
| LERC (inside QAFactEval) | [Chen et al., EMNLP 2020 (MOCHA)](https://aclanthology.org/2020.emnlp-main.595/) | [MOCHA](https://github.com/anthonywchen/MOCHA) |
| RefChecker | [Hu et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.395/) | [GitHub](https://github.com/amazon-science/RefChecker) |
| RefChecker NLI backbone | Nie et al. (ANLI) + FEVER-NLI composite | [ynie/roberta-large-…-nli](https://huggingface.co/ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli) |
| Entity overlap (motivation) | [Nan et al., EACL 2021](https://aclanthology.org/2021.eacl-main.235/) | Implemented as spaCy overlap heuristic in repo |
| Similarity | [Reimers & Gurevych, D19-1410](https://aclanthology.org/D19-1410/) | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

### Judge training & evaluation methods

| Topic | Citation |
|-------|----------|
| DPO | [Rafailov et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) |
| TRUE-style binary evaluation (where used) | [Honovich et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.287/) |
| VitaminC-style 3-class claim verification | [Schuster et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.52/) |
| AIS / evidence grounding framing | [Bohnet et al., TACL 2023](https://aclanthology.org/2023.cl-4.2/) |

### Judge base model

| Model | Link |
|-------|------|
| Qwen3.5-4B | [Hugging Face](https://huggingface.co/Qwen/Qwen3.5-4B) |