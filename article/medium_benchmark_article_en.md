---
id: medium_ayona_benchmark_part4_en_2026_04_07
title: "Ayona vs Milla: I Challenged a Specialized Memory Library With a 30-Year-Old Algorithm"
subtitle: "BM25 matched embeddings at 77x the speed. Here's what 500 benchmark questions taught us."
language: en
status: draft
created: 2026-04-07
updated: 2026-04-09
platform: medium
tags: [AI, LLM, retrieval, benchmark, BM25, embeddings, RAG, memory, evaluation, open-source]
meta_description: "We benchmarked our production BM25 retrieval against MemPalace's embedding-based search on 500 LongMemEval questions. BM25 matched embeddings at 77x the speed. Here's what we learned."
title_variants:
  selected: "Ayona vs Milla: I Challenged a Specialized Memory Library With a 30-Year-Old Algorithm"
  v2: "BM25 Beats Embeddings: What a 500-Question Benchmark Taught Us About Retrieval"
  v3: "We Assumed Embeddings Would Win. BM25 Had Other Plans."
  v4: "96.8% Without Embeddings: What Happens When You Actually Benchmark Your RAG Pipeline"
series: "Ayona/OpenClaw Architecture — Part 4"
---

> "The best retrieval system is the one you've actually measured." — the hard way

One morning I opened GitHub trending and saw something unusual: a repository called [MemPalace](https://github.com/milla-jovovich/mempalace), authored by **Milla Jovovich** — yes, the actress from Resident Evil — with **32.6k stars**, 4.1k forks, and a description that read:

> *"The highest-scoring AI memory system ever benchmarked. And it's free."*

The repo was real, the benchmarks were published, and the numbers were impressive: **96.6% R@5** on LongMemEval, a rigorous 500-question conversational memory benchmark. A purpose-built memory system with ChromaDB, a four-layer memory stack, and a 30x compression dialect.

Which immediately raised an uncomfortable question for me.

In Part 2 of this series, I described how we built hybrid retrieval for Ayona: BM25 + E5 embeddings, combined via Reciprocal Rank Fusion. At the time, I presented code, architecture diagrams, and real failure cases — but no formal benchmark numbers. We knew it worked well enough for our operational needs. We never asked *how well*.

Now I had a benchmark to compare against. Could our general-purpose agent pipeline compete with a celebrity-endorsed, purpose-built memory system on the same dataset?

We ran the experiment. The results surprised us.

---

## The Setup: Same Data, Same Questions, Same Metrics

A fair comparison requires identical conditions. We chose [LongMemEval](https://arxiv.org/abs/2410.10813) — a dataset of 500 questions across six categories, each with approximately 53 conversation sessions as the haystack. The task: given a question, retrieve the correct session(s) from the haystack.

**Three configurations tested:**

| System | Method | Embedding |
|--------|--------|-----------|
| **Ayona BM25** | Okapi BM25 (k1=1.5, b=0.75) | None |
| **MemPalace raw** | ChromaDB semantic search | all-MiniLM-L6-v2 |
| **MemPalace hybrid_v4** | ChromaDB + keyword overlap + temporal boosting | all-MiniLM-L6-v2 + heuristics |

The Ayona adapter builds a fresh BM25 index for each question's haystack, queries it, and evaluates whether the ground truth session appears in the top-K results. No embeddings, no GPU, no external API calls. Just tokenization and IDF scoring.

MemPalace creates a ChromaDB collection per question, embeds all sessions using all-MiniLM-L6-v2 (384-dimensional, ONNX runtime), and performs semantic similarity search. The hybrid_v4 mode adds keyword overlap boosting (30% weight), temporal date parsing (40% distance reduction on date match), and quoted phrase extraction.

Same questions. Same ground truth. Same metrics: R@1, R@5, R@10, MRR, NDCG@10.

All code is [open-source](https://github.com/szabolotnii/ayona-vs-mempalace-benchmark).

---

## The Results

| Metric | Ayona BM25 | MemPalace raw | MemPalace hybrid_v4 |
|--------|-----------|---------------|---------------------|
| **R@1** | 86.2% | 80.6% | **89.0%** |
| **R@5** | **96.8%** | 96.6% | **98.2%** |
| **R@10** | 98.2% | 98.2% | **99.8%** |
| **NDCG@10** | 89.3% | 88.9% | **93.8%** |
| **MRR** | 90.5% | — | — |
| **Latency** | **20 ms/q** | 1,540 ms/q | ~2,000 ms/q |

Read that again: BM25 with no embeddings achieves **96.8% R@5** — matching MemPalace's embedding-based search (96.6%) and trailing the full hybrid_v4 by just 1.4 percentage points. And it does so **77 times faster**.

But we didn't stop there.

### The Full Ablation: 7 Configurations

We tested every combination: BM25 alone, BM25 with temporal date parsing, BM25 with keyword overlap boosting, all-MiniLM-L6-v2 vector search alone, hybrid BM25+vector via RRF, and the full enhanced hybrid. Same model as MemPalace (all-MiniLM-L6-v2, 384-dim) for fair comparison.

| Config | R@1 | R@5 | R@10 | ms/q |
|--------|-----|-----|------|------|
| BM25 baseline | 86.2% | 96.8% | 98.2% | **20** |
| **BM25 enhanced** | **86.6%** | **97.4%** | **98.4%** | **30** |
| Vector MiniLM-only | 75.2% | 92.8% | 96.8% | 1,427 |
| Hybrid BM25+MiniLM | 85.0% | 97.0% | 98.6% | 1,451 |
| Enhanced hybrid | 85.2% | 97.0% | 98.6% | 1,469 |
| *MP raw (ChromaDB)* | *80.6%* | *96.6%* | *98.2%* | *1,540* |
| *MP hybrid_v4* | *89.0%* | *98.2%* | *99.8%* | *~2,000* |

The surprise: **adding embeddings made things worse**. BM25 enhanced (97.4%) outperforms every hybrid configuration (97.0%). The vector component introduces noise that dilutes the BM25 signal through RRF fusion. On specific questions, the correct answer ranks #2 in BM25 but doesn't appear in the vector top-30 at all — and after fusion, it drops out of the final top-10.

Vector-only retrieval (92.8%) is dramatically worse than BM25 (96.8%). On single-session-user questions, vector drops to 82.9% while BM25 holds at 98.6%.

### Per-Category Breakdown

The six-category breakdown reveals *where* each approach excels:

| Category | n | BM25 | Enhanced | Vector | Hybrid | MP hv4 |
|----------|---|------|----------|--------|--------|--------|
| knowledge-update | 78 | 100.0% | 100.0% | 98.7% | 100.0% | 100.0% |
| single-session-assistant | 56 | 100.0% | 100.0% | 98.2% | 98.2% | 100.0% |
| single-session-user | 70 | 98.6% | 98.6% | 82.9% | 97.1% | 98.6% |
| multi-session | 133 | 96.2% | 97.0% | 95.5% | **98.5%** | 98.5% |
| temporal-reasoning | 133 | 95.5% | **97.0%** | 91.7% | 95.5% | 97.7% |
| single-session-preference | 30 | 86.7% | 86.7% | 83.3% | **90.0%** | 90.0% |

Two categories where embeddings genuinely help: **preference queries** (86.7% → 90.0% with hybrid) and **multi-session** (97.0% → 98.5%). Two categories where embeddings hurt: **temporal** (97.0% → 95.5%) and **single-session-user** (98.6% → 97.1%).

The implication: embeddings aren't universally helpful or harmful — they're *category-dependent*. A smarter system would route queries to the appropriate retrieval method based on query type, not blindly fuse everything.

---

## What Broke and Why

Out of 500 questions, BM25 baseline missed 16. After adding temporal date parsing and keyword overlap boosting, 3 were fixed (0 regressions), leaving 13 misses. Every failure tells a story.

**Temporal queries (6 → 4 after enhancement).** "What kitchen appliance did I buy 10 days ago?" BM25 sees tokens: *kitchen*, *appliance*, *buy*, *10*, *days*, *ago*. It finds sessions about kitchen appliances. But "10 days ago" requires resolving a relative date to an absolute timestamp and matching against session dates — something BM25 fundamentally cannot do.

We added temporal date parsing that resolves relative dates ("last Tuesday," "two weeks ago," "past month") against each question's timestamp and boosts sessions within the target window. This fixed 3 of 6 temporal misses: "How many times did I bake something in the **past two weeks**?", "What was the life event I participated in **a week ago**?", and "Who did I meet during lunch **last Tuesday**?" — with zero regressions.

**Preference queries (4 misses).** "What should I serve for dinner this weekend with my homegrown herbs?" The answer is buried in a casual conversation where the user mentioned growing basil. BM25 looks for *dinner*, *weekend*, *homegrown*, *herbs* — but the relevant session uses different vocabulary. Semantic embeddings capture the conceptual proximity between "homegrown herbs" and "I've been growing basil in my garden" without lexical overlap.

**Multi-hop aggregation (5 misses).** "How many different doctors did I visit?" Answering requires scanning multiple sessions, extracting doctor mentions, and counting unique entities. A single retrieval pass — regardless of the method — can only surface one or two relevant sessions. This is fundamentally a reasoning problem disguised as a retrieval problem.

**One genuine surprise (1 miss).** "How much time do I dedicate to practicing violin every day?" — a simple factual query that BM25 should catch. On inspection, the answer session used phrasing like "I practice for two hours daily on my instrument" without the word "violin" appearing near the time commitment. A semantic match would catch this; a lexical one cannot.

---

## Why BM25 Works (Surprisingly Well)

The conventional wisdom in the RAG community goes like this: embeddings capture semantic meaning, BM25 only captures lexical overlap, therefore embeddings are strictly superior for retrieval. Our benchmark challenges this assumption on conversation memory tasks.

**IDF is a powerful discriminator.** When someone asks "What degree did I graduate with?", the word *degree* has moderate IDF (common in many sessions), but *graduated* has high IDF (appears in very few sessions). BM25 effectively zeroes in on the right session through the rarity signal. Embeddings, by contrast, map "graduated" into a semantic neighborhood that includes "completed education," "finished school," "academic achievement" — all plausible but less discriminating.

**Conversation data is keyword-rich.** Unlike academic papers or technical documentation, conversations about daily life are full of specific, unique identifiers: names, places, activities, objects. "I bought a new coffee grinder at Williams-Sonoma" contains several high-IDF tokens that virtually guarantee a BM25 match. Embeddings don't gain much advantage when the lexical signal is already strong.

**The embedding curse on vague queries.** "What should I serve for dinner?" is semantically close to hundreds of sessions that mention food, meals, cooking, recipes. The embedding space is crowded precisely where vagueness lives. BM25 at least requires some specific token overlap to score a document, which acts as an implicit precision filter.

**Hybrid gains come from heuristics, not embeddings alone.** MemPalace hybrid_v4 outperforms raw embedding search by 1.6% R@5. But that gain comes from keyword overlap boosting and temporal date parsing — domain-specific heuristics layered on top of embeddings. The embeddings alone (raw mode) actually *underperform* BM25 on R@1 by 5.6 percentage points.

---

## Lessons for Production RAG Systems

### 1. Benchmark before you optimize

We spent time building an E5 embedding pipeline, deploying a Docker container for local inference, implementing FAISS indexing — and our BM25 baseline was already at 96.8% R@5. Without a benchmark, we would have kept optimizing the embedding pipeline, never knowing the baseline was already competitive.

The cost of not benchmarking isn't wasted compute. It's wasted engineering attention on the wrong problem.

### 2. Hybrid doesn't automatically mean better

"Hybrid search" has become a default recommendation in the RAG community. Combine BM25 and embeddings via RRF, and you'll get the best of both worlds — the story goes. Our data suggests this is true only when you add domain-specific heuristics. Pure BM25+embedding fusion without temporal parsing or keyword boosting may not justify the additional complexity and latency.

### 3. Latency is a feature

Ayona serves responses through Telegram. At 20ms per retrieval, the search step is invisible to the user. At 1,540ms, it's noticeable. At 2,000ms (hybrid_v4), it dominates the response time. In a real-time chat interface, a 77x speedup is not an optimization — it's a different product category.

### 4. Failure analysis matters more than aggregate metrics

96.8% R@5 looks great. But the 16 failures reveal *where* the system will disappoint users: temporal questions and preference-based queries. These are exactly the scenarios where users expect AI to be "smart" — and where a production system needs explicit handling (date parsing, preference extraction), not just better embeddings.

### 5. Open benchmarks keep you honest

We published all code, all results, and the reproduction scripts. Anyone can run the same benchmark and verify our numbers. This matters because retrieval benchmarks are notoriously sensitive to implementation details: tokenization choices, embedding model versions, index parameters. Transparency is the only defense against accidental self-deception.

---

## What We Did Next — and What Remains

After the initial BM25 benchmark, we implemented and tested four approaches:

**Done: Temporal date parsing** (+0.6% R@5, 3 fixes, 0 regressions). Parses "last Tuesday," "two weeks ago," "past month" and boosts sessions within the resolved date window. Cost: +10ms latency. Verdict: **integrate into production**.

**Done: Keyword overlap boosting** (+0.2% R@5, combined with temporal). The MemPalace hybrid_v4 formula adapted to BM25 scores. Marginal standalone gain — BM25 IDF already captures most of this signal — but useful in combination.

**Done: Hybrid BM25 + all-MiniLM-L6-v2** (same model as MemPalace). Verdict: **does not improve overall R@5** (97.0% < 97.4% enhanced BM25). Embeddings help on preferences (86.7% → 90.0%) and multi-session (96.2% → 98.5%) but hurt on temporal (97.0% → 95.5%) and single-session-user (98.6% → 97.1%). Global hybrid is a net negative.

**Done: QMD query expansion — verdict: concept works, overhead too high.** We ran [QMD](https://github.com/tobi/qmd) (Qwen3 0.6B GGUF, local) on a 50-question subset across two modes:

- *QMD search (FTS5 BM25)* — 64% R@5 at 2,561ms. SQLite FTS5 significantly underperforms Okapi BM25 (96.8%), confirming that BM25 implementation quality matters enormously.
- *QMD query (BM25+Vec+Expand, no rerank)* — **88% R@5 at 13,075ms**. LLM query expansion brings R@5 from 64% → 88% within QMD's pipeline — but still 8.8 points below our BM25 baseline (96.8%) at **650x the latency** (13,075ms vs 20ms).

The concept of query expansion for preference-type queries remains promising, but the infrastructure overhead requires a lighter implementation — a targeted micro-call, not a full GGUF pipeline, for the 6% of queries that need it.

**Done: Ukrainian morphology test** (50Q, Google Translate). BM25 without lemmatization: **94.0% R@5** (−3% vs English baseline). With pymorphy3 lemmatization: **96.0% R@5, 100.0% R@10** — full parity with English. The morphology penalty is smaller than expected; lemmatization cost belongs at index time, not query time. See the Bonus section for the full breakdown.

**Next: Selective hybrid routing** — classify queries and route to BM25 or hybrid based on query type. Preference and multi-session → hybrid. Everything else → BM25 enhanced.

**Next: LoCoMo benchmark** (1,986 multi-hop questions) — stress-test the multi-session weakness we identified.

---

## Bonus: Does BM25 Work on Ukrainian?

Ayona's knowledge base is primarily in Ukrainian. Ukrainian has rich morphology — 7 noun cases, verb aspects, gender — meaning one word can appear in 10+ surface forms. "Лікар" (doctor, nominative) becomes "лікаря" (genitive), "лікарю" (dative), "лікарем" (instrumental). These are treated as distinct tokens by vanilla BM25.

We translated a 50-question subset of LongMemEval to Ukrainian using Google Translate and ran four configurations:

| Config | R@1 | R@5 | R@10 | MRR | ms/q |
|--------|-----|-----|------|-----|------|
| BM25 baseline (EN, 500Q ref) | 86.2% | **96.8%** | 98.2% | 90.5% | 20 |
| BM25 enhanced (EN, 500Q ref) | 87.0% | **97.4%** | 98.6% | 91.4% | 30 |
| BM25 baseline (UK, 50Q) | 88.0% | **94.0%** | 96.0% | 90.9% | 19 |
| BM25 enhanced (UK, 50Q) | 88.0% | **94.0%** | 96.0% | 90.9% | 30 |
| BM25 + pymorphy3 lemma (UK, 50Q) | 86.0% | **96.0%** | 100.0% | 91.2% | 1,498 |
| BM25 enhanced + lemma (UK, 50Q) | 86.0% | **96.0%** | 100.0% | 91.2% | 2,642 |

**Three findings:**

**1. Ukrainian morphology costs ~3% R@5.** Without lemmatization, BM25 drops from 96.8% (English) to 94.0% (Ukrainian) — a modest penalty. This is the vocabulary mismatch effect: query tokens like "купив" (bought, masculine past) don't match "купила" (bought, feminine past) in the haystack. The penalty is smaller than feared — BM25's term frequency weighting partially compensates, and many key named entities don't inflect.

**2. pymorphy3 lemmatization closes the gap.** With Ukrainian morphological normalization via [pymorphy3](https://github.com/kmike/pymorphy3), R@5 reaches 96.0% — matching the English baseline. All case variants of a word collapse to their dictionary form before indexing and querying. R@10 hits 100%: perfect recall within the top 10.

**3. The latency cost is real but avoidable.** Lemmatizing at query time costs 1,498ms/q — a 79x overhead over raw BM25. The production solution: **lemmatize at index time** (once, when cards are added to the knowledge base). Query-time cost then drops to near-zero.

The verdict: BM25 on Ukrainian works well out of the box, and pymorphy3 lemmatization brings it to full parity with English. For morphologically rich languages, lemmatization is not optional — but its cost belongs at index time, not query time.

```bash
# Run Ukrainian benchmark yourself
pip install pymorphy3 pymorphy3-dicts-uk deep-translator
python src/translate.py data/longmemeval_s_cleaned.json --limit 50 --out data/longmemeval_uk_50q.json --provider google
python src/lme_adapter.py data/longmemeval_uk_50q.json --mode bm25 --language uk -v
python src/lme_adapter.py data/longmemeval_uk_50q.json --mode bm25 --language uk --lemmatize -v
```

---

## Reproduce It Yourself

Everything is open-source: [ayona-vs-mempalace-benchmark](https://github.com/szabolotnii/ayona-vs-mempalace-benchmark).

```bash
# 1. Download dataset
curl -fsSL -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

# 2. Run BM25 benchmark (10 seconds, no GPU needed)
pip install numpy requests
python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode bm25 -v

# 3. Run MemPalace benchmark (~15 minutes, CPU embedding)
pip install mempalace
bash benchmarks/run_mempalace.sh
```

Pre-computed results for all three configurations are included in `results/`.

---

## Conclusion

We assumed embeddings would win. We assumed a specialized memory library would outperform a general-purpose agent pipeline. We assumed that adding semantic search was always worth the complexity and latency cost.

None of these assumptions survived contact with a benchmark.

BM25 — an algorithm from 1994 — achieved 96.8% recall on a modern conversational memory benchmark, matching a 2026 embedding-based system while running 77 times faster. After adding temporal date parsing (+0.6%), it reaches 97.4% — trailing MemPalace hybrid_v4 by just 0.8%.

The most counterintuitive finding: **adding embeddings (all-MiniLM-L6-v2) to BM25 made overall retrieval worse** (97.0% < 97.4%). Vector noise dilutes the BM25 signal in global RRF fusion. Embeddings help on exactly two categories — preferences and multi-session — and hurt on two others.

The uncomfortable lesson: for conversation retrieval, the bottleneck isn't semantic understanding — it's the failure to handle temporal references and implicit preferences. Adding embeddings without addressing these specific failure modes is an expensive way to gain almost nothing.

One more finding, often overlooked in English-centric benchmarks: **BM25 generalizes to morphologically rich languages**. On Ukrainian (50Q), BM25 achieves 94.0% R@5 without any language-specific tuning — only 3% below the English baseline. Adding pymorphy3 lemmatization restores full parity at 96.0% R@5, 100.0% R@10. The algorithm from 1994 works in 2026 across language families.

The practical recommendation: start with BM25. Benchmark it. Analyze the failures by category. Add targeted enhancements (temporal parsing, query expansion) for the specific failure modes you find. Use embeddings selectively, not globally. Lemmatize at index time for morphologically rich languages. And measure everything — because the intuitive answer ("embeddings are better") is often wrong.

---

*Serhii Zabolotnii — DSc, NLP/LLM Researcher, Professor, AI Systems Architect. Building [Ayona](https://medium.com/@szabolotnii) — an AI-native research and operations system.*

*This is Part 4 of the Ayona/OpenClaw Architecture series:*
- *Part 1: [The Model Won't Save You](https://medium.com/@szabolotnii) — 7 architectural layers*
- *Part 2: [Trust Is a Pipeline](https://medium.com/@szabolotnii) — hybrid retrieval, scoped access, delegation v1.1*
- *Part 3: [From Single Agent to Composition](https://medium.com/@szabolotnii) — multi-agent governance, ontology, AutoResearch*
- *Part 4: BM25 Beats Embeddings — this article*

*Acknowledgments: [MemPalace](https://github.com/milla-jovovich/mempalace) for an excellent memory library with public benchmarks. [LongMemEval](https://arxiv.org/abs/2410.10813) (Wu et al., 2024) for the dataset. This benchmark builds on retrieval infrastructure described in Part 2.*
