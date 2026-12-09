*This project has been created as part of the 42 curriculum by lupalomi.*

# Description

RAG, which stands for **Retrieval-Augmented Generation**, or in Spanish **Generación Aumentada por Recuperación**, is a pattern that combines `parametric memory`, learned by the model during training, with `non-parametric memory`, provided by an external index that is queried at inference time.

This project implements a local RAG system capable of answering technical questions about the **vLLM 0.10.1** source code and documentation. It implements two main stages: **Indexing** and **Retrieval and Generation**, as well as an independent evaluation mechanism.

```Mermaid
flowchart LR
    subgraph IDX["Indexing"]
        direction LR
        A["Corpus<br/>(data/raw/vllm-0.10.1)"]
        B["Chunking<br/>(code | markdown)"]
        A --> B
    end

    C["Index<br/>BM25 / TF-IDF<br/>(data/processed)"]

    subgraph RAG["Retrieval and Generation"]
        direction LR
        D["Retrieve<br/>top-k sources"]
        E["Augment<br/>(build context)"]
        F["Generate<br/>(Qwen3-0.6B)"]
        G["Answer (JSON)"]

        D --> E --> F --> G
    end

    H["Evaluate<br/>recall@k (IoU > 0.05)"]

    B --> C --> D
    D -. scoring .-> H

    classDef indexing fill:#E8EBF5,stroke:#555B66,color:#222
    classDef index fill:#DCEAD5,stroke:#555B66,color:#222
    classDef retrieval fill:#FAEAD2,stroke:#555B66,color:#222
    classDef generation fill:#F5DADA,stroke:#555B66,color:#222
    classDef evaluation fill:#E7E1F2,stroke:#555B66,color:#222

    class A,B indexing
    class C index
    class D,E retrieval
    class F,G generation
    class H evaluation

    style IDX fill:transparent,stroke:#999,stroke-dasharray:5 5
    style RAG fill:transparent,stroke:#999,stroke-dasharray:5 5
```

### Types of memory

- **Parametric memory:** Knowledge learned during training and encoded in the model's parameters. It is available during inference but individual facts cannot easily be inspected or corrected.
- **Non-parametric memory:** An external collection of information that can be searched, updated and audited independently of the model.

### Why does non-parametric memory change the problem?

Moving knowledge outside the model makes it possible to update sources without retraining, trace answers back to their sources and, in systems that implement authorization, control access to information. This project provides source traceability, not an access-control mechanism.

### When is a RAG system useful?

RAG is especially useful when **information is constantly changing, the model lacks the required knowledge, or it is necessary to identify the source of a statement**.

### When is a RAG system not useful?

RAG may not be the best solution when a task only requires a specific output format, when repetitive behavior is better addressed through fine-tuning, when the model cannot understand the instructions, or when all the required information already fits directly into its context.

## Indexing

The `Indexer` class recursively discovers supported files under `data/raw` (which contains the `vllm-0.10.1` corpus) and generates a `list[list[Chunk]]`, where each inner list represents the chunks of a valid file.

```Mermaid
flowchart TD
    A["Route"] --> B["File<br/>(.py || .md || .txt)"]
    B --> C["Python Chunker"]
    B --> D["Text Chunker"]
    C --> F["File Chunk List"]
    D --> F["File Chunk List"]
```

### Chunking Strategy

The `chunkers.py` file contains the abstract `Chunker` class, which defines the interface of each chunking strategy, and the Pydantic `Chunk` model, which stores the content and its original location.

```python
from abc import ABC, abstractmethod
from pathlib import Path
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Represent a fragment of Python code or text."""
    file_path: Path
    line_start: int = Field(default=1, ge=1)
    line_end: int = Field(default=1, ge=1)
    first_character_index: int = Field(default=0, ge=0)
    last_character_index: int = Field(default=0, ge=0)
    content: str = Field(default="")


class Chunker(ABC):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        if not 1 <= max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 1 and 2000")
        self.max_chunk_size = max_chunk_size

    @abstractmethod
    def chunk_file(self, file: Path) -> list[Chunk]:
        pass
```

The strategy is selected according to the file suffix. Python files (`.py`) use `PythonChunker`, while Markdown (`.md`) and plain-text (`.txt`) files use `TextChunker`. The maximum chunk size is measured in **characters**, not tokens. Character ranges are zero-based and end-exclusive and, also, line numbers are one-based.

#### Python strategy

The **Python Chunking Strategy** uses an **AST-based approach** to identify structural boundaries in source code, such as imports, functions and classes. It preserves the logical organization of source code whenever possible while respecting `max_chunk_size`.

1. **Syntax analysis:** Parses Python source files using `ast.parse()`.
2. **Boundary detection:** Identifies the beginning and end of AST nodes, including decorators.
3. **Structural splitting:** Detects boundaries inside classes that exceed the maximum chunk size.
4. **Dynamic grouping:** Combines consecutive code regions while their total size remains within the limit.
5. **Fallback splitting:** Divides oversized regions by complete lines, resorting to character-level splitting when necessary.
6. **Content preservation:** Retains comments, whitespace and indentation from the decoded source text.

Unreadable files and files that cannot be parsed are skipped. The AST is used to locate boundaries, not to regenerate source code.

```Mermaid
flowchart LR
    A["Read Python File"] --> B["Parse AST"]
    B --> C["Detect Boundaries"]
    C --> D["Split Large Classes"]
    D --> E["Group Within<br/>max_chunk_size"]
    E --> F["Return chunks"]
```

#### Text strategy

The **Text Chunking Strategy** uses a **hierarchical Markdown-based approach** to identify structural boundaries such as headings and paragraphs.

1. **Document reading:** Reads files using UTF-8 encoding.
2. **Boundary detection:** Identifies Markdown headings with regular expressions, excluding headings inside fenced code blocks.
3. **Paragraph splitting:** Divides oversized sections into paragraphs using blank lines as boundaries.
4. **Dynamic grouping:** Combines consecutive text regions within the size limit.
5. **Fallback splitting:** Divides oversized paragraphs by lines and, if necessary, by characters.
6. **Content preservation:** Retains whitespace, line breaks and code block content. Oversized blocks may still be split to satisfy the hard size limit.

```Mermaid
flowchart LR
    A["Read Text and<br/>Markdown Files"]
    B["Detect Headings"]
    C["Split into Sections"]
    D["Split Large Sections"]
    E["Group Within<br/>max_chunk_size"]
    F["Return chunks"]

    A --> B --> C --> D --> E --> F
```

#### Tokenizer

Both lexical retrieval methods share the `Tokenizer` class in `src/retrieval/tokenizer.py`. Unlike a tokenizer designed exclusively for natural language, this implementation also handles programming identifiers.

It extracts alphanumeric identifiers and underscores, splits `snake_case` and `camelCase`, recognizes acronym and numeric boundaries, converts tokens to lowercase, and preserves the complete normalized identifier when it has multiple components.

| Original identifier | Resulting tokens |
| --- | --- |
| `max_model_len` | `max_model_len`, `max`, `model`, `len` |
| `PagedAttention` | `pagedattention`, `paged`, `attention` |
| `GPUModelRunner` | `gpumodelrunner`, `gpu`, `model`, `runner` |

This makes exact technical identifiers searchable while also allowing natural-language queries to match their individual components. The same tokenization rules are applied to the corpus and the user's query. This lexical tokenizer is independent of the language model's tokenizer.

##### TF-IDF

**Term Frequency–Inverse Document Frequency** assigns greater importance to terms that occur frequently in a fragment but are relatively uncommon across the corpus.

In this implementation, term frequency is calculated for each chunk, while document frequency is calculated across original files. The smoothed inverse document frequency is:

```math
\operatorname{IDF}(t)=\log\left(\frac{N+1}{\operatorname{DF}(t)+1}\right)+1
```

Here, `N` is the number of indexed files and `DF(t)` is the number of files containing the term. The weight of a term in a chunk is its raw frequency multiplied by its IDF.

Chunk vectors and query vectors are L2-normalized. Their dot product therefore corresponds to cosine similarity. The implementation scores every chunk, discards non-positive scores and returns the highest-ranked results.

```Mermaid
flowchart LR
    A["Start: Chunked Documents"]
    B["Iterate through each document"]
    C["Iterate through each Chunk"]
    D["Tokenize chunk content"]
    E["Compute Term Frequencies (TF)"]
    F["Store Chunk Term Frequencies"]
    G["Update Document Frequency (DF)"]
    H{"More Chunks or Documents?"}
    I["Yes"]
    J["No"]
    K["Compute IDF for each Term"]
    L["Build TF-IDF vector for each chunk"]
    M["Normalize each vector and store vectors"]

    A --> B --> C --> D --> E
    E --> F --> G --> H
    H --> I --> B
    H --> J --> K --> L --> M
```

##### BM25

**Best Matching 25 (BM25)** is a lexical ranking algorithm that improves on raw term-frequency weighting through frequency saturation and document-length normalization. In this implementation, each chunk is treated as a document for scoring and document-frequency calculations.

```math
\operatorname{IDF}(t)=\log\left(1+\frac{N-\operatorname{DF}(t)+0.5}{\operatorname{DF}(t)+0.5}\right)
```

```math
\operatorname{BM25}(q,c)=\sum_{t\in q}\operatorname{IDF}(t)\frac{f(t,c)(k_1+1)}{f(t,c)+k_1\left(1-b+b\frac{|c|}{\operatorname{avgdl}}\right)}
```

`N` is the number of chunks, `DF(t)` is the number of chunks containing the term, `f(t,c)` is its frequency in the chunk, `|c|` is the chunk's token count and `avgdl` is the average chunk token count. The default parameters are `k1 = 1.5` and `b = 0.75`. The former controls term-frequency saturation and the latter controls length normalization.

The BM25 implementation uses an **inverted index**, mapping each term to the chunk identifiers and frequencies where it occurs. As a result, only matching chunks need to be scored. The `heapq.nlargest()` function selects the top-k results, using chunk identifiers to break ties consistently.

```Mermaid
flowchart LR
    A["Start: Chunked Documents"]
    B["Flatten all Chunks"]
    C["Iterate through each Chunk"]
    D["Tokenize chunk content"]
    E["Compute Term Frequencies (TF)"]
    F["Store Chunk Length"]
    G["Update Inverted Index"]
    H{"More Chunks?"}
    I["Yes"]
    J["No"]
    K["Compute Average Chunk Length (avgdl)"]
    L["Compute IDF for each Term"]
    M["Store BM25 Index"]

    A --> B --> C --> D --> E
    E --> F --> G --> H
    H --> I --> C
    H --> J --> K --> L --> M
```

## Retrieval Method

The retrieval stage is independent of the language model. `BaseIndex` defines a common interface for `TFIDFIndex` and `BM25Index`, including building, saving, loading and searching an index.

1. Select the retrieval method and load its persistent JSON index.
2. Tokenize the input question using the shared tokenizer.
3. Calculate relevance scores according to the selected algorithm.
4. Rank candidate chunks and retrieve up to `k` results.
5. Convert the selected chunks into `MinimalSource` objects, preserving their relative file paths and character ranges.

TF-IDF is the current CLI default. BM25 is the retrieval method used for the performance baseline reported below and is explicitly selected in the usage examples.

The index is saved under `data/processed/` by default, using a separate JSON file for each method. Pydantic validates the stored index when it is loaded. Retrieval can run independently without loading the generation model.

## Augmenting

Retrieval returns source locations rather than the complete prompt. The `ContextBuilder` class in `src/generation/context_builder.py` reconstructs each retrieved fragment from its original file.

For every `MinimalSource`, it reads the file using UTF-8, checks the character range and the 2,000-character limit, extracts the original text and creates a `ContextSource` containing the source metadata and content. Unreadable files and invalid ranges are skipped.

The generator formats valid sources in retrieval order, including their file paths, character ranges and contents. A source is included only if the complete formatted prompt remains within the input token budget. Sources that do not fit are skipped, allowing later smaller sources to be considered.

This stage connects non-parametric memory with the parametric memory of the language model.

## Generation

The default language model is **[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)**, loaded locally through Hugging Face Transformers and PyTorch. The model is not fine-tuned as part of this project.

The `Generator` class automatically selects CUDA when available and otherwise selects CPU. It loads the tokenizer and model, switches to evaluation mode and generates text under `torch.inference_mode()`.

| Parameter | Default |
| --- | --- |
| Model | `Qwen/Qwen3-0.6B` |
| Total token budget | 4096 |
| Maximum generated tokens | 512 |
| Decoding | Greedy (`do_sample=False`) |
| Thinking mode | Disabled |

The default input budget is therefore 3,584 tokens, including the question, instructions, chat formatting and context, provided that the model supports the configured total budget. The total budget is capped at the model's maximum position limit.

The prompt instructs the model to answer only from the provided context, avoid inventing technical details and acknowledge insufficient information. Retrieved content is treated as data rather than instructions. These instructions reduce, but do not eliminate, hallucinations or prompt-injection risks.

Only newly generated tokens are decoded into the final answer. If no valid context is available or the generated text is empty, the system returns `Insufficient context to answer the question.` For dataset generation, the model is loaded lazily and reused across questions. This avoids repeated initialization.

## System Architecture

```mermaid
flowchart LR
    A[Raw Python and text files] --> B[Indexer]
    B --> C[PythonChunker]
    B --> D[TextChunker]
    C --> E[Chunks]
    D --> E
    E --> F[Lexical tokenizer]
    F --> G[TF-IDF or BM25 index]
    G --> H[(Persistent JSON index)]
    Q[Question or dataset] --> I[Retrieval]
    H --> I
    I --> J[Ranked source locations]
    J --> K[ContextBuilder]
    A --> K
    K --> L[Prompt and token budget]
    L --> M[Qwen3-0.6B]
    M --> N[Answer JSON]
    J --> N
    J --> O[Evaluator]
    P[Reference dataset] --> O
    O --> R[Recall at k]
```

### Project structure

```text
├── data/
│   ├── raw/vllm-0.10.1/
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   ├── processed/
│   └── output/
│       ├── search_results/
│       └── search_results_and_answer/
├── src/
│   ├── __main__.py
│   ├── cli.py
│   ├── data_models.py
│   ├── indexing/
│   │   ├── chunkers.py
│   │   └── indexer.py
│   ├── retrieval/
│   │   ├── base_index.py
│   │   ├── tokenizer.py
│   │   ├── tfidf_index.py
│   │   └── bm25_index.py
│   ├── generation/
│   │   ├── context_builder.py
│   │   └── generator.py
│   └── evaluation/
│       └── evaluator.py
├── Makefile
├── pyproject.toml
├── setup.cfg
├── uv.lock
└── README.md
```

### Evaluation

The `Evaluator` class measures retrieval quality using **Recall@k**. It compares retrieved source locations with reference sources, matching questions by their unique identifiers.

A retrieved source is considered a match when its file path equals the reference file path and the Intersection over Union (IoU) of their character ranges is at least 0.05.

For each answered question with reference sources, Recall@k is the proportion of those sources matched by at least one of the first `k` retrieved chunks. The final result is the arithmetic mean across evaluable questions. Questions missing from the search results receive zero recall.

The evaluator reports Recall@1, Recall@3, Recall@5 and Recall@10 when the stored value of `k` permits it. It evaluates source retrieval, not the factual accuracy of generated answers.

## Performance Analysis

### Retrieval quality

The following measurements were obtained during local development using the project's evaluator and top-5 retrieval.
| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Required Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 0.570 | 0.770 | **0.810** | 0.800 |
| Code | 99 | 0.515 | 0.626 | **0.687** | 0.500 |

### Retrieval speed

| Dataset | Questions | Total time |
| --- | ---: | ---: |
| Documentation | 100 | 1.459 s |
| Code | 100 | 1.536 s |
| Combined | 200 | **2.995 s** |

The combined time is the sum of two independent executions, each including dataset and index loading, retrieval and result serialization. The mean is approximately 14.975 ms per question. This is about 3.33% of the subject's 90-second retrieval budget for 200 questions.

The subject also specifies a five-minute indexing limit. A final measured indexing benchmark is not included here. Generation has a separate computational cost and is not included in the retrieval measurements.

### Generation quality and limitations

Batch generation was exercised with the documentation and code datasets, producing 100 and 99 answers respectively. The resulting JSON files contained non-empty answers and preserved the five retrieved sources per question.

Some answers accurately identified technical interfaces and configuration options. Others confused related implementation details or returned incomplete explanations. No aggregate answer-accuracy score has been established.

## Design Decisions

- **Structure-aware chunking:** AST and Markdown boundaries retain more meaningful context than unconditional fixed-size splitting, with character-level fallback enforcing the hard limit.
- **Original source coordinates:** File paths and character offsets allow precise source reconstruction and evaluation without storing generated summaries in place of source text.
- **Shared lexical tokenizer:** Preserving technical identifiers and their components supports both code-oriented and natural-language questions.
- **Interchangeable retrieval methods:** A common index interface allows retrieval algorithms to be compared without changing the generation pipeline.
- **Sparse representations:** TF-IDF uses dictionaries instead of dense vectors. BM25 uses inverted postings to avoid scoring unrelated chunks.
- **Persistent JSON indexes and Pydantic:** Indexes can be reused across CLI executions, while typed models validate their structure and provide consistent serialization.
- **Local inference:** Qwen3-0.6B supports generation without a paid inference API. CUDA is optional in the code but faster, while CPU inference may be slower.
- **Token-aware context construction:** The input budget reserves room for the answer and avoids blindly truncating source fragments.
- **Lazy initialization:** Dataset generation reuses a single model, and indexing and retrieval do not need to initialize it.
- **Independent evaluation:** The evaluator compares source locations without depending on the language model or the official evaluation program.

## Challenges Faced

| Challenge | Solution approach |
| --- | --- |
| Preserving Python syntax and structure within 2,000 characters | AST boundaries, dynamic grouping and line/character fallback. |
| Handling Markdown headings inside code blocks | Track fenced code blocks during heading detection. |
| Matching technical identifiers in natural-language queries | Preserve full identifiers and split them into meaningful lexical tokens. |
| Ranking large numbers of fragments efficiently | Introduce BM25 inverted postings and top-k heap selection. |
| Reconstructing the exact original text | Store character offsets and validate ranges before context extraction. |
| Avoiding prompt overflow | Count tokens with the model tokenizer and reserve a generation budget. |
| Reducing unsupported answers | Use context-grounding instructions and an explicit insufficient-context fallback. |
| Handling PyTorch type-checking issues | Use `torch.device` and cast the Transformers model to `torch.nn.Module` for device placement. |

## Example Usage

Run commands from the repository root. The following examples explicitly select BM25.

### 1. Build the index

```bash
uv run python -m src index --max_chunk_size 2000 --method bm25
```

To build the alternative TF-IDF index:

```bash
uv run python -m src index --max_chunk_size 2000 --method tfidf
```

### 2. Retrieve sources for one question

```bash
uv run python -m src search "What is PagedAttention?" --k 5 --method bm25
```

The default output is `data/output/search_results/query.json`.

### 3. Retrieve sources for a dataset

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --method bm25 \
    --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Generate an answer to a single question

```bash
uv run python -m src answer "What is PagedAttention?" --k 5 --method bm25
```

The default output is `data/output/search_results_and_answer/query.json`. The model may need to be downloaded on the first generation run.

### 5. Generate answers for a dataset

```bash
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions \
    --max_tokens 4096 \
    --max_new_tokens 512
```

`answer_dataset` consumes existing retrieval results, not the original question dataset. Dataset outputs retain the basename of their input file.

### 6. Evaluate retrieval quality

```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

To run the same workflow for code questions, replace `dataset_docs_public.json` with `dataset_code_public.json` in the relevant commands. Reference datasets are needed only for evaluation, not retrieval or generation.

### JSON output

Search results contain `question_id`, `question` and `retrieved_sources`. Each source contains `file_path`, `first_character_index` and `last_character_index`. The outer object contains `search_results` and `k`. Generation adds the `answer` field to each result while retaining the original retrieval information.

# Instructions

## Requirements

- Python 3.10 or later.
- [uv](https://docs.astral.sh/uv/) for dependency management.
- Make for the provided Makefile commands.
- The vLLM 0.10.1 corpus and question datasets supplied for the project.
- Sufficient disk space for dependencies, indexes and model weights.
- Internet access for the initial dependency and model downloads, unless already cached.

## Installation

```bash
git clone https://github.com/LuisPM24/RAG_against_the_machine.git
cd RAG_against_the_machine
make install
```

Alternatively, run `uv sync` directly. Place or extract the supplied corpus in `data/raw/vllm-0.10.1/` and place datasets in the corresponding `data/datasets/` subdirectories. The current Makefile installs dependencies but does not automatically extract the corpus.

## CLI reference

| Command | Purpose |
| --- | --- |
| `index` | Build and persist a retrieval index. |
| `search` | Retrieve ranked sources for one question. |
| `search_dataset` | Retrieve sources for every question in a dataset. |
| `answer` | Retrieve sources and generate one answer. |
| `answer_dataset` | Generate answers from saved retrieval results. |
| `evaluate` | Calculate Recall@k against reference sources. |

Use the Fire help interface to inspect the available parameters:

```bash
uv run python -m src --help
uv run python -m src index --help
```

## Makefile commands

| Command | Description |
| --- | --- |
| `make install` | Install dependencies with uv. |
| `make run` | Launch the CLI. |
| `make help` | Display Makefile help. |
| `make debug ARGS='search "What is vLLM?" --method bm25'` | Run the CLI through pdb. |
| `make clean` | Remove temporary build files and Python tool caches. |
| `make lint` | Run Flake8 and Mypy with the required flags. |

# Resources

## Libraries and tools

- [Python Fire](https://github.com/google/python-fire)
- [TQDM](https://github.com/tqdm/tqdm)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [PyTorch documentation](https://docs.pytorch.org/)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [vLLM documentation](https://docs.vllm.ai/en/v0.10.1/)

## Indexing

⚠️ *Since my main language is Spanish, some of these resources are written in Spanish.* ⚠️

- [🇪🇸 How to create a RAG system with your own documents](https://underc0de.org/guias/inteligencia-artificial/como-crear-un-sistema-rag-con-documentos-propios/)
- [🇪🇸 What is an index in RAG databases and how to optimize it?](https://dinogeek.me/ES/RAG/Que-es-un-indice-en-las-bases-de-datos-RAG-y-como-optimizarlo.html)
- [🇬🇧 Document Indexing Using TF-IDF](https://medium.com/codex/document-indexing-using-tf-idf-189afd04a9fc)
- [🇬🇧 What is BM25 Full-Text Search?](https://spice.ai/learn/bm25-full-text-search)
- [🇬🇧 How to Check If a Path Is a Directory in Python](https://labex.io/tutorials/python-how-to-check-if-a-path-is-a-directory-in-python-559557)
- [🇬🇧 The ultimate guide for chunking strategies](https://agenta.ai/blog/the-ultimate-guide-for-chunking-strategies)
- [🇬🇧 How to do chunking in Python](https://thinkingneuron.com/how-to-do-chunking-in-python/)
- [🇬🇧 Building code-chunk: AST Aware Code Chunking](https://supermemory.ai/blog/building-code-chunk-ast-aware-code-chunking/)
- [🇬🇧 The Ultimate Text Chunking Toolkit: 15 Methods with Python Code](https://medium.com/data-science-collective/the-ultimate-text-chunking-toolkit-15-methods-with-python-code-9ef9d8f6a898)
- [🇬🇧 10 Chunking Strategies That Make or Break Your RAG Pipeline](https://dev.to/klement_gunndu/10-chunking-strategies-that-make-or-break-your-rag-pipeline-4cng)
- [🇬🇧 AST documentation](https://docs.python.org/3/library/ast.html)
- [🇬🇧 Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [🇬🇧 Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)
- [🇬🇧 The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)

## Use of Artificial Intelligence

AI was used as a learning and development assistant during this project, including:

- Explaining RAG concepts, chunking, lexical tokenization, TF-IDF, BM25 and evaluation metrics.
- Discussing architectural choices and reviewing the indexing, retrieval and evaluation implementations.
- Helping diagnose typing issues involving Transformers and PyTorch and generation warnings.
