<div align="center">

<h1>🌱 Cyber-Garden-2024</h1>

<p>aiogram Telegram bot that extracts text from an uploaded PDF and returns an OpenAI answer with a symptom/diagnosis CSV.</p>

[![License](https://img.shields.io/badge/License-All%20rights%20reserved-B00020?style=for-the-badge)](#-license)
[![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![aiogram](https://img.shields.io/badge/aiogram-3-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white)](https://aiogram.dev/)
[![OpenAI](https://img.shields.io/badge/OpenAI-o1--preview-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/docs/models)
[![Retrieval](https://img.shields.io/badge/Retrieval-TF--IDF%20%2B%20FAISS-0467DF?style=for-the-badge)](#-retrieval-pipeline)
[![Tests](https://img.shields.io/badge/Tests-none-B00020?style=for-the-badge)](#️-known-defects-and-limits)

<p><a href="#-what-it-does">What it does</a> · <a href="#-request-flow">Request flow</a> · <a href="#-retrieval-pipeline">Retrieval</a> · <a href="#-setup-and-run">Setup</a> · <a href="#-bot-behavior">Behavior</a> · <a href="#️-known-defects-and-limits">Defects</a> · <a href="#-license">License</a></p>

</div>

## 📑 Table of Contents

- [What It Does](#-what-it-does)
- [Request Flow](#-request-flow)
- [Retrieval Pipeline](#-retrieval-pipeline)
- [Project Layout](#️-project-layout)
- [Configuration](#️-configuration)
- [Setup and Run](#-setup-and-run)
- [Bot Behavior](#-bot-behavior)
- [Known Defects and Limits](#️-known-defects-and-limits)
- [Security and Privacy](#-security-and-privacy)
- [License](#-license)

## 🎯 What It Does

Cyber-Garden-2024 is a single-process Telegram bot built on aiogram 3. It has two user-facing paths: a `/start` greeting and a PDF handler that sends the document through a small retrieval pipeline and asks OpenAI for an answer.

The PDF path is the only complete flow:

1. The handler accepts a Telegram document whose MIME type is exactly `application/pdf`.
2. The file is downloaded into memory and parsed with `PyPDF2.PdfReader`.
3. Text is concatenated page by page and cut into fixed 512-character chunks.
4. A TF-IDF matrix is fitted on those chunks and stored in a FAISS `IndexFlatL2` index.
5. The five nearest chunks are joined into a context string.
6. `openai` is called through `chat.completions.create` with the hard-coded model `o1-preview`.
7. The model is instructed to return JSON with two keys: `text` and `csv`. The CSV columns are `Symptom,Diagnosis`.
8. The bot replies with the `text` value. If it exceeds 4096 characters, it is sent as `response.txt` instead. A non-empty `csv` value is sent as a second plain reply.

The prompt and the output contract are medical: the model is asked to map symptoms to diagnoses. The bot does not add a medical disclaimer, does not verify the answer, and does not store conversation state. Every message constructs a new `LLMAgent`, so there is no memory between requests.

The repository also contains a catch-all handler for non-PDF messages, but it does not produce an answer. `LLMAgent.process` calls `extract_text_from_pdf` unconditionally, so when the handler passes `documents=None`, PDF parsing raises before the text branch is reached. The practical result is that only the `/start` command and the PDF path respond; plain text, photos, voice messages and non-PDF files end in an unhandled exception.

## 🔄 Request Flow

```mermaid
flowchart TD
    A["/start command"] --> B["Reply with a Russian-language greeting"]
    C["Incoming update"] --> D{"document.mime_type == application/pdf?"}
    D -->|yes| E["Download the PDF into a BytesIO buffer"]
    D -->|no| F["Catch-all handler"]
    F --> G["process(text_input=..., documents=None)"]
    G --> H["extract_text_from_pdf(None) raises; no reply is sent"]
    E --> I["PyPDF2 extracts text page by page and concatenates it"]
    I --> J["Split the text into 512-character chunks"]
    J --> K["Fit TF-IDF on the chunks"]
    K --> L["Build a FAISS IndexFlatL2 index"]
    L --> M["Retrieve the top 5 chunks"]
    M --> N["OpenAI chat.completions with model o1-preview"]
    N --> O["Parse the JSON text and csv keys"]
    O -->|valid| P["Reply with text, or response.txt when over 4096 characters"]
    O -->|valid| Q["Send the CSV as a second plain reply"]
    O -->|invalid| R["Reply with an error string"]
```

The PDF branch is synchronous work wrapped by `asyncify`, so extraction, TF-IDF fitting, FAISS search and the OpenAI request all run in a worker thread. The event loop stays free, but there is no timeout, cancellation or concurrency limit around that work.

## 🧠 Retrieval Pipeline

This is lexical retrieval, not embedding retrieval. The code does not call an embedding model and does not persist an index.

| Parameter | Value | Defined in |
| :-- | :-- | :-- |
| PDF parser | `PyPDF2.PdfReader` | `utils/pdf_reader.py` |
| Chunk size | 512 characters, no overlap | `TextProcessor.texts_to_vectors` |
| Vectoriser | `TfidfVectorizer(stop_words="english")` | `TextProcessor.__init__` |
| Index | FAISS `IndexFlatL2` | `FAISSIndexer.__init__` |
| Retrieval depth | 5 chunks | `RAGSystem.generate_answer` |
| Model | `o1-preview` | `OpenAIResponder.generate_response` |
| Output contract | JSON with `text` and `csv` | `SYSTEM_PROMPT` |

Three consequences follow from those choices. First, the English stop-word list is applied to whatever language the PDF uses; for non-English documents it removes little and the vocabulary is effectively document-specific. Second, chunking is by character count, so a chunk can begin or end mid-word, and there is no overlap to preserve sentence context. Third, the TF-IDF vocabulary is fitted per request on the current document, which makes the index consistent within one PDF but useless as a reusable store.

The `LLMAgent` constructor accepts `vector_dimension=1` and builds a one-dimensional FAISS index, but `RAGSystem` discards the index object it receives. The real index is created later in `index_documents`, where the dimension is taken from the TF-IDF matrix. The constructor argument and the `LLMAgent.faiss_indexer` attribute are therefore dead.

FAISS marks missing results with `-1`. When a PDF produces fewer than five chunks, the search can return `-1` labels, and `self.chunks[-1]` resolves to the last chunk. The same chunk can appear several times in the context, which inflates its weight in the prompt. A short document is not rejected; it is silently padded with duplicates.

## 🗂️ Project Layout

```text
Cyber-Garden-2024/
├── aiogram_run.py          # entry point: scheduler, router registration, webhook reset, polling
├── create_bot.py           # Bot, Dispatcher, MemoryStorage, DEBUG file logging
├── handlers/
│   ├── start.py            # /start greeting; no keyboard is attached
│   └── agent_connector.py  # PDF handler and unfiltered catch-all handler
├── keyboards/
│   └── start.py            # empty file; the package defines no keyboard
├── filters/                # empty package
├── middlewares/            # empty package
├── utils/
│   ├── agent.py            # TF-IDF, FAISS, OpenAI client, JSON and CSV parsing
│   └── pdf_reader.py       # PyPDF2 text extraction
├── work_time/
│   └── time_func.py        # gc.collect scheduled every 10 seconds
├── requirements.txt        # unpinned dependencies
├── .env                    # tracked configuration file; see the security section
├── .gitignore              # lists .env, but the file is already tracked
├── .vscode/settings.json   # editor settings
└── README.md               # this document
```

There is no test suite, no CI configuration, no Dockerfile, no packaging metadata and no migration or schema layer. The default branch is `main`; a `concept` branch also exists remotely but is not part of the runtime.

## ⚙️ Configuration

The bot reads configuration through `python-decouple`:

| Variable | Used by | Purpose |
| :-- | :-- | :-- |
| `TOKEN` | `create_bot.py` | Telegram bot token passed to `Bot(...)` |
| `OPENAI_API_KEY` | `handlers/agent_connector.py`, `utils/agent.py` | Passed to `LLMAgent`, then to `OpenAIResponder` |

`python-decouple` reads `.env` from the current working directory. It does not export those values into `os.environ`. That matters because `OpenAIResponder` does this:

```python
openai.api_key = api_key
self.client = OpenAI()
```

The current OpenAI Python SDK resolves credentials from the `api_key` argument or the `OPENAI_API_KEY` environment variable; it does not read the legacy module-level `openai.api_key`. Unless `OPENAI_API_KEY` is also exported in the process environment, `OpenAI()` raises a missing-credentials error before the first request. The `.env` file alone is not enough.

The model identifier `o1-preview` is hard-coded. Account access, model lifecycle and regional availability are external to the repository; the code has no fallback model.

Logging is configured at `DEBUG` level with the target `logs/bot.log`. The `logs/` directory is not tracked and is not created by the code. A fresh clone therefore raises `FileNotFoundError` during import of `create_bot.py`. Create the directory before the first run.

## 🚀 Setup and Run

Prerequisites: Python 3.11+ for the current dependency set, a Telegram bot token, and an OpenAI API key with access to the configured model. The requirements are unpinned, and the current `asyncify` release requires Python 3.11 or newer.

```sh
git clone https://github.com/4q4r/Cyber-Garden-2024.git
cd Cyber-Garden-2024
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p logs
```

Create or replace `.env` with your own values. The repository ships a tracked `.env`; treat whatever it contains as exposed and rotate the credentials before using them.

```sh
cat > .env <<'EOF'
TOKEN=YOUR_BOT_TOKEN
OPENAI_API_KEY=YOUR_OPENAI_KEY
EOF

export OPENAI_API_KEY=YOUR_OPENAI_KEY
python aiogram_run.py
```

The export is required for the reason described above: `python-decouple` supplies the variable to the application, but the OpenAI client constructor reads the process environment.

At startup the bot registers both routers, schedules `collect_garbage` every 10 seconds, deletes any existing webhook with `drop_pending_updates=True`, and starts long polling. There is no webhook mode, no health endpoint and no graceful shutdown hook for the scheduler. Stop the process with `Ctrl-C`; pending updates are dropped on the next start.

## 💬 Bot Behavior

| Update | Handler | Result |
| :-- | :-- | :-- |
| `/start` | `cmd_start` | Sends a Russian-language greeting that mentions PDF analysis. No keyboard is attached, despite the handler docstring. |
| PDF document | `handle_pdf_file` | Runs the retrieval and OpenAI flow, replies with text and optionally a CSV. |
| Any other message | `handle_text` | Calls `process` with `documents=None`; PDF parsing raises before a reply is produced. |

The PDF handler matches only `message.document.mime_type == "application/pdf"`. A PDF sent with a generic MIME type, a scanned image, or a document with no text layer does not reach the intended path. Pages without a text layer are a separate failure: `page.extract_text()` returns an empty string, the page loop leaves only whitespace, and the TF-IDF vectoriser raises an empty-vocabulary error. There is no OCR fallback.

The caption is read into `text_caption` and passed to `process`, but it is never used. After `extract_text_from_pdf` returns a list with one string, `if documents:` is always true, so the code always takes the fixed summarisation query and ignores the caption. The text-input branch in `process` is unreachable from both handlers.

Long answers are split only for `text`: anything over 4096 characters is sent as `response.txt`. The CSV is sent with `message.reply(response["csv_buffer"])` as one plain message; it is not split and it is not sent as a document. A CSV longer than the message limit will be rejected by Telegram. The variable is named `csv_buffer`, but it holds a string; `parse_csv_to_df` and `save_csv_to_buffer` are not used in the request path.

The default parse mode is legacy Markdown. Model output and raw CSV are not escaped or sanitised, so unbalanced Markdown or characters that Telegram interprets as entities can make the send call fail. The bot does not catch those send errors.

## ⚠️ Known Defects and Limits

| Defect | Effect |
| :-- | :-- |
| `logs/` is not created | `logging.basicConfig(filename="logs/bot.log")` raises `FileNotFoundError` at import; a fresh clone cannot start. |
| `OpenAI()` is called without the key argument | `.env` is read by `python-decouple` but not exported to `os.environ`; the client raises a missing-credentials error unless `OPENAI_API_KEY` is exported separately. |
| Catch-all handler passes `documents=None` | `process` calls `extract_text_from_pdf(None)` before checking `text_input`; every non-PDF message raises and gets no reply. |
| PDF branch always wins over the caption | `extract_text_from_pdf` returns a non-empty list, so `text_input` is never used; the fixed summary query replaces the user's caption. |
| Pages without a text layer | `extract_text()` returns an empty string; the TF-IDF vectoriser raises an empty-vocabulary error; there is no OCR fallback. |
| Fewer than five chunks | FAISS returns `-1` labels; `chunks[-1]` repeats the last chunk in the context. |
| CSV is a plain reply | Long CSV is not split and is not sent as a file; Markdown parsing can reject raw CSV. |
| `PermissionDeniedError` returns `None` | The error is logged, but `generate_response` falls through; `json.loads(None)` becomes a generic parse error and the user gets an error string rather than the region explanation. |
| `prompt_message` is conditionally bound | If `mode != "system"` and `context` is non-empty, the variable is unbound and the call raises `NameError`; current call sites always use `mode="system"`. |
| `LLMOutputParser` ignores `system_prompt` | The constructor accepts the prompt but never stores or uses it; the output contract lives only in the model input. |
| `RAGSystem` discards its indexer | The constructor does not keep `faiss_indexer`; `index_documents` creates a new index, and `get_relevant_documents` before indexing raises `AttributeError`. |
| No input limits | No file-size, page-count or chunk-count cap; the whole PDF and its extracted text are held in memory. |
| No authentication or quota | Any Telegram user who finds the bot can spend OpenAI credits; there is no allowlist, per-user limit or rate limit. |
| No tests, no CI, unpinned dependencies | Behaviour is unverified, and `aiogram` v3 APIs can break on a future major release. `scikit_learn` is a non-canonical spelling of `scikit-learn`, and `PyPDF2` is the legacy package name. |
| Empty scaffolding | `filters/` and `middlewares/` contain only empty `__init__.py` files; `keyboards/start.py` is zero bytes; `handlers/start.py` imports `Command` but never uses it. |

The highest-value fixes are the missing `logs/` directory, the OpenAI client credential path, the catch-all handler, and the empty-text PDF guard. None of them is large; each one is a real blocker in normal use.

## 🔐 Security and Privacy

**The bot has no access control.** There is no user allowlist, no chat restriction, no rate limit and no quota. Anyone who discovers the bot can upload a PDF and trigger a paid OpenAI request. Add an allowlist and a per-user limit before exposing it.

**PDF contents leave the host.** Extracted text is sent to OpenAI as part of the prompt. The bot does not tell the user that, and it does not ask for consent. Do not upload medical records, identity documents, contracts or any other sensitive material without a clear notice and a lawful basis.

**The logs contain the data.** `create_bot.py` sets `DEBUG` and writes to `logs/bot.log`. `utils/pdf_reader.py` logs the full extracted text; `utils/agent.py` logs the full OpenAI request and response, the TF-IDF matrix and the vector arrays. A sensitive PDF becomes a plaintext log entry. Lower the level and remove content logging before real use.

**A `.env` file is tracked in Git.** It is listed in `.gitignore`, but it is already in the index, so the ignore rule does not protect it. Treat any credential it holds as exposed: rotate the Telegram token and the OpenAI key, remove the file with `git rm --cached .env`, and purge it from history if it ever contained real values.

**Untrusted PDFs are parsed in-process.** `PyPDF2` reads attacker-controlled files in the same process as the bot. A malformed PDF can raise, consume memory or exploit a parser bug. Run the bot in a container with resource limits and keep the dependency patched.

**The output is not medical advice.** The prompt forces a `Symptom,Diagnosis` table. The model is not a clinician, the bot does not verify the answer, and no disclaimer is shown. Do not present the output as a diagnosis.

**Markdown is not sanitised.** Model output is sent with legacy Markdown parsing. Malformed or adversarial text can break message rendering; the code does not catch the resulting Telegram error.

## 🧾 License

No license file exists in this repository. The code is **all rights reserved**: no permission is granted to use, copy, modify, or redistribute it. Public availability on GitHub is not a license grant.

If you need to use any part of this code, contact the repository owner for written permission. The third-party dependencies keep their own licenses; review them before redistribution.
