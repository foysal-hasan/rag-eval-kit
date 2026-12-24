# RAG eval kit

Measure what your document search finds and misses, and whether its answers stick to the sources.

![Five ways to split documents compared: evidence found, intervals and every question](docs/images/main.png)

## What it does

Many systems answer questions from documents: they search for passages and let a model write an answer from them. This kit measures such a system, so that its developers can see if a change made it better.

- **Compare ways to split documents.** Upload documents and questions with the exact words that answer them. The kit splits the documents in up to 12 ways, searches each, and shows how much of the evidence each way finds.
- **Score recorded output.** Upload what your own system found and answered. The kit measures the search (recall, precision, MRR, nDCG) and checks each answer against its context.
- **Judge answers with AI.** On request, an AI checks every claim of an answer against the context.
- Every result has a 95% interval, and every list starts with the weakest question.
- Set minimums over the API and let your build fail when a result is below them.

The kit does not run your system. You record its output and upload it.

## How it works

```
documents + questions -> split -> word search -> evidence inside a fixed number of words -> comparison
recorded output       -> compare ids, words and numbers -> scores -> AI judge (optional)
```

1. **A comparison is fair.** Each way to split may use the same number of words. Large chunks have no advantage only because they are large.
2. Evidence is measured by position in the document, not by chunk number. So the same questions work for every way to split.
3. The kit names a clear winner only when it is ahead of every other way with 95% confidence and at least 6 questions differ. Otherwise it says that there is none.
4. For recorded output, the kit marks sentences that share few words with the context, and numbers that the context does not contain.

Ways to split are written as `fixed:150:30` (every 150 words, 30 repeated), `sentence:60` (whole sentences, up to 60 words) and `section:150` (follows Markdown headings).

![Scores of six answers. One contains a number that is not in its context](docs/images/answers.png)

## Where AI is used, and how it is checked

Comparisons and scores use no AI. The judge does, and only when somebody presses the button.

Claude splits an answer into claims and says for each one if the context supports it, contradicts it or does not mention it. It must quote the answer and the context. Code looks both quotes up as whole words. A claim with an invented quote is left out of the score and shown with the reason. Sentences that the AI skipped are listed as not judged.

A real quote does not prove that the AI understood it, so read a sample yourself. The score is the share of supported claims among those that passed the check. It does not go down for claims that were left out.

Without an AI key, or when the spending limit is reached, the other scores stay and the page says why the judging stopped. You can go on later with the answers that are left.

## How good it is

The formulas are tested against values worked out by hand. The example that comes with the product gives this result, with 100 words of context:

| Way to split | Evidence found | 95% interval |
|---|---|---|
| `sentence:60` | 100% | 76% to 100% |
| `fixed:60` | 98% | 73% to 100% |
| `section:150` | 92% | 65% to 99% |
| `fixed:150:30` | 68% | 40% to 87% |
| `sentence:150` | 63% | 36% to 84% |

```sh
uv run pytest -s tests/unit/test_rag_eval_kit.py -k "known_report or by_hand"
```

This is an invented handbook of 4 pages with 12 questions. It shows that the report is repeatable and that 12 questions are too few to choose a winner. It does not show which way to split is best for your documents.

The judge was tested with prepared answers only. Live model output has not been tried, so its agreement with people is unknown.

## Try it with the API

```sh
curl https://app.example.com/api/v1/rag-eval-kit/scores \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"name": "Nightly check", "k": 3, "minimums": {"recall": 0.9, "word_overlap": 0.6},
       "rows_jsonl": "{\"id\": \"r1\", \"question\": \"Hotel limit?\", \"retrieved\": [\"d4\", \"d2\"], \"relevant\": [\"d2\", \"d9\"], \"answer\": \"Up to 180 euros.\", \"contexts\": [\"Hotels cost up to 160 euros.\"]}"}'
```

```json
{"id": "01a2a6a0-2c17-70b9-a62d-958d9dafffc3", "name": "Nightly check", "status": "working", "items": 1, ...}
```

```sh
curl https://app.example.com/api/v1/rag-eval-kit/runs/$RUN -H "Authorization: Bearer $KEY"
```

```json
{"status": "ready", "headline": "recall 50%, nDCG 39%, word overlap 67%",
 "summary": {"recall": {"mean": 0.5, "low": 0.05, "high": 0.95, "n": 1}, ...}, "below_minimum": ["recall"], ...}
```

```sh
curl "https://app.example.com/api/v1/rag-eval-kit/runs/$RUN/items?limit=1" -H "Authorization: Bearer $KEY"
```

```json
[{"answer": {"id": "r1", "recall": 0.5, "missed": ["d9"],
  "sentences": [{"sentence": "Up to 180 euros.", "overlap": 0.67, "missing_numbers": ["180"]}], ...}, ...}]
```

In a build, read the run until it is `ready` and fail when `below_minimum` is not empty.

## Limits

- One upload has up to 5 MB. A comparison has up to 500 documents and 500 questions, a set of recorded output up to 1,000 rows. Each way to split may make up to 10,000 chunks, and all its chunks together up to 3 million words when they overlap.
- All runs together count against the plan: 500 questions and answers on Free, 5,000 on Team, 20,000 on Business. The size of their texts is not limited separately.
- Documents must be Markdown or plain text in UTF-8. PDF and Word files are not read.
- The comparison searches by words. A system that searches by meaning can give another order.
- Words must be separated by spaces, so Chinese, Japanese and Thai do not work. The list of common words that the search ignores is English, so other languages work less well.
- Evidence counts at the first place where the quote stands. If your documents repeat a passage, finding the other copy counts as missed.
- The best of many ways looks a little better than it is, because it was picked on the same questions. Check the choice with new questions.
- The intervals of shares are Wilson intervals, which are cautious for values between 0 and 1. The gaps behind the best use a bootstrap, which is too narrow for few questions.
- Questions without any relevant passage cannot be scored for search.
- "Not in the context" compares digits. "3" and "three" count as different. Shared words do not prove that an answer is right, and a "not" can turn its meaning around.

## Data and privacy

- Stored: questions, answers and contexts of recorded output. For comparisons, the questions and short pieces of up to five chunks for each question. Uploaded documents are deleted when the calculation ends.
- Runs stay until somebody deletes them. Every member of your organization can read, judge and delete every run. Other customers cannot.
- Nothing is sent to Anthropic until somebody starts the judge. Then the question, answer and contexts of each answer are sent.
- Deleting a run removes everything in it at once. Daily backups keep it for up to 14 more days.


## Run it on your computer

Needs [uv](https://docs.astral.sh/uv/) and Docker or Podman.

```sh
uv sync
deploy/dev.sh up                                                        # database, Redis, migrations
uv run uvicorn --factory entrypoints.api:create --port 8000 --reload    # http://127.0.0.1:8000
uv run platform-worker                                                  # in a second terminal
```

Sign up on the page. Without a mail server, the link to confirm your address is printed in the worker's log.
Everything except the AI features works without a key. To switch them on, set `ANTHROPIC_API_KEY` for the worker.

## Put it online

```sh
deploy/setup.sh                 # asks for domain, email and AI settings; creates passwords
deploy/deploy.sh --monitoring   # builds, backs up, migrates and starts everything with HTTPS
```

One server with 2 CPUs and 4 GB memory is enough to start. [docs/OPERATIONS.md](docs/OPERATIONS.md) covers the first
deployment, updates and undoing them, backups and restore, and what to do when something is wrong.

## What it comes with

| Part | What it does |
|---|---|
| Accounts | Sign-up, email confirmation, password reset, teams with roles, API keys, history |
| Separate customers | Every query names the customer, and Postgres row-level security enforces it again |
| AI spending limits | Per customer and for the whole service, reserved before each call |
| Background jobs | A queue in Postgres, saved together with the change that needs it |
| Monitoring | Grafana dashboard, Prometheus, and warnings by email: errors, speed, jobs, AI cost, database, disk, backups |
| Backups | Every day, checked when they are made, with a tested restore script |
| Build | GitHub checks lint, types and all tests against real Postgres and Redis, then publishes the image |

## Code

```
src/
  products/rag_eval_kit/
    domain/             rules and calculations, without any framework
    application/        use cases, and the interfaces they need
    infrastructure/     Postgres and other outside systems
    api/  web/          HTTP routes, pages
  foundation/           accounts, limits, jobs, AI access, in the same layers
  entrypoints/          API server, worker, operator's commands
migrations/  deploy/  tests/  docs/
```

- [API](docs/API.md): every route. A running service describes each field at `/docs`.
- [Architecture](docs/ARCHITECTURE.md): how the parts work together, and why.

```sh
uv run ruff check . && uv run mypy && uv run pytest -q -n 4    # needs deploy/dev.sh up
```

## Not included

- Payments. Plans exist and are enforced; an operator sets them with `platform-admin set-plan`.
- Terms of service and a privacy policy. You need both before you take customers. Customers' texts are sent to
  Anthropic for the AI features, so name it as a processor of their data.
- Two-factor sign-in, single sign-on, and running on more than one server without changes to `compose.yaml`.

This repository is generated from a larger one that shares the foundation between products.
