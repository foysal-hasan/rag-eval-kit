# API of RAG eval kit

Create a key on the account page and send it as `Authorization: Bearer <key>`. Errors have a `code` and a `message` that can be shown to people. A running service describes every field at `/docs`.

| Status | Meaning |
|---|---|
| 202 | Accepted; the result follows in the background |
| 401, 403 | Not signed in, or not allowed |
| 402 | A limit of the plan is reached |
| 404 | Not found, also for things of other customers |
| 409 | Somebody else changed it first |
| 422 | The input cannot be used; the message says why |
| 429 | Too many requests; `Retry-After` says how long to wait |

## RAG eval kit

| Route | What it does |
|---|---|
| `POST /api/v1/rag-eval-kit/comparisons` | Compare ways to split your documents into chunks. It is calculated in the background: read the run until its status is no longer `working`. |
| `POST /api/v1/rag-eval-kit/comparisons/sample` | The handbook of an invented company, to try the product with. |
| `POST /api/v1/rag-eval-kit/scores` | Score what your own system retrieved and answered. It is calculated in the background. |
| `POST /api/v1/rag-eval-kit/scores/sample` | Three invented answers, to try the product with. |
| `GET /api/v1/rag-eval-kit/runs` | Runs of your organization, newest first. |
| `GET /api/v1/rag-eval-kit/runs/{run_id}` | The results of a run, each with its 95% interval. |
| `DELETE /api/v1/rag-eval-kit/runs/{run_id}` | Deletes the run with its questions, answers and judgements. |
| `GET /api/v1/rag-eval-kit/runs/{run_id}/items` | Questions or answers, the weakest first. |
| `POST /api/v1/rag-eval-kit/runs/{run_id}/judge` | Sends questions, answers and contexts to the AI, which judges whether each answer is supported. Read the run until `judge_status` is no longer `working`. |

## Sign in

| Route | What it does |
|---|---|
| `POST /api/v1/auth/register` | Create an account and an organization. Always answers the same, also when the address is known. |
| `POST /api/v1/auth/verify` | Confirm an email address with the token from the message. |
| `POST /api/v1/auth/login` | Sign in and get the session cookie. |
| `POST /api/v1/auth/logout` | End this session. |
| `POST /api/v1/auth/request-reset` | Send a link for a new password, if the account exists. |
| `POST /api/v1/auth/reset` | Choose a new password with the token from the message. Ends every session. |
| `POST /api/v1/auth/accept-invitation` | Join an organization with the token from the invitation. |

## Account

| Route | What it does |
|---|---|
| `GET /api/v1/account/me` | Who is signed in, and for which organization. |
| `GET /api/v1/account/members` | The people in your organization. |
| `POST /api/v1/account/invitations` | Invite somebody by email. Needs the admin role. |
| `DELETE /api/v1/account/members/{user_id}` | Remove somebody from your organization. Needs the admin role. |
| `GET /api/v1/account/api-keys` | Your organization's API keys, without the keys themselves. |
| `POST /api/v1/account/api-keys` | Create a key for your own programs. It is shown only once. |
| `DELETE /api/v1/account/api-keys/{key_id}` | Make a key useless at once. |
| `GET /api/v1/account/ai-usage` | AI cost of your organization this month, and its limit. |
| `GET /api/v1/account/history` | The latest 100 changes to members, keys and plan. |
| `GET /api/v1/products` | The products of this service. |
