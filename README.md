# snout-psyche

An AI gateway for Postgres-backed apps. Your app, your users and your tools call one
OpenAI-compatible endpoint; Psyche sends each call to the right provider with **your own provider
keys**, streams the answer back as it arrives, and counts what every call used. One static binary,
written in Rust. On SnoutData Cloud one runs beside each project's database, in that project's own
pod, and keeps its keys, budgets and request log in the project's own Postgres.

It serves the OpenAI-compatible API over
OpenAI-style providers, Anthropic and Amazon Bedrock, the request log in Postgres, keys, budgets and
rate limits, routes that fall over and steer around a model that keeps failing, and `auto`, which
chooses the model by what the request needs (below). More providers are being built.

## What works today

- `POST /ai/v1/chat/completions` and `POST /ai/v1/completions`, streamed or not, to any provider
  that speaks OpenAI's API (OpenAI, vLLM, Groq, Together, DeepSeek, LM Studio, Ollama's `/v1`).
  Each is also served at `/v1/…`, for clients whose base URL ends in `/v1`.
- `POST /ai/v1/messages` and `POST /ai/v1/messages/count_tokens`, Anthropic's Messages API, so
  Claude Code and other Anthropic-native agents can set their base URL to a project (`x-api-key` or
  a Bearer token). The same keys, budgets, limits, routes, `auto`, needs check and log as a chat
  completion. To an Anthropic provider it passes through; to any other it is translated.
- `POST /ai/v1/responses`, OpenAI's Responses API, so Codex and other callers written for it can
  use a project with `wire_api = "responses"` and a Psyche key. The same keys, budgets, limits,
  routes, `auto`, needs check, internet level, log and usage as a chat completion, translated to a
  chat completion for every provider and back, streamed or not. Nothing is stored:
  `previous_response_id` is refused, so a caller sends the whole conversation. A `custom` tool is a
  function taking one string `input` and comes back as a `custom_tool_call`; a `web_search` tool
  goes to a model at the internet level `web` whose provider takes it, and any other model is sent
  the call without it. What has no translation (a hosted tool, a file, a field
  Psyche does not know) is refused with a 400 that names it; what only tunes the service
  (`store`, `service_tier`, `truncation`, `prompt_cache_key`, `text.verbosity`) is dropped.
  `reasoning.effort` goes in the form the model's catalogue entry names and is dropped for a model
  with none, and on a turn that continues a tool loop for a model that signs its thinking, since a
  signature does not come back through this API. `parallel_tool_calls: false` is dropped for
  Bedrock, whose Converse API cannot say it.
- **Anthropic models through the same API.** A chat completion request to a model whose provider
  is `anthropic` is translated to Anthropic's Messages API and the answer translated back, streamed
  or not: system messages, images, tools and tool results (parallel calls become one turn),
  `tool_choice`, `stop`, `user`, and usage with the cache reads and writes counted. What has no
  Anthropic equivalent and would change the answer (`n` above 1, `response_format`, log
  probabilities, a field Psyche does not know) is refused with a 400 that names it, never dropped
  in silence; what only tunes OpenAI's own service (`seed`, `store`, the penalties) is dropped.
  `/completions` is refused for an Anthropic model, which has no such API.
- **Amazon Bedrock through the same API**, on its Converse API, which every chat model there
  answers (Claude, OpenAI's models on Bedrock, Qwen, …): the same translation as Anthropic's, with
  Converse's cache points, its binary event stream turned into OpenAI's chunks as it arrives, and a
  model id or inference-profile ARN in the path as Bedrock needs it (`qwen.qwen3-coder-30b-a3b-v1:0`
  works). It signs with AWS Signature Version 4 from an access key (with a session token, for
  temporary credentials), or sends a Bedrock API key instead. Throttling and "no capacity"
  (`ThrottlingException`, `ServiceUnavailableException`, as a status or in the stream) come back as
  `rate_limited`. An image must be inline (a base64 data URL), and `tool_choice: none` and
  `parallel_tool_calls: false` are refused, since Converse cannot say them.
- **Reasoning.** `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`) is sent in the
  form the model takes, which its catalogue entry names with `"reasoning"`: `budget` (Claude before
  Sonnet 5: a thinking budget of 1024, 2048 or 4096 tokens, added to `max_tokens`), `adaptive`
  (Claude Sonnet 5 and after: adaptive thinking with that effort) or `effort` (OpenAI's models on
  Bedrock). A model whose entry does not say has `reasoning_effort` refused, never guessed. The
  reply carries `reasoning_content` (the thinking a person can read, when the model shows it) and
  `thinking_blocks` (the blocks as the model wrote them, signatures included); send
  `thinking_blocks` back on the assistant turn and they reach the model byte for byte, which a tool
  loop with thinking on needs.
- **Embeddings** (`POST /ai/v1/embeddings`), in OpenAI's shape. To an OpenAI-style provider the
  request passes through. To Bedrock it becomes InvokeModel calls in the body the model's catalogue
  entry names with `"embeddings"`: `titan` (Amazon Titan, one text per call, so a list of texts is
  sent a few calls at a time and put back in order) or `cohere` (Cohere v3 and v4, up to 96 texts a
  call; `input_type` is Cohere's and may be sent, `search_document` otherwise). An entry that names
  neither is told by its id: `cohere.embed-*` is `cohere` and `amazon.titan-embed-*` is `titan`, with
  or without an inference profile prefix. `dimensions` maps to
  the model's own field, `encoding_format: base64` returns little-endian `f32`s as OpenAI does, and
  usage is Bedrock's own input count. Token-id input is refused for Bedrock, which takes text only.
- **Automatic embeddings** (with a database). `select psyche.embed_column('public.docs', 'body',
  'embedding', model => 'my-embedder')`, run by the table's owner, keeps a `vector(n)` or `halfvec(n)`
  column filled with the model's embedding of a text column: the rows already there, new rows, and rows
  whose text changes (a trigger clears the vector in the same statement). One worker per database
  (`src/embed.rs`) sends up to 96 texts a call through this server's own `/ai/v1/embeddings`, so every
  batch is logged and held to the budgets like any call. A column keeps one model: what the model is
  upstream is recorded, and the column stops rather than mix vectors if it changes (`reembed => true`
  to change it). A row the model refuses is set aside until its text changes. `psyche.embed_status()`,
  `psyche.embed_retry`, `psyche.unembed_column`, and `GET /ai/v1/admin/embeddings` (with `PATCH` to
  pause, `POST …/retry`, `GET …/failures`).
- **Prompt-caching breakpoints reach only a model that takes them.** A `cache_control` breakpoint
  (on a message, a content part or a tool) is sent where you put it to a model whose catalogue
  entry says `"prompt_caching": true`, and removed for every other model, which can answer the
  whole request with an error otherwise. Off unless written. Psyche never adds one.
- `GET /ai/v1/models`: the models this server answers to.
- To an OpenAI-style provider the request goes as you wrote it, with three changes: the model
  becomes the provider's own name for it, a streamed call asks the provider for usage so every call
  is counted (if you did not ask for the usage chunk yourself, you do not get it), and breakpoints
  are removed as above. The reply carries the model name **you** asked for; the
  `x-psyche-provider` header says which provider answered.
- Streams are forwarded as they arrive, never buffered. If the caller goes away, the provider's
  call is cancelled, so nobody pays for tokens no one reads.
- A failure after the stream started ends it with an error event, OpenAI's way. Before that it is
  a status: the provider's own status when your request was at fault (a 400), 429 with
  `retry-after` when the provider is rate-limiting, and otherwise 503 with a `code` saying which:
  `provider_auth` when the provider refused **Psyche's** credential (never passed on as if your
  key were wrong), `provider_billing` with no `retry-after` when the account behind that
  credential has no credit or quota left (OpenAI's `insufficient_quota`, a 402, Anthropic's low
  credit balance, none of which a retry fixes), `upstream_error` when it failed, `timeout` when it
  did not answer in time. Never 502 or 504: a CDN in front (Cloudflare's edge does this) replaces
  an origin's 502 and 504 with its own page, and the `code` is then lost.
- A provider error that echoes the key Psyche sent never reaches the caller or the log.
- Every address is checked before a connection is made: no private ranges, no metadata service,
  no redirects, https only, unless you run it with `PSYCHE_EGRESS=private` beside your own model
  servers.

Callers authenticate as a Bearer token or an `apikey` header, with the project's service key (an
HS256 JWT with `role: service_role`) or, when there is a database, a Psyche key or a signed-in
user's own token (below). The anon key alone calls nothing.

### Keys

A Psyche key (`psy_` and 256 random bits) is for a person, an app or an agent: give each its own,
limit it to the models it needs, and revoke it alone. The service key manages them:

```sh
curl -X POST $PSYCHE/ai/v1/admin/keys -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"name": "ci", "models": ["sonnet"], "expires_in": 2592000}'
# {"id": "…", "key": "psy_…", "hint": "psy_Ab3x…9QzT", …}   the key is shown this once
curl $PSYCHE/ai/v1/admin/keys -H "Authorization: Bearer $SERVICE_KEY"            # list
curl -X DELETE $PSYCHE/ai/v1/admin/keys/<id> -H "Authorization: Bearer $SERVICE_KEY"  # revoke
```

The list gives each key's `created_at` and when it was last used: `last_used_at` (seconds since the
epoch) from the request log, so null once that call is past the log's retention, and `last_used_on`
(a UTC day) from the daily totals, kept for good; both are null for a key never used.

Only a key's SHA-256 is stored (`psyche.keys`), so a lost key is replaced, not recovered. `models`
left out allows every model; `expires_in` is seconds; `owner` is a user's id, for a key that belongs to
someone. `GET /ai/v1/models` with a key lists only the models it may use, and a call to any other is
refused (403). Each row of the request log names the key that made it (`key_id`).

Psyche holds the live keys in memory, so checking one costs a hash and a lookup, never a query. It
listens for `psyche_changed`, which a trigger on the table sends on every change, so a key made or
revoked anywhere (this API, SQL, another Psyche) takes effect at once; it also reloads every minute
in case a notification was missed while its connection was down. Without `DATABASE_URL` there are no
keys, and only the service key works.

## Configuration

Every setting is an environment variable. Nothing secret has a default: without its JWT secret, and
without a providers file or a database to keep its providers in, the server refuses to start and
says what is missing.

| Variable | Default | Secret | What it is |
| --- | --- | --- | --- |
| `PSYCHE_JWT_SECRET` | (required) | yes | The project's JWT secret, which callers' tokens are verified with. At least 32 characters. |
| `PSYCHE_PROVIDERS_FILE` | (required without `DATABASE_URL`) | no | The providers and models file (below). With a database it seeds the providers and models tables, and may be left out. |
| `PSYCHE_ADDR` | `0.0.0.0:5300` | no | Where the API listens. |
| `PSYCHE_EGRESS` | `public` | no | `public`: https to public addresses only. `private`: anywhere, http included, for a self-hosted server beside its own model servers. |
| `PSYCHE_FIRST_BYTE_TIMEOUT_S` | `300` | no | How long to wait for a provider's response to begin. |
| `PSYCHE_IDLE_TIMEOUT_S` | `120` | no | The longest silence allowed in the middle of a stream. |
| `PSYCHE_TOTAL_TIMEOUT_S` | `600` | no | A whole non-streamed reply. |
| `PSYCHE_MAX_REQUEST_MB` | `32` | no | The largest request accepted (1 to 256). |
| `PSYCHE_LOG` | `info` | no | Log filter, `tracing` syntax. |
| `PSYCHE_LOG_FORMAT` | text | no | `json` for one JSON object per line. |
| `DATABASE_URL` | (none) | yes | The Postgres the request log is kept in (below). Without it no call is stored. |
| `PSYCHE_LOG_RETENTION_DAYS` | `30` | no | Days of request rows kept (1 to 3650). The daily totals are kept for good. |
| each provider's `api_key_env` | (as named) | yes | The provider's key, in the variable the providers file names. |

### The providers file

The file holds no keys: each provider names the environment variable its key is in, so the file can
be committed.

```json
{
  "providers": [
    {"name": "openai", "kind": "openai", "base_url": "https://api.openai.com/v1",
     "api_key_env": "OPENAI_API_KEY"},
    {"name": "local", "kind": "openai", "base_url": "http://ollama:11434/v1"}
  ],
  "models": [
    {"name": "fast", "provider": "openai", "upstream": "gpt-4o-mini"},
    {"name": "qwen2.5-coder", "provider": "local"}
  ]
}
```

`kind` is `openai` (OpenAI, or any server that speaks its API), `anthropic` (base URL
`https://api.anthropic.com/v1`) or `bedrock`. A Bedrock provider names its `region` instead of a
base URL (`base_url` overrides the endpoint, for a VPC endpoint) and either a Bedrock API key in
`api_key_env` or AWS credentials, each part named by the variable that holds it:

```json
{"name": "bedrock", "kind": "bedrock", "region": "us-west-2",
 "aws": {"access_key_id_env": "AWS_ACCESS_KEY_ID", "secret_access_key_env": "AWS_SECRET_ACCESS_KEY",
         "session_token_env": "AWS_SESSION_TOKEN"}}
```

Its models' `upstream` is the Bedrock model id or inference profile (`us.anthropic.claude-sonnet-5`,
`us.openai.gpt-5.6-luna`). Mark `"prompt_caching": true` only on the models that take cache points
(Claude does; OpenAI's models on Bedrock cache by themselves and refuse a request that has one). `upstream` is the provider's name for the model, and defaults to
`name`. A model may also say `"prompt_caching": true` (above) and `"max_output_tokens"`, the reply
length asked for when the caller names none: Anthropic requires one on every request, and without
either Psyche asks for 4096. A provider with no `api_key_env` is sent no key. A mistake (an unknown provider, a name used twice, a key variable
that is not set, an http URL under `public` egress) stops the server at start with its name.

### Providers and models in the database

With a database, the providers and models are rows of `psyche.providers` and `psyche.models`, and
those rows are what Psyche serves. The providers file, when there is one, is written into them at
each start. The admin API (service key) and plain SQL add and change them, and a change is served
at once, with no restart:

```sh
curl -X PUT $PSYCHE/ai/v1/admin/providers/openai -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"kind": "openai", "base_url": "https://api.openai.com/v1", "credential": "openai"}'
curl -X PUT $PSYCHE/ai/v1/admin/models/fast -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"provider": "openai", "upstream": "gpt-4o-mini", "price": {"input": 0.15, "output": 0.6}}'
# GET /ai/v1/admin/providers and /ai/v1/admin/models list them; DELETE removes one.
```

A model takes the same fields as in the file, plus `"enabled": false` to stop serving it and
`"access"` (above). A provider may take `"auth_header"`, the header its stored key is sent in
instead of a Bearer token, for a server behind a gateway that checks one. A model's
name may contain `/` (`openai/gpt-4o`). Before a model is written it is built against its provider,
so one that could not be served is refused with the reason and nothing is stored. The model list
shows the price each model is charged at and where it comes from (`model`, its own; `catalogue`,
the one Psyche ships; none), and a row that is not served says why.

**A provider's own list of models**, for a screen where someone picks one instead of typing its id:

```sh
curl $PSYCHE/ai/v1/admin/providers/openai/upstream-models -H "Authorization: Bearer $SERVICE_KEY"
# {"object": "list", "data": [{"id": "gpt-5-mini", "owned_by": "system", "created": 1754425777,
#  "kind": "chat"}, {"id": "text-embedding-3-small", "kind": "embedding", …}, …]}
curl -X POST $PSYCHE/ai/v1/admin/upstream-models -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"provider": {"kind": "anthropic", "base_url": "https://api.anthropic.com/v1"}, "credential": {"api_key": "sk-ant-…"}}'
```

The provider is asked with the credential its calls use (the stored one, or the file's environment
key); the `POST` form takes a provider and credential that are not saved yet, uses them for this one
list and keeps nothing. OpenAI's API (and OpenRouter, Groq, Together, an Ollama's `/v1`) is asked
`GET {base}/models`; Anthropic `GET {base}/models`; Bedrock its control plane beside the runtime
(`bedrock.<region>.amazonaws.com`): the inference profiles (`us.openai.gpt-5.6-luna`) and the
foundation models that take on-demand calls by their own id. Each entry is `id` with, when known,
`name`, `owned_by`, `created` (seconds), `kind` (`chat`, `embedding` or `completion`, the provider's
word or a guess from the id) and `context_window`; chat models first, newest first. Each page has 10
seconds. A provider that refuses or has no list answers an error with a sentence (503
`provider_auth`, `upstream_error` or `timeout`), and its echo of the credential is scrubbed.

Two rules keep the file and the tables apart:

- **A provider from the file stays the file's.** Its key may come from Psyche's environment, so the
  admin API refuses to change or remove it (409), and a row changed in SQL is not served until the
  next start writes the file's back. Psyche never sends an environment key anywhere the file did not
  name. A provider made through the API takes a stored credential, or no key at all.
- **A model from the file can be edited**: its price, its limits, whether it is served. The edit
  marks it `edited`, and the file no longer writes over it. Removing one through the API disables
  it rather than deleting it, since the next start would put it back.

### Routes and fallbacks

A **route** is a name a caller asks for that stands for several models, tried in turn. The next is
tried only when the one before failed for a reason that was not the caller's: a rate limit, a 5xx,
no connection or no answer in time, a refused or out-of-credit provider account, or a budget too
small for that model (the next may be cheaper). The caller's own bad request (a 400) comes back as
it is. Before moving on, a target is asked once more after a 5xx, after no connection, or after a
rate limit whose `retry-after` is 2 seconds or less (100-300 ms later when it sends none); never
after a timeout, and never once the reply has started. Rate limits are taken once per call, however
many models it tried.

```json
"routes": [
  {"name": "chat", "targets": ["claude-sonnet", "gpt-4o"]},
  {"name": "cheap", "targets": ["gpt-4o-mini", "haiku"], "sort": "price"}
]
```

`sort` is `order` (as written, the default), `price` (the cheapest first, by input plus output
price; a model with no price last), `latency` (the quickest to its first byte first) or `throughput`
(the most tokens a second first), the last two as measured (below); a model not yet measured goes
ahead of the measured ones, so it gets measured. With a database they are rows of `psyche.routes`,
edited with no restart:

```sh
curl -X PUT $PSYCHE/ai/v1/admin/routes/chat -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"targets": ["claude-sonnet", "gpt-4o"]}'
# GET /ai/v1/admin/routes lists them, with what each tries and skips; DELETE removes one.
```

A route and a model never share a name, and each target must be a model when the route is written.
A target disabled or removed later is skipped, and the list names it under `skipped`. A route from
the file is the file's, as its providers are. `GET /ai/v1/models` lists each route beside the models
(`owned_by: "route"`, with the `targets` the caller may use). A key limited to some models must name
the route itself; each target is still held to its model's access, and one the caller may not use
is skipped.

A request may also carry OpenRouter's `models`, a list tried in order after `model` (or in place of
it), with the same rules; `route: "fallback"` is accepted and changes nothing. Neither reaches the
provider. The answer's `x-psyche-model` names the model that answered and `x-psyche-route` the route
(`models` for a list). Each attempt is its own row in the request log, with `route` and `attempt`
(from 1), so the rows of one call are its routing, explained.

### What a model can take, and `auto`

A model may say what it can take, in `fits`: its whole window in tokens, and whether it takes
tools, images and a reply held to a JSON schema (each off unless written). In the providers file, or
through the admin API:

```sh
curl -X PUT $PSYCHE/ai/v1/admin/models/sonnet -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"provider": "anthropic", "upstream": "claude-sonnet-4-5",
       "fits": {"context": 200000, "tools": true, "images": true, "json_schema": true}}'
# Left out of a later PUT, a model keeps its fits; "fits": {} clears them.
```

Before a route, a fallback list or `auto` sends anything, it leaves out every model whose own facts
say it cannot take the request: tools it does not take, an image, a JSON schema, or a request longer
than its window (a third of the prompt's bytes, plus the reply asked for or the model's
`max_output_tokens`; an estimate that errs toward leaving a model out). A model that wrote no `fits`
is never left out, and a model named alone goes as the caller asked. When every model is left out
the call is refused as the caller's (400), with each model's reason, and nothing is sent.

**`auto`** is a name a caller sends instead of a model. It chooses among the models that wrote their
`fits` (embedding models aside), leaves out those that cannot take the request, and tries the rest
cheapest first. A project sets its own policy with a route named `auto`: its targets are the models
`auto` may choose (still only those with `fits`), and its `sort` the order (`order` is the project's
own ranking, `price`, `latency` or `throughput`). `auto:floor` is always the cheapest first and
`auto:nitro` always the fastest, as OpenRouter's suffixes mean; neither may be a route, and no model
may take any of the three names. No model is asked to choose (PS3): the same request under the same
measurements goes the same way. `GET /ai/v1/models` lists the three (`owned_by: "auto"`, with their
`targets`) once a model the caller may use has `fits`.

Each attempt's log row has `routing`, the order its models were tried in and every one left out
with its reason, for instance `cheapest first: big-tools; left out small-text (takes no tools)`.

### Choosing among targets

A route's `sort` may be `weighted` (a random draw in proportion to `weights`, by model name, 1 to
1000, a model not listed counting 1) or `balanced` (a draw in proportion to the inverse square of
price, health, speed and room left). Targets of equal price in a `price` route are drawn the same
way. A route may also hold `constraints`, which every target must state it meets or be left out:

```sh
curl -X PUT $PSYCHE/ai/v1/admin/routes/chat -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"targets": ["sonnet-a", "sonnet-b"], "sort": "balanced", "weights": {"sonnet-a": 3},
       "constraints": {"context": 100000, "tools": true, "images": true, "json_schema": true,
                       "regions": ["us-west-2"], "no_data_collection": true,
                       "max_price": {"prompt": 3, "completion": 15}}}'
# Left out of a later PUT, weights and constraints are kept; {} clears them.
```

`auto` takes the same `balanced` policy through a route named `auto`.

**Quota.** A model may say what it can be sent in a minute, `"quota": {"requests": 500, "tokens":
200000}`, which is how a Bedrock account's limits are known. Together with the remaining quota a
provider reports in its headers, this gives each model its room: traffic moves to the models with
more of it before any of them starts answering 429, and a model with none left goes after the rest.

**Conversations stay on their cache.** Where reading a model's prompt cache costs less than a fresh
prompt, a conversation that has hit a cache goes back to the same model while it is healthy and has
room, for ten minutes after its last answer. A conversation is known by `session_id` (or the
`x-session-id` header, or `prompt_cache_key`), else by its first system message and its first other
message.

A route goes through its targets a second time when every one failed for a reason a moment may fix.

### OpenRouter's request controls

Under OpenRouter's own names, and never sent to a provider. They narrow or reorder what the route
allows and cannot add to it.

| Field | Does |
| --- | --- |
| `provider.only`, `provider.ignore` | Keep or drop targets. A slug is a provider's name, its stored credential's name, or `name/region`. |
| `provider.order` | Tries the named providers first, in that order, in place of the route's balancing and a conversation's stickiness. |
| `provider.allow_fallbacks` | `false` keeps only what `order` names, or the first target of each name sent. |
| `provider.sort` | `price`, `throughput` or `latency`, or `{"by": ..., "partition": "model" \| "none"}`. |
| `provider.max_price` | `prompt` and `completion` in dollars per million tokens, `request` in dollars. |
| `provider.data_collection` | `deny` keeps the models whose `fits` say `no_data_collection`. |
| `provider.require_parameters` | Keeps the targets shown to take everything the request sends. |
| `provider.preferred_min_throughput`, `provider.preferred_max_latency` | Preferences, never filters: tokens a second and seconds, a number or `{"p50", "p75", "p90", "p99"}`, held against the measured averages. A target that misses goes after those that do not, within each name sent; one with no measurement keeps its place, and an explicit `order` is not moved. |
| `:floor`, `:nitro` on a name | `sort: "price"`, `sort: "throughput"`. |
| `:online` on a name | Web search, in the form the model's provider takes it. |

When they leave nothing, the answer is a 404 that says why.

### A model's internet level

Each model has an `internet` level, `"provider"` unless written:

- **`provider`**: its calls reach its provider. A request carrying a web capability the provider
  would run (Anthropic's server tools and `mcp_servers`, OpenAI's `web_search*` tools and
  `web_search_options`, Gemini's `google_search` and `url_context`, OpenRouter's `web` plugin and
  `:online`) does not go to it.
- **`web`**: those capabilities go through. A provider that cannot run them, such as Bedrock, is
  left out with the reason.
- **`none`**: its calls reach no public address. A call goes only to a provider on a private
  network, under `PSYCHE_EGRESS=private`, and the address connected to is checked at the connection.

A route or `auto` leaves out a model the request cannot go to, with the reason in `routing`; a call
naming that model alone is a 400 that says which model and why, and nothing is sent. A PUT that
leaves `internet` out keeps the level.

### Health

Each model is measured from its own calls: the time to the provider's first byte and tokens a
second on a streamed reply (moving averages), and its requests, failures and provider rate limits
over the last five minutes. A failure counts against a model only when it was the model's: the
provider down, slow, unreachable, rate-limiting, refusing the credential or out of credit; a
caller's own bad request does not.

Three such failures in a row **cool a model down**: a route tries it after every model that is not
cooling, so the calls go to one that answers. A call that names it alone still gets it, so a
cooldown never fails a call by itself. After 10 seconds the next call to reach it is its probe; the
others keep going elsewhere until the probe ends. A probe that fails cools it again for twice as
long, up to five minutes; one that answers brings it back. A provider's 429 with a `retry-after`
cools the model for exactly that long and is not counted as a failure in a row.

```sh
curl $PSYCHE/ai/v1/admin/health -H "Authorization: Bearer $SERVICE_KEY"
# {"data": [{"provider": "openai", "model": "fast", "state": "ok", "requests": 120, "failed": 2,
#  "rate_limited": 0, "error_rate": 0.0167, "first_byte_ms": 412, "tokens_per_second": 88.4,
#  "failures_in_a_row": 0, "cooling_until": null, "last_failure": "timeout",
#  "remaining_requests": 4980, "remaining_tokens": 1990000, "updated_at": 1792389374}]}
```

`state` is `ok`, `cooling` or `probing`. `remaining_requests` and `remaining_tokens` are the
provider's own reading of what is left on the credential, from its rate-limit headers, when it sends
them. With a database the statistics are written to `psyche.provider_stats` every 10 seconds, and
read back at start (the averages, and a cooldown still running), so a restart does not start blind.

### Stored credentials

With a database, a provider can take its key from Psyche instead of the environment: name a
credential on the provider (in the file or through the admin API), then set it with the service key.

```json
{"name": "openai", "kind": "openai", "base_url": "https://api.openai.com/v1", "credential": "openai"}
```

```sh
curl -X PUT $PSYCHE/ai/v1/admin/credentials/openai -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"api_key": "sk-…"}'
# Bedrock: {"access_key_id": "…", "secret_access_key": "…", "session_token": "…"} (token optional)
# {"name": "openai", "kind": "api_key", "fingerprint": "sha256:3f9a…", "last_four": "x9Qz"}
```

Before a credential is stored it is **proven**: each provider that names it is sent an empty
request on the endpoint its calls use. A provider answers that with 401 or 403 when it does not
take the credential and with a validation error when it does, so the check spends no tokens and
tests the base URL too: a 404 means nothing at that address serves these calls (a base URL missing
its `/v1`, say), which proves nothing, so it is refused as well. A refused credential, or one that
cannot be checked (no answer, a 5xx), is not stored, and the provider's reply comes back with the key scrubbed out of it. The next call uses
a stored credential at once, with no restart, and a change made any other way (SQL included)
reaches Psyche through the same trigger as keys.

A credential is **written once and never read back**: `GET /ai/v1/admin/credentials` shows each
one's kind, a fingerprint, its last four characters, the providers that use it, and any name a
provider asks for that is not stored yet; `DELETE /ai/v1/admin/credentials/<name>` removes one. A
call to a provider whose credential is not set is refused (503, `provider_auth`) with the command
that sets it, and nothing is sent. In the database, only Psyche's own role reads
`psyche.credentials`: no grant to the signed-in or anon roles, nor to the project's service role,
which bypasses row-level security but still needs a grant. A superuser can read any table, so that
is the boundary, not encryption. An encryption key would sit in Psyche's environment beside the
database URL, so it would protect only a copy of the database taken without it.

Each finished call is logged under the `psyche::call` target: operation, model, provider, outcome
(completed, cancelled, or failed with a class), tokens, cost, time to first byte and total time.

### Budgets

A budget caps what the project, one key, each signed-in user, one user or a group of users spends
in a calendar day or month (UTC) or the last N days. A hard budget refuses a call that would not fit, before anything is sent; a soft one lets it
through and names itself in the `x-psyche-budget-warning` header.

```sh
curl -X POST $PSYCHE/ai/v1/admin/budgets -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"name": "ci daily", "amount": 5, "period": "day", "key_id": "<key id>"}'
# period: day, month, rolling with "days": 1-366, since with "starts_on" (a billing period's
# first day, YYYY-MM-DD), or monthly with "starts_on" (a month at a time, starting again on each
# anniversary of that day, a short month's last day for the 31st); "hard": false for a soft budget.
# Whom it is for, one of: key_id, "every_user": true, user_id, group_id; none for the project.
# GET lists them, DELETE /ai/v1/admin/budgets/<id> removes one.
curl -X PATCH $PSYCHE/ai/v1/admin/budgets/<id> -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"amount": 10, "hard": false}'
# name, amount, period, days, starts_on, hard; whom it is for stays. A new period takes days and
# starts_on as given, so moving to "day" drops them.
```

A budget is kept by **reserving, then settling**. Before a call goes to its provider, its worst
case is reserved against every budget in its scope: the prompt's upper bound (its bytes, since a
token is at least a byte; an inline image counts 2,000 tokens) and the reply's cap (`max_tokens`, or
the model's `max_output_tokens`), at the model's price. When it ends, the reservation becomes what
the provider reported. So two calls that each fit cannot both be sent into room for one, and a long
reply cannot run through a budget: its room was taken before it started. A refusal is a 429 with
the code `budget_exceeded` (OpenAI's type `insufficient_quota`), a sentence naming the budget,
what it has left and what the call could cost, and `scope`: whose budget it was (`project`, `key`,
`user` or `group`), so an app can tell its user's own budget from the project's. A model with no price cannot be budgeted, so a call
to one that a budget covers is refused.

Spend is held in memory, per day, and read at start from `psyche.usage_daily` (which keeps each
key's, user's and group's totals for good), so a restart resumes where it was. What it can miss, stated rather than
hidden: the rows a crash did not write (see the request log). A reply is never left uncapped under
a hard budget: when the caller names no `max_tokens` and the model's entry no `max_output_tokens`,
Psyche sends a cap of 4,096 tokens (the one Anthropic always gets), or less when that is all the
tightest budget has room for, down to 256, below which the call is refused. It goes as
`max_completion_tokens` to OpenAI's own API and Azure's, and as `max_tokens` everywhere else. A soft
budget sends none. Measured against the fake provider, 300
calls at once on a key with a $0.001 day: 18 answered, 282 refused, $0.000342 spent. The bound is
generous where prompts are short, so near its end a budget refuses some calls that would have fit.

### Usage and the log

The admin API reads back what was spent, for a screen or a script:

```sh
curl "$PSYCHE/ai/v1/admin/usage?by=model&from=2026-10-01&to=2026-10-31" -H "Authorization: Bearer $SERVICE_KEY"
# {"by": "model", "from": "2026-10-01", "to": "2026-10-31", "data": [{"model": "sonnet",
#  "requests": 812, "failed": 3, "cancelled": 1, "prompt_tokens": …, "completion_tokens": …,
#  "cached_tokens": …, "reasoning_tokens": …, "cost": "4.21", "credits_cost": "0.30", "unpriced": 0}]}
curl "$PSYCHE/ai/v1/admin/requests?limit=50&model=sonnet" -H "Authorization: Bearer $SERVICE_KEY"
# {"data": [{"at": 1792389374000, "model": "sonnet", "outcome": "completed", "cost": "0.0021", …}],
#  "next_before": 1792389301000412}
```

`usage` sums the daily totals (kept for good) over UTC days, the last 30 by default and at most 366,
grouped `by` day, model, provider, operation, key, user or group, the biggest spend first (by day:
in order), and takes `model`, `key_id`, `user_id` and `group_id` to narrow it. `requests` is the
request log (kept `PSYCHE_LOG_RETENTION_DAYS`), newest first: `limit` rows (50, at most 500) before
`before`, the last page's `next_before` (the last row's time in microseconds since the epoch; `at`
is in milliseconds); the same
filters, and `outcome` (`completed`, `cancelled`, or an error's code such as `budget_exceeded`).

### Credits

A signed-in user can also have **credits** (`psyche.credits`: dollars granted in all, and whether
they are on), which pay for a call only when the user's own budgets (their own, every user's,
their group's) have no room for it. A call is paid wholly by the budgets or wholly by credits, never
split, and credits never stand in for the project's budget or a key's. The request log marks a call
credits paid (`credits`), and the daily totals keep what credits paid apart (`credits_cost`), so
neither the budgets nor the balance forget it on a restart. A refusal says what the credits have
left.

### Model access

A model is open to everyone, or, with `"access": "granted"` on it, only to the users and groups in
`psyche.model_grants` (a model being tried by a few, or one a plan includes). A signed-in user, and
a key a user owns, are held to it: a model they are not granted is refused (403) and left out of
`/ai/v1/models`. The project's own keys and the service key use every model. The service key grants
and takes back a model, one user or one group at a time, and the next call follows it:

```sh
curl -X POST $PSYCHE/ai/v1/admin/grants -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"model": "big-model", "user_id": "<user id>"}'      # or "group_id"; again changes nothing
curl $PSYCHE/ai/v1/admin/grants?model=big-model -H "Authorization: Bearer $SERVICE_KEY"
curl -X DELETE $PSYCHE/ai/v1/admin/grants/<grant id> -H "Authorization: Bearer $SERVICE_KEY"
```

### Rate limits

Requests and tokens a minute, for the project (every call counts), one key, each signed-in user, one
user or a group, named the way a budget is:

```sh
curl -X POST $PSYCHE/ai/v1/admin/limits -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"name": "ci", "key_id": "<key id>", "requests_per_minute": 60, "tokens_per_minute": 100000}'
```

They are token buckets in memory, refilled continuously. A call takes one request and its token
bound (the same worst case a budget reserves) from every limit on it, and gives back what it did
not use when it ends. Over a limit, it is refused with 429, the code `rate_limit_exceeded`, its
`scope` as for a budget, a `retry-after` and a sentence saying which limit; a call whose bound is more than a limit's whole
minute is refused without a `retry-after`, since waiting would not help. Every response to a call
a limit applies to carries OpenAI's `x-ratelimit-limit-*`, `-remaining-*` and `-reset-*` headers
for requests and tokens, from the tightest limit. A limit that is not changed keeps its bucket
when the table is reloaded; a restart starts every bucket full. A limit for every user keeps a
bucket per user, dropped once it has filled again, so idle users cost nothing.

### Signed-in users

An app's users can call models straight from the browser: the anon key in `apikey` and the user's
own token (the project's JWT, `role: authenticated`, the user's id in `sub`) as the Bearer token,
exactly as the data API takes them, with no backend in between. Because that door is open to the
world, **Psyche takes no such call until the project has a hard budget of its own and a hard budget
for every user** (`"every_user": true`), and refuses with a sentence saying which is missing:

```sh
curl -X POST $PSYCHE/ai/v1/admin/budgets -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"name": "project", "amount": 200, "period": "month"}'
curl -X POST $PSYCHE/ai/v1/admin/budgets -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"name": "each user", "amount": 0.50, "period": "day", "every_user": true}'
```

An every-user budget or limit gives each user one of their own. One that names a `user_id` replaces
the every-user ones for that user, to give someone more or less. A **group** is a team inside the
app, whose members spend from one budget together; a user is in one group at most:

```sh
curl -X POST $PSYCHE/ai/v1/admin/groups -H "Authorization: Bearer $SERVICE_KEY" -d '{"name": "acme"}'
curl -X PUT $PSYCHE/ai/v1/admin/members/<user id> -H "Authorization: Bearer $SERVICE_KEY" \
  -d '{"group_id": "<group id>"}'           # DELETE the same path takes them out
```

A key with an `owner` counts against its owner's budgets, limits and group too, so a user's
allowance follows them from the browser to a script. The request log and the daily totals name the
user and the group (`user_id`, `group_id`).

**Owners read their own rows.** Through RLS, a signed-in user reads their own keys (never the hash),
calls, daily totals, membership and group, and the budgets and limits that apply to them, so an app
can show "your AI usage" with the data API and no code of its own. The policies read the caller from
`request.jwt.claims`, so they need nothing but Postgres; the grants go to the signed-in role
(`authenticated`, or `snout_member`) if it exists when the schema is made.

### Prices

A call's cost is the tokens the provider reported at the model's price. The price comes from the
model's `price` (in the providers file, or on its row), in US dollars per million tokens as
providers publish them:

```json
{"name": "sonnet", "provider": "bedrock", "upstream": "us.anthropic.claude-sonnet-5-5",
 "price": {"input": 2.2, "output": 11, "cache_read": 0.11, "cache_write": 2.75}}
```

`cache_read` and `cache_write` default to the input price; `request` adds a fee per call in dollars;
`web_search` adds a fee per web search in dollars (0.01, Anthropic's rate, on an Anthropic model that
names none, and a budget reserves the most a call's `max_uses` allow, or 10 searches if it names none);
`long_context: {"above": 272000, "input": …, "output": …}` is the second tier some models have,
charged for the whole call once the prompt is longer than `above`. Without a `price`, Psyche looks the
model up in the catalogue it ships ([`catalogue/models.json`](catalogue/models.json)), matched on the
provider's kind, its region (Bedrock) or host (the others), and the upstream id, since all three
change the price: a `us.` inference profile costs 10% more than a `global.` one. Today the catalogue
holds the Bedrock models Psyche has been run against, in `us-west-2`, from the AWS Price List API
(GPT-5.6 Luna, which that list does not carry, at the rate it is billed at in production), with the
date they were checked. A model priced by neither still works: its calls are logged with
no cost, and Psyche names it in a warning at start. Costs are kept exact to the picodollar, so a
sum of a million small calls does not drift.

### The request log

With `DATABASE_URL` set, Psyche makes a `psyche` schema in that database at start (migrations in
`migrations/`, each recorded with its hash, so a changed file is refused rather than run again) and
keeps one row per call in `psyche.requests`: the same fields as above, the cost as a `numeric` in
dollars (null when the call was not counted or its model has no price), never a prompt or a reply.
`psyche.usage_daily` holds each day's totals per operation, model and provider, cost included, and
`unpriced`, the calls missing from that cost. Neither is granted
to any other role, and row-level security is on for both.

No call waits for the database. A finished call is handed to a task of its own, which writes what
it holds as one `COPY` every 500 ms or every 1,000 rows, whichever comes first, with the day's
totals in the same transaction. **What a crash can lose is what that task held**: under load about
a thousand rows (killed with `kill -9` at 70,000 calls a second, 1,268 of 159,550 were lost), at low
traffic half a second of calls. A clean stop (SIGTERM) writes everything. If the database cannot be
reached the rows are held and written once it can, up to 100,000; past that the oldest are dropped
and the number is logged.

The rows are partitioned by day (UTC). Psyche makes the partitions from yesterday to two days ahead
and drops those older than `PSYCHE_LOG_RETENTION_DAYS`, so an expired day is one `DROP TABLE`. Tested
on Postgres 18.

## Building and testing

`bash scripts/dev.sh cargo test -p snout-psyche` (in the stack's container) or
`cargo test -p snout-psyche`. The tests run against a fake provider on 127.0.0.1
(`src/fake.rs`, OpenAI's API, Anthropic's and Bedrock's, which checks each SigV4 signature
against the request as it arrived) and never spend a token. The signer is pinned against
signatures botocore made for the same requests. `bash tests/db.sh` runs the same suite with a
throwaway Postgres 18 beside it, which the request log's tests need (they skip without it).
`bash tests/crash.sh` stops a release Psyche under load, once with SIGTERM and twice with `kill -9`,
and checks what the request log kept: every answered call on a clean stop, and after a kill no
more lost than two batches (2,000 rows) and the calls in flight.

## License

Apache-2.0.
