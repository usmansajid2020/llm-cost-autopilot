# llm-cost-autopilot

A self-hosted LLM cost routing gateway core. It classifies each request by
complexity, routes it to the cheapest model tier that fits, serves repeats
from cache, enforces per-team budgets, and checks routed quality against an
always-premium baseline on a built-in evaluation set.

Most LLM traffic is not hard: lookups, translations, short drafts, and
routine explanations do not need a frontier model, and repeated questions
do not need a model call at all. This project is the routing layer that
acts on that, with the accounting to prove what it saved and a quality
guard to show what it cost in answer quality.

The bundled providers are deterministic demo providers with demo pricing,
so the full pipeline runs locally with no API key and no network access.
All savings and quality numbers below come from running the demo on those
simulated providers; they are simulation results, not measurements of any
real model.

## Quickstart

Requires Python 3.10+. No third-party dependencies.

```bash
python3 -m llm_cost_autopilot demo
python3 -m llm_cost_autopilot eval
python3 -m llm_cost_autopilot eval --format json --max-quality-drop 10 --min-savings 50
python3 -m llm_cost_autopilot classify "Write a Python function to parse a CSV file"
python3 -m llm_cost_autopilot tiers
python3 -m llm_cost_autopilot prices init --output prices.json
python3 -m llm_cost_autopilot demo --prices prices.json
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

## Demo output

`python3 -m llm_cost_autopilot demo` runs a 14-request workload across
three teams (simple lookups, moderate explanations, complex code and
design work, one exact repeat, one reworded repeat) and reports:

```
Savings vs always-premium (no cache):
  requests:        14
  routed cost:     $0.003140
  premium cost:    $0.008760
  saved:           $0.005620 (64.2%)

Cache:
  exact hits:      1
  similarity hits: 1
  misses:          12
  hit rate:        14.3%

Quality guard (built-in eval set, routed vs always-premium):
  routed quality:  80.8%
  premium quality: 89.2%
  quality delta:   -8.3 points
  eval saving:     61.5% ($0.001898 vs $0.004925)
```

The quality delta is the point of the guard: routing saves roughly
three-fifths of the simulated cost on the eval set while giving up
8.3 points of keyword-coverage quality, mostly on cases the classifier
under-routes (a SQL query sent to the standard tier, an email draft sent
to economy). Tightening the routing table trades some saving back for
quality, and the eval makes that trade measurable before it ships.

## Quality gate in CI

`eval` doubles as a CI gate so a routing change cannot silently trade
away too much quality or stop saving money:

```bash
# Fail the build if routed quality falls more than 10 points below
# always-premium, or the saving drops under 50%.
python3 -m llm_cost_autopilot eval --max-quality-drop 10 --min-savings 50
```

Both thresholds are optional and independent. When a threshold is
breached the command prints the reason to stderr and exits with status
1 (invalid threshold values exit with status 2, as usual for argparse).
`--format json` emits the per-case results, summary, and gate outcome
as JSON on stdout — gate failures still go to stderr, so stdout stays
parseable for dashboards and trend tracking. The same check is
available in code as `check_quality_gate(report, ...)` in
`llm_cost_autopilot.evals`.

## Architecture

```
request ──> classify ──> cache lookup ──hit──> cached answer (cost $0)
                │              │ miss
                │              v
                │        budget check ──over──> downgrade or reject
                │              │ fits
                v              v
           routing table ──> tier provider ──> answer + cost accounting
```

| Component | Module | Responsibility |
|---|---|---|
| Classifier | `classifier.py` | Heuristic complexity score (length, code/maths/reasoning keywords, multi-part structure) with auditable reasons |
| Providers | `providers.py` | Model tiers; deterministic simulated answers whose quality varies by tier and task difficulty |
| Pricing | `pricing.py` | Configurable per-model price tables (JSON, partial overrides over demo pricing, cached-input prices, strict validation) |
| Cache | `cache.py` | Exact match on the normalised prompt plus token-set Jaccard similarity; prompts with different numbers never similarity-match |
| Budgets | `budgets.py` | Per-team spend limits with `reject` or `downgrade` enforcement |
| Gateway | `router.py` | Orchestrates classify → cache → budget → provider; records actual cost and the always-premium counterfactual per request |
| Quality guard | `evals.py` | Built-in eval set scored by expected-keyword coverage, routed vs always-premium; savings reporting |

### Routing table and demo pricing

| Complexity | Tier | Model | Input $/1M tokens | Output $/1M tokens |
|---|---|---|---|---|
| simple | economy | demo-economy-1 | 0.20 | 0.60 |
| moderate | standard | demo-standard-1 | 1.00 | 3.00 |
| complex | premium | demo-premium-1 | 5.00 | 15.00 |

Prices are demo pricing in the range of published small / mid-size /
frontier model prices; they do not correspond to a specific vendor model.
The routing table is configurable per complexity level.

### Configurable price tables

Plug in the prices you actually pay instead of the demo pricing. A
price table is a JSON file; every field is optional and missing tiers
or fields fall back to the bundled demo values, so repricing one model
is a three-line file:

```json
{
  "tiers": {
    "economy": {
      "model": "my-small-model",
      "input_per_million": 0.15,
      "output_per_million": 0.60,
      "cached_input_per_million": 0.075
    },
    "premium": {"input_per_million": 3.00, "output_per_million": 15.00}
  }
}
```

Per tier you can set `model`, `input_per_million`,
`output_per_million`, `cached_input_per_million` (discounted price
for cached input tokens; omit it and cached input bills at the normal
input price), `quality` (0-1, used by the demo provider simulation),
and `description`. All prices are USD per million tokens. Unknown
tiers or fields are rejected, so a typo fails loudly instead of
silently keeping demo prices; negative or non-finite prices are
rejected too.

```bash
python3 -m llm_cost_autopilot prices init --output prices.json  # editable example
python3 -m llm_cost_autopilot prices validate --prices prices.json
python3 -m llm_cost_autopilot prices show --prices prices.json --format json
python3 -m llm_cost_autopilot demo --prices prices.json
python3 -m llm_cost_autopilot eval --prices prices.json --min-savings 50
python3 -m llm_cost_autopilot tiers --prices prices.json
```

`prices init` refuses to overwrite an existing file without `--force`.
An invalid price file exits with status 2 and a clear error. A fuller
example lives in `examples/prices.example.json`. In code:
`load_price_table(path)` / `price_table_from_dict(data)` in
`llm_cost_autopilot.pricing`, then pass the result as
`Gateway(price_table=...)` or `run_quality_eval(price_table=...)`;
cost accounting, budget estimates, the always-premium counterfactual,
and the quality-gate savings all use your prices.

### Library use

```python
from llm_cost_autopilot.budgets import BudgetManager
from llm_cost_autopilot.cache import ResponseCache
from llm_cost_autopilot.router import Gateway

budgets = BudgetManager(default_limit_usd=50.0)
budgets.add_team("support", limit_usd=20.0, enforcement="downgrade")
budgets.add_team("engineering", limit_usd=100.0, enforcement="reject")

gateway = Gateway(cache=ResponseCache(similarity_threshold=0.85),
                  budgets=budgets)

result = gateway.complete("What is the capital of France?", team="support")
print(result.tier_name, result.cost_usd, result.answer)
print(result.classification.level, result.classification.reasons)
```

Budget enforcement uses a pre-call estimate (input tokens plus a generous
expected output length per complexity level), so a request is downgraded
or rejected before money is spent; actual spend is recorded after the
call. Cache hits cost nothing and do not touch the team budget.

## Limitations

- Demo providers simulate answers; they do not call a real model. Real
  provider adapters behind the same tier interface are future work, and
  simulated savings will not match savings on real traffic.
- Classification is heuristic. Short but hard prompts can be under-routed
  and long but easy ones over-routed; the quality guard exists to catch
  the first case, per-request cost accounting exposes the second.
- Similarity caching uses token-set Jaccard, not embeddings. It catches
  rewordings and reordering but can match prompts that differ in ways
  that matter; the numeric-token guard covers one common failure mode,
  not all of them. The threshold needs tuning per workload.
- State (cache, budgets, spend) is in-memory and single-process, with no
  persistence, authentication, or per-period budget resets.
- Token counts use a four-characters-per-token estimate, not a real
  tokenizer, so cost figures are approximations.
- Keyword-coverage scoring is a coarse quality proxy. It is useful for
  regression detection on a fixed eval set, not as a general measure of
  answer quality.

## Roadmap

- Provider adapters for real model APIs behind the tier interface.
- Persistent cache and budget store with per-period resets.
- Embedding-based similarity cache as an alternative to Jaccard.
- HTTP gateway mode with request logging and per-team API keys.
- Configurable routing policies (latency caps, provider allow-lists,
  quality floors that force a minimum tier per team).
- Learned classifier trained on logged routing outcomes and eval scores.

## Licence

MIT. See [LICENSE](LICENSE).
