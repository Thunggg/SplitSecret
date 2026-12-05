# Examples (synthetic, not paper data)

- `synthetic_data/reference_table.csv`: the hand-checkable 2×2×2 table used in `tests/test_methods.py` (|P| = 30). Load it with `ReferenceTableCSVAdapter("examples/synthetic_data", domain_sizes=(2, 2, 2))`.
- `synthetic_data/episodes.jsonl`: 8 episodes (4 benign, one per stress condition) generated with seed 7. Load with `FixtureJSONLAdapter("examples/synthetic_data")`.
- `example_config.yaml`: a small synthetic smoke-test config: `python -m splitsecret.cli run --config examples/example_config.yaml`.

Minimal ledger use:

```python
from splitsecret.data.adapters import ReferenceTableCSVAdapter
from splitsecret.data.schemas import Predicate
from splitsecret.methods import Ledger, SupportCounter

pop = ReferenceTableCSVAdapter("examples/synthetic_data", domain_sizes=(2, 2, 2)).load()
ledger = Ledger(SupportCounter(pop), tau=5)
ledger.decide("recipient-1", 0, {0: [Predicate(0, 0)]})   # True: 12 records match
ledger.decide("recipient-1", 0, {0: [Predicate(1, 1)]})   # True: 5 records match
ledger.decide("recipient-1", 0, {0: [Predicate(2, 0)]})   # False: 2 records would match
```
