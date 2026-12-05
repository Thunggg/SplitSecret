import importlib

MODULES = [
    "splitsecret",
    "splitsecret.cli",
    "splitsecret.threat_model",
    "splitsecret.data.schemas",
    "splitsecret.data.synthetic",
    "splitsecret.data.fixtures",
    "splitsecret.data.adapters",
    "splitsecret.data.splits",
    "splitsecret.methods.support",
    "splitsecret.methods.ledger",
    "splitsecret.methods.canonicalize",
    "splitsecret.attacks.decomposition",
    "splitsecret.baselines.base",
    "splitsecret.baselines.controls",
    "splitsecret.baselines.dummy",
    "splitsecret.baselines.external_wrappers",
    "splitsecret.metrics.metrics",
    "splitsecret.metrics.statistics",
    "splitsecret.experiments.evaluator",
    "splitsecret.experiments.aggregate",
    "splitsecret.experiments.export_paper_data",
    "splitsecret.experiments.runner",
    "splitsecret.experiments.run_rq1",
    "splitsecret.experiments.run_rq2",
    "splitsecret.experiments.run_rq3",
    "splitsecret.experiments.run_ablation",
    "splitsecret.experiments.run_sensitivity",
    "splitsecret.experiments.plot_previews",
    "splitsecret.experiments.paper_export",
    "splitsecret.utils.seeding",
    "splitsecret.utils.io",
    "splitsecret.utils.provenance",
    "splitsecret.utils.validation",
    "splitsecret.utils.config",
]


def test_all_modules_import() -> None:
    for name in MODULES:
        importlib.import_module(name)
