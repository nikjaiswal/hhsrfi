# Cross-model replication artifacts

`output/cross_model/` contains 446 saved second-model code records and comparison
outputs against the primary **Claude Sonnet 4.6** codes. The saved rows do not
contain model/provider metadata, and no run manifest was retained. Their model
provenance therefore must be established independently or the extraction must
be rerun before these artifacts are attributed to GPT-4o or another model.

No verifiable GPT-5 full-corpus extraction artifacts are retained in this
repository, so a GPT-5 full-corpus result should not be cited.

To regenerate any of these: `python run_replication.py --help`
(supports --provider openai|gemini|anthropic, --validation-sample, resume).
New runs save provider, model, prompt hashes, schema hash, and extraction time
in both a run manifest and each JSONL row. `--analyze-only` uses only that saved
metadata and labels legacy rows without it as an unverified second-model run.
