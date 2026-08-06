# Cross-model replication artifacts

`output/cross_model/` contains the executed FULL-CORPUS run with **GPT-4o**
(all 446 comments; see REPLICATION_SUMMARY.txt header). This is the run behind
the corpus-level sensitivity numbers reported in the manuscript.

The **GPT-5** results reported in the manuscript comprise:
- the n=100 validation-sample four-way reliability table (mean position kappa
  0.55 vs Claude 0.77; human-human 0.87), and
- an earlier GPT-5 full-corpus run whose raw codes were lost to a Colab
  runtime reset before Drive persistence was added (summary statistics were
  captured and are quoted in the manuscript; agreement statistics were
  near-identical to GPT-4o: mean position kappa 0.590 vs 0.589).

To regenerate any of these: `python run_replication.py --help`
(supports --provider openai|gemini|anthropic, --validation-sample, resume).
