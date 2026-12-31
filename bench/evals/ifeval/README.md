# IFEval checker (vendored)

Source: `instruction_following_eval/` from https://github.com/google-research/google-research
(IFEval, Zhou et al. 2023, "Instruction-Following Evaluation for Large Language Models").

- `instruction_following_eval/*.py`: the IFEval instruction checkers. Copyright The Google Research Authors.
- `input_data.jsonl`: the 541 IFEval prompts from the same repository.

License: Apache License 2.0, see `LICENSE` in this folder and the header of each file.
This license covers only this folder; it does not change the license of the rest of the repository.

`bench/evals/run_evals.py` imports the checkers from here. Install their dependencies with
`pip install -r requirements-evals.txt`.
