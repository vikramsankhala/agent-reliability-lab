"""One evaluation, many tools: the lab's benchmark and scorers run through evaluation platforms.

`common.py` defines the cases and the scorers once, with no third-party dependency. Each
adapter maps them onto one tool's own objects and reads that tool's per-case results back:

  deepeval_adapter.py   DeepEval (open source): LLMTestCase + custom BaseMetric
  mlflow_adapter.py     MLflow 3 (open source): mlflow.genai.evaluate + @scorer
  braintrust_adapter.py Braintrust (commercial; MIT-licensed SDK): Eval + scorer functions
  strands_adapter.py    AWS Strands Evals (open-source SDK from AWS): Case + Experiment + Evaluator
  maxim_adapter.py      Maxim AI (commercial): BaseEvaluator + a test-run builder

    pip install -e ".[platforms]"
    python -m arlab.platforms        # run every installed tool, check parity with the lab's grader
"""
