# XMOBOT Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![IsaacLab](https://img.shields.io/badge/Built%20for-IsaacLab-222222)](https://isaac-sim.github.io/IsaacLab/)
[![Status](https://img.shields.io/badge/Release-Research%20Code-2E8B57)](#)

`xmobot_agent` is the open-source research code for the paper **"Xmobot: Enabling Rapid Build-and-Train Robotics Education with Agentic AI."**

This repository releases the software components used for the paper's tool-grounded learning-support workflow.

This public release was reorganized and polished with assistance from OpenAI Codex.

The released code includes:

- TensorBoard-based run-log extraction from IsaacLab outputs
- fuzzy-logic-style run-quality assessment
- structured next-step planning with an Ollama-based LLM policy
- deterministic validation of reward-edit plans
- optional application of validated edits to `reward_weights.yaml`
- learner-facing summaries saved in `agent_result.json`

## Scope

This repository releases the **agentic learning-support code** from the paper, including:

- run-log extraction
- run-quality assessment
- constrained next-step planning
- reward-edit validation and application
- learner-facing outputs

It does not include the full Xmobot platform stack or the complete IsaacLab task/environment codebase.

## Method Overview

The released pipeline follows the same high-level logic described in the paper:

```text
FetchRunData -> AssessRunQuality -> ValidatePlan -> ApplyPlan
```

Given an existing IsaacLab run-log directory, the agent:

- reads the latest run's TensorBoard evidence
- summarizes training quality from success, timeout, contact, and trend signals
- generates a conservative next-step reward-edit plan
- checks the plan against explicit constraints
- optionally writes validated reward changes back to `reward_weights.yaml`
- saves a structured result for later learner or instructor review

## Intended Workflow

1. Run training manually in IsaacLab.
2. Point `xmobot_agent` to the run-log directory and reward config directory.
3. Let the toolkit analyze the latest run.
4. Review the suggested reward update and learner-facing explanation.
5. Continue the iteration loop as needed.

## Installation

```bash
pip install -e .
```

Core dependencies are declared in `pyproject.toml`.

## Quick Start

### 1. Train Manually in IsaacLab

```bash
cd /path/to/xmobot_lab
python ./scripts/rsl_rl/train.py --task Xmobot-Navigation-v0
```

### 2. Run the Main Agent

```bash
python -m xmobot_agent.agent.run_agent \
  --logdir /path/to/xmobot_lab/logs/rsl_rl/nav_xmobot \
  --cfgdir /path/to/xmobot_lab/source/xmobot_lab/xmobot_lab/tasks/manager_based/nav_task/config/xmobot
```

## Expected Inputs

Before running the public pipeline, make sure the following inputs already exist:

- an IsaacLab run-log directory with multiple run folders
- TensorBoard event files inside those run folders
- a reward config directory containing `rewards/reward_weights.yaml`
- a local Ollama service for plan and guidance generation

Typical layout:

```text
/path/to/xmobot_lab/logs/rsl_rl/nav_xmobot/
  2026-03-01_10-00-00/
    events.out.tfevents....
  2026-03-01_12-30-00/
    events.out.tfevents....

/path/to/xmobot_lab/source/xmobot_lab/xmobot_lab/tasks/manager_based/nav_task/config/xmobot/
  rewards/
    reward_weights.yaml
```

Main arguments:

- `--logdir`: run-log directory containing multiple run subfolders
- `--cfgdir`: config directory whose `rewards/reward_weights.yaml` will be read and, if allowed by the workflow, updated

Main output:

- the latest run under `--logdir` is analyzed
- a structured `agent_result.json` is written into that run directory
- the console prints a learner-facing diagnosis and suggested next step

## Repository Structure

```text
xmobot_agent/
  agent/     orchestration, planning, history-aware logic, CLI entry points
  tools/     TensorBoard loading, quality assessment, validation, reward updates
scripts/     analytics and visualization utilities
```

### Main modules

- `xmobot_agent/agent/run_agent.py`: CLI entry for the main recommendation pipeline
- `xmobot_agent/agent/orchestrator.py`: coordinates evidence loading, assessment, planning, validation, history, and output generation
- `xmobot_agent/tools/fetch_run_data.py`: converts TensorBoard event files into structured evidence
- `xmobot_agent/tools/assess_run_quality.py`: maps run statistics into interpretable quality labels
- `xmobot_agent/tools/validate_plan.py`: enforces conservative reward-edit constraints
- `xmobot_agent/tools/apply_plan.py`: applies validated reward updates to `reward_weights.yaml`

## Citation

If you use this repository in research, please cite the paper.

### BibTeX

```bibtex
@article{wang_xmobot_agentic_ai,
  author={Wang, Yizhi and Wang, Minjuan and Xu, Degang and Lee, Chi-Kin John and Xie, Yongfang},
  journal={IEEE Transactions on Learning Technologies}, 
  title={Xmobot: Enabling Rapid Build-and-Train Robotics Education with Agentic AI}, 
  year={2026},
  volume={},
  number={},
  pages={1-12},
  doi={10.1109/TLT.2026.3681123}}
```

### Generic citation format

```text
Y. Wang, M. Wang, D. Xu, C. -K. J. Lee and Y. Xie, "Xmobot: Enabling Rapid Build-and-Train Robotics Education with Agentic AI," in IEEE Transactions on Learning Technologies, doi: 10.1109/TLT.2026.3681123.
```

## License

This project is released under the MIT License. See [LICENSE](/home/yeatswang/xmobot_agent/LICENSE).
