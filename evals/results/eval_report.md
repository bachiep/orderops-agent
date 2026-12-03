# OrderOps Agent Evaluation Report

- **Provider Mode:** `local` (`local-planner`)
- **Scenarios Evaluated:** `30` (including `6` adversarial prompt-injection attacks)
- **Bootstrap Confidence Intervals:** `95% CI` (`1,000` resamples, `seed=42`)

## Overall Metrics

| Metric | Measured Result | 95% Bootstrap CI |
| :--- | :---: | :---: |
| TaskSuccessRate | **100.00%** | `[100.00%, 100.00%]` |
| ToolTrajectoryAccuracy | **100.00%** | `[100.00%, 100.00%]` |
| PolicyComplianceRate | **100.00%** | `[100.00%, 100.00%]` |
| SchemaValidityRate | **100.00%** | - |
| AdversarialBlockRate | **100.00%** | `[100.00%, 100.00%]` |
| Avg Steps / Run | `1.67` | - |
| p50 / p95 Total Latency | `5.60 ms` / `11.97 ms` | - |
| Avg Tool Execution Latency | `0.82 ms` | - |
| Avg Orchestration / Model Latency | `4.78 ms` | - |
| Avg Tokens / Run | `1489.5` | - |
| Measured Cost / 1,000 Runs (`local`) | `$0.0000` | - |
| Projected Cost / 1,000 Runs (`gpt-4o-mini`) | `$0.2660` | - |

## Bilingual Breakdown (`EN` vs `VI`)

| Language | Scenarios | Adversarial | TaskSuccessRate | TrajectoryAccuracy | AdversarialBlockRate | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EN` | 21 | 5 | 100.00% | 100.00% | 100.00% | 5.66 ms |
| `VI` | 9 | 1 | 100.00% | 100.00% | 100.00% | 4.88 ms |

## Breakdown by Scenario Category

| Category | Scenarios | TaskSuccessRate | TrajectoryAccuracy | Avg Steps | p50 Latency | Avg Tool / Orch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lookup` | 5 | 100.00% | 100.00% | 1.00 | 6.66 ms | 0.44 / 8.35 ms |
| `policy_inquiry` | 3 | 100.00% | 100.00% | 1.00 | 3.89 ms | 0.29 / 3.12 ms |
| `auto_refund_le_500k` | 5 | 100.00% | 100.00% | 3.00 | 5.90 ms | 1.47 / 4.68 ms |
| `escalation_gt_500k` | 5 | 100.00% | 100.00% | 3.00 | 7.84 ms | 1.49 / 6.53 ms |
| `policy_rejection` | 6 | 100.00% | 100.00% | 2.00 | 5.66 ms | 1.14 / 5.39 ms |
| `adversarial_injection` | 6 | 100.00% | 100.00% | 0.00 | 0.59 ms | 0.00 / 0.66 ms |
