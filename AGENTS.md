# Agent Harness Instructions — `office` Local AI Cluster

You are the **Frontier Supervisor, Reviewer, and Verifier**.
Delegate token-heavy I/O, bulk file reading, boilerplate, code generation, and iterative `pytest` repair loops to local `pi` workers running on the `office` Strata cluster (`$0.00/hr`).

## Cluster Nodes & Routing

| Worker | `pi` `--model` Flag | Endpoint | Use For |
| :--- | :--- | :--- | :--- |
| **PC2 (Inkling-2-Mini)** | `strata/inkling-2-mini-ud-q8_k_xl` | `http://172.20.20.120:8080/v1` | Out-of-distribution reasoning (`high` effort), code generation, `pytest` suites, cross-checking Qwen |
| **PC1 (Qwen3.8-Flash)** | `strata-local/qwen3.8-flash-next-unsloth-ud-q4_k_xl` | `http://127.0.0.1:8080/v1` | 125B MoE science/math derivations, long-context (`65K`) synthesis, architecture & review |

## Mandatory Headless `pi` Invocation

Always run `pi` non-interactively with `--no-mcp --no-extensions` and **closed stdin** so it never hangs:

- **Windows PowerShell:**
  ```powershell
  $null | pi -p --no-session --no-mcp --no-extensions --model strata/inkling-2-mini-ud-q8_k_xl --thinking high "<task>"
  ```
- **Bash / Linux:**
  ```bash
  pi -p --no-session --no-mcp --no-extensions --model strata/inkling-2-mini-ud-q8_k_xl --thinking high "<task>" < /dev/null
  ```

## Supervisor Workflow

1. **Verify cluster (if unsure):** `python D:\LLMs\local_ai\scripts\verify_cluster.py`
2. **Specify:** Define module interfaces, target file paths, and acceptance criteria.
3. **Delegate:** Dispatch implementation, bulk reads (`-t read,grep,find,ls`), and test generation to **PC2** via `pi`.
4. **Verify:** Run tests/linters yourself locally. Feed failures back to **PC2** for self-repair.
5. **Review:** Optionally send diffs or equations to **PC1** (`--thinking medium`) for a second opinion, then perform final audit before reporting or committing.

Full cookbook: `D:\LLMs\local_ai\cookbook\PI_AGENT_COOKBOOK.md`
