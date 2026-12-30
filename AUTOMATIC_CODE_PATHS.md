# Automatic Python code paths

Implements an opt-in first integration for issue #7:
https://github.com/microsoft/MetaEase/issues/7

## Knapsack

Add `"automatic_code_paths": true` to the knapsack problem configuration JSON.
`KnapsackProblem.compute_heuristic_value()` then traces the actual
`greedy_knapsack()` call and returns its trace identifier in `code_path_num`.
All other result fields and the default legacy behaviour remain unchanged.
The setting must be present in the JSON loaded by `Problem`; no new command-line
flag or configuration-generator passthrough is provided by this change.

Do not mix legacy identifiers and traced identifiers in an experiment, reuse old
path caches after enabling tracing, or compare identifiers from different Python
versions or changed source. Re-run the experiment with a consistent configuration.

## New Python heuristics

From a module under `src`, import `automatic_code_path` from `code_paths` and
decorate a synchronous function returning the usual heuristic result dictionary.
The decorator replaces only `code_path_num` in a copy of that dictionary.
Alternatively, call `result, path_id = run_with_code_path(function, *args, **kwargs)`
to adapt an existing tuple-returning heuristic, as knapsack does.

## Meaning and limits

- The identifier represents ordered executed Python opcodes, calls, returns and
  exception events in the target function's source file, including Python helpers
  in that file. One-line branches and loop iterations can therefore differ even
  when their outputs match.
- SHA-256 summarizes the stream; collisions are possible. This is neither a
  uniqueness proof nor a symbolic path constraint.
- Absolute checkout paths, argument values and local variable values are not
  stored. Interpreter version and code identity are part of the identifier.
- Calls in other source files, native solver/library internals and other threads
  are outside the trace. Threads started by a heuristic are not observed. Matching
  identifiers do not establish equivalence of unobserved operations.
- This does not equate Python traces with KLEE's generated C paths. Existing
  problem-specific KLEE path-exclusion logic is unchanged.
- Opcode tracing has runtime overhead and can substantially slow hot loops.
  It is deliberately opt-in; no speedup or paper-result reproduction is claimed.
- Existing debugger/coverage traces are rejected, not overwritten. Generators,
  async functions and native callables are rejected because their execution does
  not fit the synchronous tracing lifetime. Nested tracing is also rejected.
- Tracing uses the current thread only, restores its prior trace in `finally`,
  and propagates the original heuristic exception.

## Validation

From the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests use only the standard library. The knapsack adapter test executes the
actual upstream heuristic and adapter function ASTs without importing unrelated
solver/ML dependencies. This verifies the adapter and result contract, but does
not replace a complete experiment with OR-Tools, Gurobi and KLEE installed.
