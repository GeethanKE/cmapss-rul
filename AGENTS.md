Keep raw NASA files and model checkpoints outside Git. Do not mix engines across splits.
Use CPU training with a fixed seed. Test all four subsets, score uncapped test labels,
and check model export and HTTP parity at absolute tolerance 1e-8 cycles.
Never run load tests against external systems.
