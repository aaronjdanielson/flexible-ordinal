# Test fixtures

| File | Contents | Used by |
| --- | --- | --- |
| `v1_checkpoint.pt` | A prediction checkpoint written by v0.1.0 (checkpoint format 1) | `test_heads_losses.py::test_version_one_checkpoint_migrates_and_reproduces_saved_predictions` |
| `v1_reference.npz` | Inputs `X`, category order `classes`, and the log probabilities v0.1.0 produced for them | the same test |

These are frozen artifacts from an older release. They verify that `load()` migrates
format-1 checkpoints. Do not regenerate them with the current code: a fixture
written by the current release would no longer test the migration.
