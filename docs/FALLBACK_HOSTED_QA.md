# Hosted fallback validation

This QA branch validates the exact rule that the test role names from eligible Search evidence. It runs a real Studio server and worker on GitHub-hosted Windows, with generated synthetic input and a scripted role. It is not a live provider or production validation.

Check the `Verify exact fallback choice and one-shot scoring in Studio HTTP` step in the Windows Studio HTTP job. The QA matrix covers a legal exact choice, no unnecessary customer approval, typed customer restrictions, feedback to the role on an invalid choice, and no second final assessment on replay. This branch is for validation only; keep production changes and private data out of test artifacts.
