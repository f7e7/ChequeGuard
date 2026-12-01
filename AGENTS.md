# ChequeGuard project instructions

These rules apply to every future task and development stage in this repository.
Remote: `https://github.com/f7e7/ChequeGuard.git`. Primary branch: `main`.

## Before each task

1. Confirm the project root, current branch and `git status`, including untracked files.
2. Preserve all existing user changes. Inspect their scope before editing; do not silently
   stage, stash, overwrite, reset, clean or discard unrelated work.
3. Inspect remotes, then fetch `origin`. Compare the current branch with `origin/main`
   for ahead/behind/diverged state and inspect unexpected commits.
4. Synchronize safely before work when possible: fast-forward only on a clean,
   appropriate branch. Do not overwrite another branch or replace an unrelated remote.
5. If there are conflicts, divergence or unexpected changes, stop and report them
   before proceeding. Authentication/network failures must be reported honestly.

## After each completed prompt or stage

1. Run relevant tests and lightweight validation; fix failures where possible.
   Documentation-only work requires document/link/format checks, not model loading.
2. Update relevant documentation and inspect every changed file and `git diff`.
3. Check tracked/untracked/ignored files for secrets, credentials, personal information,
   real banking documents, private/generated datasets, model weights, caches,
   virtual environments, runtime databases, large files and temporary artifacts.
   Never commit those items. Preserve important source/config/tests/evaluation reports.
4. Stage only intended task files with explicit paths. Review the complete staging
   area with `git diff --cached`, its file list and whitespace checks before every commit.
   Do not include unrelated user changes without authorization.
5. Create a descriptive commit for the actual completed work after each prompt.
   Do not create an empty commit when there is no project change; report that case.
6. Push the completed commit to `origin/main` after every completed prompt/stage.
   If working on a different branch, integrate safely into main without overwriting
   existing branches; stop and report unexpected state rather than guessing.
7. Verify every push: inspect its result, fetch/check the remote main commit,
   confirm main tracks `origin/main`, and inspect final status and commit history.
   Report the commit hash, push status, checks and any remaining changes/issues.

## Non-negotiable safeguards

- Never force-push, including `--force-with-lease`, or use `git reset --hard` or
  other commands that discard user work. Preserve local and remote history.
- Use existing credential-manager/SSH authentication. Never put tokens/passwords
  in remote URLs, source, scripts, logs or command history.
- On a rejected push, inspect/fetch the cause and preserve the local commit;
  integrate only when safe. Stop for unexpected conflicts or changes.
- If authentication/network access fails, preserve any local commit, explain the
  manual action needed and state clearly that the push remains pending.
- Never claim tests, runtime compatibility, stage completion or a push succeeded
  without evidence. Document blockers and failed checks; do not hide failures.
- Do not begin another project stage unless the user requests it. Read the reports
  in `docs/` before design/implementation changes; retain their CPU-only, local-model
  and Docker-first constraints. Do not install packages/download models without scope.
