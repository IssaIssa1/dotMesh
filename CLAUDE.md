# CLAUDE.md

## Use a git worktree for every request

Several sessions often work on this repo at the same time. Do each request in its own git worktree so no session blocks another or overwrites its uncommitted changes.

### Rules

- Leave the main checkout (`/Users/yakub28/vibe/hack/dotMesh`, branch `main`) alone. Don't edit files, switch branches or stash there.
- Each new request gets its own worktree and branch. Use the `EnterWorktree` tool, or create one by hand:

  ```bash
  git worktree add .claude/worktrees/<short-name> -b <short-name> main
  cd .claude/worktrees/<short-name>
  ```

- Name the branch after the task, for example `fix-hull-normals` or `viewer-zoom`.
- Commit in the worktree. Merge or open a PR from that branch. Never commit straight to `main`.
- When the work is merged or dropped, remove the worktree:

  ```bash
  git worktree remove .claude/worktrees/<short-name>
  git branch -d <short-name>
  ```

- To see which worktrees exist, run `git worktree list`.

### Setting up a new worktree

Git doesn't copy ignored files into a worktree, so a new worktree is missing these:

- `.env`: link it from the main checkout with `ln -s ../../../.env .env`. Never commit it.
- `.venv`: reuse the main one with `source ../../../.venv/bin/activate`. If the task changes `requirements.txt`, make a separate venv for that worktree instead.
- `runs/` and `.cache/`: each worktree creates its own. Pipeline output stays separate, so runs don't overwrite each other.

### Exceptions

Read-only requests don't need a worktree. That covers questions, explanations and code review where no files change.

## Tests

Don't write many tests. Add a test only for a behaviour that matters and isn't covered yet, a few per change at most. Extend an existing test before adding a new one, and avoid large parametrized grids.
