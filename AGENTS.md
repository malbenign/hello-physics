# AGENTS.md

Guidance for AI agents working in this repository.

## What this project is

A deliberately small 2D physics engine ("hello, world" for engines) plus a
macroquad demo. Two threads: the engine owns all simulation state, the app owns
input and drawing. They never share memory — they talk only through the channels
in `src/messages.rs` (commands in, snapshots out).

## Layout

| Path                      | Layer    | Owns                                              |
| ------------------------- | -------- | ------------------------------------------------- |
| `src/engine/`             | engine   | All physics state; runs on its own thread at 60 Hz |
| `src/engine/world.rs`     | engine   | The arena, the step, contacts, and bounds          |
| `src/engine/band.rs`      | engine   | The band relation and its tension law              |
| `src/messages.rs`         | contract | `Command`, `Snapshot`, `EntityId`, `Shape`          |
| `src/controller/`         | app      | Input state machine; gesture semantics             |
| `src/controller/mod.rs`   | app      | Gesture routing; turns input into commands         |
| `src/renderer.rs`         | app      | Frame loop, interpolation, modal overlays          |
| `src/main.rs`             | wiring   | Channels, thread spawn, clean shutdown             |

The `engine` module must not depend on `controller` or `renderer`. The engine
does not know what a mouse is. Selection, aiming, and all gesture semantics
are app-side knowledge; the engine publishes state and resolves handles.

## Commit conventions

Follow the shape of the existing history (`git log`):

```
<type>: <lowercase imperative subject, one line>

ENGINE (<subsystem>):
<what changed and why>

APP (<subsystem>):
<what changed and why>

CONTRACT (messages.rs):
<what changed, or "Unchanged">
```

- **Subjects** are short, lowercase, imperative, and prefixed with a type —
  `feat:`, `fix:`, or `refactor (app):`. Keep the whole subject to one line.
- **Bodies are split per component**, one paragraph per affected layer, each
  headed with its component label: `ENGINE (simulation):`, `APP (the demo):`,
  `CONTRACT (messages.rs):`. Subsystem names in parentheses should be
  specific when a component got several independent changes — `APP (pick):`,
  `APP (help):` — so the reader can map a paragraph to a file.
- **Keep each paragraph to two or three sentences.** This is a real constraint,
  not a suggestion: the value of a commit body here is the *why*, and a
  paragraph long enough to need a line break has usually started retelling the
  diff. Prefer one sentence on the reason and one or two on the consequence.
- Say "Unchanged" for a component that was untouched rather than omitting it,
  so a reader can tell the boundary was considered and not overlooked.
- Prose is written as sentences, not fragments, and the codebase's habit of
  em-dash-heavy commentary does not carry over into commit messages.

Use the repo's own voice: explain the tradeoff that justified the change
(why Ctrl was replaced, why help does not suspend input), not a listing of the
edits.

## Commit scope: engine and app separately

**When a change touches both the engine and the app, split it into two
commits whenever possible** — one for engine-side changes, one for
app-side changes. Engine work is a behaviour change to the simulation; app work
is a change to how a human drives it. They are different claims, and reviewing
them together hides which half of the system actually changed.

Suggested order, engine first, so the app commit can rely on the contract
already existing:

1. `src/engine/` changes, plus any `messages.rs` changes they require.
2. `src/controller/` / `renderer.rs` / `main.rs` changes.

A contract-only change that both sides need lands on its own, or with the
engine commit — never split across both.

Do not split when the change is genuinely one decision that cannot stand alone:
renaming a field used by both sides, or a fix that would leave the tree broken
at the first commit. The test is whether the intermediate commit still builds
and passes tests. If it does not, keep them together and explain why in the
message.

## Verification

Before committing, run:

```sh
cargo build
cargo test          # 92 tests
cargo clippy --all-targets
```

All three must be clean — no new warnings. Tests live alongside the code in
`#[cfg(test)]` modules; the engine and pick routines are unit-tested there
because neither is observable without a window.

## Things that are easy to get wrong

- **Generations.** A body's slot is recycled but its generation is only bumped
  when `spawn` reuses it (see `World::spawn` in `engine/world.rs`). A stale `EntityId` must fail to resolve rather than
  address the slot's new occupant. Despawn and Clear leave generations alone on
  purpose; do not "fix" this by bumping them.
- **The renderer draws one tick behind** the engine and interpolates. Anything
  read straight off the latest snapshot will stutter.
- **Modal state lives on the app side, not the engine.** The clear
  confirmation and the help overlay are app-side; the engine sees at most one
  command (`Pause`/`Resume`). Keep it that way.
- **Measure before laying out.** Overlays compute their box from
  `measure_text` and clamp into the window; hardcoded sizes assume a window
  size and silently clip. The hint bar that this repo replaced was ~1610px wide
  on a ~1024px window.