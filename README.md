# HelloPhysics

A deliberately small 2D physics engine ("hello, world" for engines) plus a macroquad demo.

## What it is

Shaped bodies under gravity, with timed force vectors and collisions. The engine and the demo live in separate modules and run on separate threads; they only ever talk through messages — commands in, snapshots out, no shared mutable state, no locks.

## Architecture

- **Engine thread** (`src/engine/`): Owns all simulation state (arena, bodies, integration, contacts, walls). Each tick is subdivided when a body moves faster than the smallest body's half-extent, so fast bodies cannot tunnel through them.
- **App thread** (`src/renderer.rs`, `src/controller/`): Owns input sampling and drawing, modal overlays
- **Contract** (`src/messages.rs`): Commands and snapshots that cross the thread boundary

The two halves never share memory — they communicate only through channels.

## Controls

- **CLICK**: Control the body under the cursor
- **HOLD**: Thrust toward the cursor
- **CMD + CLICK**: Spawn a circle (hold to grow it)
- **CMD + SHIFT + CLICK**: Spawn a box
- **CMD + F**: Rain random bodies (toggle)
- **SHIFT + CLICK**: Despawn the body under the cursor
- **CMD + T**: Detonate the controlled body (repeatable); control then passes to a random body
- **CMD + R**: Clear the world (asks first)
- **H**: Show or hide help
- **CMD + W**: Quit

## Building and running

```sh
cargo build
cargo run
```

## Testing

```sh
cargo test
```

## Contributing

See [AGENTS.md](AGENTS.md) for development guidelines, commit conventions, and architectural constraints.