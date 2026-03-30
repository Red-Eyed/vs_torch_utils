# Coding Guidelines

## Typing

- All public and private APIs must be fully typed — no `Any`.
- When a third-party library doesn't expose a clean base type, use a `Protocol` or `TypeAlias` rather than falling back to `Any`.

## Configuration

- Every user-facing set of options must be a Pydantic `BaseModel`.
- Use `ConfigDict(arbitrary_types_allowed=True)` when the model holds non-primitive types (e.g. torchao configs, torch modules).
- Pass the config object as a single argument to the class that uses it — never unpack fields into individual constructor parameters.
