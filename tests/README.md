Tests use the standard library `unittest`:

    python -m unittest discover -s tests -v

`golden/` holds the expected output of each `examples/*.aql` program (`name.out`).
Every example must produce the same output with `aql run` and with the native `.exe`.
