# Your notes

Drop `.txt` or `.md` files here with anything you want Gravity to learn, then run:

```bash
make learn
# or: python -m gravity learn --data data/mis-notas --weights weights/gravity.npz
```

The loop mixes your text with the original corpus (so the model does not
forget how to write), measures before and after, and only saves if it improves
on the new material without getting worse on the old material by more than
the allowed margin (`--tolerance`, 0.05 bits/byte by default). The verdict is
recorded in `weights/learn-log.jsonl`.

This folder is meant for your own material: what you teach the model does not
have to end up in the repository.
