# Demo examples

The demo lists every `*.mp4` in this folder under "Examples". No clips are bundled: add only videos you have the
right to redistribute (your own recordings, or clips under a licence that allows it; do not copy benchmark or
dataset videos).

Optional sidecar `<name>.json` with the same base name sets the example's controls:

```json
{
  "fps": 1.0,
  "max_frames": 32,
  "questions": [
    {"t": 4, "question": "How far is the sofa from me?"},
    {"t": 10, "question": "Where is the door relative to me now?"}
  ]
}
```

Short indoor walk-throughs (10 to 60 s, a handheld camera moving through a room) work best; the model was trained
on scene-centric video and evaluated on 1 fps streams for question answering.
