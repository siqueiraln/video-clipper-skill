# Editing a topic clip (`--edit edit.json`)

By default a topic clip is one straight piece of the talk under one picture. `build_clip.py --edit edit.json` makes it
livelier: it reorders and tightens the speech, changes the picture along the way, zooms on the face and adds sounds.
Use it for stories told at length by one person. Skip it for a fast argument between people: the cameras already move.

## The rule that comes first: what they said stays what they said

- A joint or a change of order must not change the meaning. If the new order makes someone answer another question, mean
  another person or sound more certain, keep the original order.
- Sentences stay theirs and whole. Never build a sentence out of pieces of others, and never drop a "not", an "if", an
  "I think" or the half that softens the other half.
- `build_clip.py` prints the text as it now plays, with `/` at every joint. Read it next to the original.
- Keep the pause before a punchline and the laugh after it. They are part of the joke.

## The file

Every time is a time of the original video, in seconds or mm:ss, also for a part that moved. The script works out where
it lands. Nothing is required; leave out what you don't use. A relative `file` is looked for next to the edit file.

```json
{
  "parts": ["752.1-756.2", "750.6-752.1", "756.2-805.9"],
  "pauses": {"longer_than": 0.5, "leave": 0.15, "keep": ["799.7-801.2"]},
  "images": [
    {"file": "airport.jpg", "start": 753.0, "end": 754.8, "where": "full", "focus": "50% 40%", "move": "in"},
    {"file": "office.jpg", "start": 758.0, "end": 763.5, "where": "top", "move": "left", "change": "fast"}
  ],
  "zooms": [{"start": 755.1, "end": 756.2, "scale": 1.2}],
  "sounds": [{"file": "whoosh.mp3", "at": 753.0, "under_db": 16, "length": 0.8}],
  "highlight": ["words of the title"]
}
```

- **parts**: what plays, in that order. Inside `--start`/`--end`, which must cover them all (also in
  `analyze_shots.py`). A good use: open on the strongest line and go back to how it started. Cut where the sound is
  quiet, not where the transcript says: its word times can be off by some tenths. Hiding a joint on a camera cut works
  best. A tokens file still follows the original order (`--list-words`).
- **pauses**: silences longer than `longer_than` are cut down to `leave` seconds. They are measured on the sound, so a
  laugh or a breath is not a pause. `keep`: the ones that stay.
- **images**: `where: top` changes the picture above the band; `full` fills the screen behind it and hides the speaker.
  `move`: `in`, `out`, `left`, `right`, `none`. `change`: `cut` or `fast` (lands in 4 frames). No `file` = the main one.
  `crop`: 1.6 shows a smaller piece of the picture, around `focus`, when what matters is a small part of it.
  Show what is being said at that moment, not decoration. The face stays on screen most of the time, and always on the
  punchline. The rules for the author and the license are the same as for `--image`, for every picture.
  With `topic_layout: full` the pictures come up in one strip over the speaker's chest: 6 to 9 per minute, 1 to 2 s
  each, only where they help to understand. The script warns when one would cover the eyes.
  **Animations of your own**: `file` can be a folder of numbered .png frames made elsewhere at the clip's fps (in
  Remotion: `render --sequence --image-format=png`), see-through or not. It plays once from `start`, for as many frames
  as it has, and takes no `end`. In the picture's place it grows like the pictures do; with `"where": "over"` the frames
  are the size of the screen and lie over the speaker, under the captions: keep the face and the captions free. Its
  sound goes in `sounds`.
- **zooms**: a quick push on the face, held until `end`. Use it on the few words that matter. The scale is a maximum:
  it is made smaller when the head wouldn't fit between the band and the captions, and the script says so.
  `"grow": true` makes it grow until `end` and snap back, and `"warm": 0.6` warms the colours with it: a good way to
  mark one laugh, once per clip. The setting `slow_push` moves every other shot slowly closer by itself.
- **sounds**: `under_db` is how far the loudest moment of the effect stays below the loudest moment of the voice (14
  when left out; less than 3 counts as 3, so an effect never covers the voice). A few discreet ones; one on every cut tires. Same license rule.
- **cover**: the moment of the cover picture, a face with an expression. It comes out with the title and no captions,
  also when `title: off` keeps the title out of the clip.
- **highlight**: words of the title in `band_highlight`. One or two short phrases, the ones that hold the surprise.

Background music is a setting: `background_music`, with `music_volume: auto` to keep it 22 dB under the voice.
`speaker_bottom: blur` replaces the black strip under the speaker.

## Pace

The script prints how many times the picture changes and the longest stretch without a change (camera, joint, picture and
zoom count). For a story, aim at one change every 1.5 to 2.5 s; no fixed number is worth a picture that says nothing.

## Check

Besides the usual sheet, look at the frames around every joint, zoom and picture, and transcribe the finished file: each
joint should come out as the words you meant, none cut.
