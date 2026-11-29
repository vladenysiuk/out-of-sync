<h1 align="center">out of sync</h1>

<p align="center">
  Three voices. One stage. They talk, roast, and sing at the same time.
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-111111?style=flat-square">
  <img alt="VRM stage" src="https://img.shields.io/badge/stage-VRM-111111?style=flat-square">
  <img alt="local speech" src="https://img.shields.io/badge/voices-Piper-111111?style=flat-square">
</p>

<p align="center">
  <img src="docs/cambridge.jpg" alt="Ada, Bea, and Cal in wizard hats on the Cambridge river" width="880">
</p>

Ada, Bea, and Cal share a browser stage. A backstage director writes the next few beats before anyone finishes the current line, so the chorus keeps moving. Speech stays speech. Hooks become notes. Hats change heads. The backdrop can jump from a studio to Cambridge.

<p align="center">
  <img src="docs/tokyo.jpg" alt="The chorus over Tokyo at night" width="430">
  <img src="docs/seoul.jpg" alt="The chorus over Seoul, with the webcam in the corner" width="430">
</p>

```
you ── mic or keyboard ──▶ director
                              │  plans a few beats ahead
                              ▼
                    Ada    Bea    Cal
                     │      │      │
                     └── stereo mix ──▶ speakers
                              │
                              ▼
                     VRM stage · lips · motion
```

<p align="center">
  <img src="docs/stage.jpg" alt="Stage controls: camera, wardrobe, motions, and backdrops" width="880">
</p>

## Run it

```bash
pip install -e .
```

Put a key in `hosts.env` next to the repo:

```
API_OPENAI=sk-...
```

`provider = "cheaper"` in `config.toml` reads `API_CHEAPER_INFERENCE` instead.

```bash
python -m voice_llm --topic "plan a picnic that gets out of hand"
```

The stage opens at [http://127.0.0.1:7860](http://127.0.0.1:7860). Type the next line and press Enter. Ctrl-C stops the show.

| flag | what it does |
| --- | --- |
| `--mic` | your lines come from the microphone |
| `--turns` | one singer at a time |
| `--channels` | all three on their own stereo channels |
| `--camera` | webcam mirror on the stage |
| `--no-stage` | voices only, no browser |
| `--debug` | name plates and backstage notes |
| `--config path` | another `config.toml` |

Chorus audio is always on. `--mic` only changes how you talk back.

## What they can do

**Talk.** Short spoken lines, with an optional emotion: happy, sad, calm, excited, angry, shy.

**Sing.** A line wrapped in `[sing]` is written as `word(Note,beats)` and pitch-shifted in memory. Bars lock together so a hook can land in three parts.

**Move.** `idle`, `walk`, `dance`, `show`, `peace`, `shoot`, `spin`, `pose`, `squat`. `rest` stands still. `nyancat` is a screen cat, not a dance.

**Dress.** Hats and glasses move between singers and a backstage box: hat, top hat, beanie, wizard hat, beret, glasses, sunglasses.

**Travel.** One shared backdrop: Tokyo, Seoul, Taipei, Singapore, Hong Kong, Cambridge river, Cambridge King's, Guangzhou. `studio` clears it.

**See you.** With the camera and gestures on, an open palm, fist, thumbs up, point, peace sign, or ILY arrives as a line they can answer. Hats and glasses sit on your face the same way they sit on theirs.

<p align="center">
  <img src="docs/you.jpg" alt="Webcam mirror with a wizard hat and sunglasses" width="360">
</p>

Names, voices, models, port, place, and starting props live in `config.toml`. Swap the system prompt with `--system chat` or `--system voice`, or point it at your own text file.

## Stage roster

VRM bodies are fetched on first open. Catalog names: `vita`, `shibu`, `shino`, `victoria`, `vivi`, `fumiriya`, `darkness`, `sample_a`, `sample_b`, `sample_c`. A local `.vrm` path or a URL works in `models` too.

Drop a wide photo in `voice_llm/places` or a `.vrma` clip in `voice_llm/motions` and add a row to the catalog in `voice_llm/faces.py`. The singers are only offered files that exist.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Live calls against the API are marked and stay off a normal run.
