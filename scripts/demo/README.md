# ALFWorld demo: words or vectors

A web page where you pick an ALFWorld game, read or rewrite the sender's plan, and watch the actors play it
live. It uses the paper's setup: Qwen3-4B sender, the two Qwen3-4B-Base actors at checkpoint 500, the goal
hidden from the actor, greedy decoding, at most 20 steps. The game loop is the rollout code
(`interlat/eval/alfworld/eval_agent`), so an unedited saved message replays the paper's game.

## Start it (Spark)

```bash
docker exec -d interlat bash -c "python /work/ISAC/scripts/demo/alfworld_demo.py serve > /work/ISAC/interlat/logs/demo.log 2>&1"
```

Loading takes about 2 minutes: two actors, the sender and the readback verifier, roughly 35 GB of memory by
model size.
It is ready when `interlat/logs/demo.log` prints `[serve] ready`. Then open `http://<container ip>:7860`.
To get the container's IP:

```bash
docker inspect interlat --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}'
```

From the Mac, tunnel the port first, then open `http://localhost:7860`:

```bash
ssh -N -L 7860:172.17.0.3:7860 spark
```

To stop it:

```bash
docker exec interlat pkill -f alfworld_demo.py
```

It holds the GPU memory while it runs, so stop it before rollouts or training.

## What the page does

- **Games:** the 1,064 evaluation games (134 unseen-room, 140 seen-room, 790 never played before the blind
  test). Each one shows what happened in the paper's greedy run: V and W are filled when the vector or the
  word actor solved it, and ⚑ marks games the readback check flagged. The filters find the interesting ones,
  for example "vectors failed, words solved it".
- **Message:** sender plans 0, 1 and 2 are the saved messages. Played unchanged, they are exact replays.
  Any edit, or a new plan from "sender writes a new plan", is encoded again: the words go to the text actor
  as written, and the sender reads them under its own prompt so that its last-layer states become the vectors.
  These are the same rows as the training export.
- **Modes:** Vectors, Words, Both (side by side), and ISAC switch. The switch is the paper's readback gate:
  the latent actor writes its first reply, the frozen verifier scores its first thought against the goal,
  and above the cut the game is replayed with the words.
- **Tell the actor the goal:** leaves the task line in the actor's prompt (the repair arm of the paper).

Speed on the Spark (2026-12-09): one actor step takes about 2 s, so a game takes 10–40 s per actor. The sender
writes about 13 tokens per second (float32), so a new plan takes 30–60 s. It streams into the box as it is
written.

Deep links, for preparing a talk: `#game=<key>&mode=latent|text|both|switch&goal=1&play=1`. Selecting a game
puts its key in the address bar. `goal=1` ticks "tell the actor the goal", and `play=1` starts the game when
the page opens.

Good games to show:
- The mug read as a "mouse" (paper, Table 3). Pick "unseen rooms", search "mug", and choose "examine the
  mug with the desklamp" (`look_at_obj_in_light-Mug-None-DeskLamp-308`, trial `..._201421_021646`).
  - In switch mode, the first thought says "mouse", the mismatch score is 1.00, and the words solve it in 5 steps.
  - With "tell the actor the goal", the vector actor solves it in 5 steps too.
  - With "mug" changed to "pen" in plan 0, the vector actor still says "mouse" (one try).
- Any game under the filter "flagged by the readback check", played in ISAC-switch mode.
- A saved plan with the goal object changed by hand, to see whether the latent actor follows the new object.

## Checks

```bash
docker exec -i interlat python /work/ISAC/scripts/demo/alfworld_demo.py check-states --games 3
docker exec -i interlat python /work/ISAC/scripts/demo/alfworld_demo.py check --set blind0 --games 3
```

`check-states` re-encodes saved plans with the sender and compares the result with the saved vectors. On
2026-12-09, three unseen games gave cosine ≥ 0.99998 and a median relative error of 6e-4, and the saved
text tokenized to the saved ids. `check` replays saved games and compares every reply. On the same day:
- Blind games (first played on the Spark): 3 games × 2 actors, every reply identical.
- Unseen games (first played on a 4 × 4090 pod): 2 games × 2 actors. Three were identical. One latent game's
  wording changed from step 4 on, which is bf16 rounding on different hardware. All four outcomes matched.
