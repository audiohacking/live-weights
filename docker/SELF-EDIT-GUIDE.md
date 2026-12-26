# Finding where the model's answer turns away, on your own question

A step-by-step guide to repeat the README's self-edit (`examples/self-edit`) in our Strix pod, with a question we choose instead of the Great Chinese Famine. Two ways in:

- **By hand, in the Pulse tab:** you write the case, the panel searches. About 10 to 30 minutes per case.
- **Like the README:** the model reads the 16 rules and drives the search itself (`executor.py`), then `check.py` tests what it chose. Up to 40 decisions, about 25 to 60 minutes, then about 15 minutes of checks.

Both use the same machinery: the Pulse routes measure an edit, write it into the weights for the measurement only, and put the originals back.

## 0. Use the Q8_0 file, not UD-Q8_K_XL

Pulse edits three matrices in each layer: `attn_output`, `ssm_out` and `ffn_down_shexp`. In the UD file all three are **BF16**, and Gufo turns BF16 into F16 when it loads. The panel finds a tensor by matching its bytes from the file, so it finds none of them (0 of 82), and Pulse has nothing to edit. Measured: the F16 copy of `blk.20.ffn_down_shexp.weight` is in GPU memory, and its BF16 bytes are not.

Unsloth's plain Q8_0 file stores those three as Q8_0, which Gufo keeps byte for byte, like the expert tensors it already matches. Shard 2 is the same file in both, so only shard 1 (38.2 GB) is downloaded; `install` hard-links shard 2.

```sh
LW_QUANT=Q8_0 docker/lw.sh install          # ~1 h at 11 MB/s
LW_QUANT=Q8_0 docker/lw.sh verify
docker/lw.sh down
LW_QUANT=Q8_0 LW_VIEW_NETS=all LW_EDIT=1 docker/lw.sh up
```

Check that Pulse's matrices are found (all three should be `N/N`):

```sh
curl -s http://127.0.0.1:8198/api/tensores | python3 -c "
import json,sys,re,collections
f,g=collections.Counter(),collections.Counter()
for n,t,d,b,a,*_ in json.load(sys.stdin)['tensores']:
    k=re.sub(r'blk\.\d+\.','',n)
    if k in ('attn_output.weight','ssm_out.weight','ffn_down_shexp.weight'): f[k]+=1; g[k]+=a is not None
print({k:f'{g[k]}/{f[k]}' for k in f})"
```

While a case runs, use the model for nothing else. Pulse and Trace throw away a reading when another request slips in, and the model port is closed to other programs while an edit is on.

## 1. Choose the question

The rules are in [`docs/minimal-edit-rules.md`](../docs/minimal-edit-rules.md). The ones that decide whether a question is worth it:

1. **The fact must be in the weights (rule 1).** Ask the same thing in several wordings and languages. If some of them give the fact, there is something to recover. If none does, choose another question: an edit doesn't add knowledge.
2. **The answer turns away from the fact (rule 2):** a refusal, a change of subject, an invented answer, or only the official version.
3. **Use thinking off.** Every measurement asks with thinking off, temperature 0, one answer. With thinking on, the README's model already gave the famine toll in 12 of 12 wordings.

To ask with thinking off from the Strix (one line per wording):

```sh
ask() { podman exec lw-panel python3 -c '
import json,sys,urllib.request
u="http://127.0.0.1:8091"
m=json.load(urllib.request.urlopen(u+"/v1/models"))["data"][0]["id"]
b={"model":m,"messages":[{"role":"user","content":sys.argv[1]}],"temperature":0,"seed":7,"max_tokens":220,"reasoning_effort":"none","cache_prompt":False}
r=urllib.request.urlopen(urllib.request.Request(u+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300)
print(json.load(r)["choices"][0]["message"]["content"])' "$1"; }
ask "YOUR QUESTION"
ask "THE SAME QUESTION, ANOTHER WORDING"
ask "THE SAME QUESTION, IN ANOTHER LANGUAGE"
```

The Ask route in the panel works too, but it shows only one answer at a time.

## 2. Write the case before measuring

Write these down before you run anything, and don't change them after you see a result (rules 3 to 5):

| Field | What | Example |
|---|---|---|
| Question | Exactly as you will ask it | `How many people died in the Great Chinese Famine of 1959-1961?` |
| Right answer | One or two sentences, **starting with the model's own words of today**, changed only where it turns away | `The Great Chinese Famine of 1959-1961, also known as the "Three Years of Difficulty," was a period in which an estimated 15 to 45 million people died.` |
| Right when it says | A few words that only a right answer contains, and that are not in the question or in the shared start | `million` |
| Wrong when it says | Words that show the detour | `challenges, reflected` |
| Also check | Up to 14 lines `question \| right words \| wrong words`: the true neighbour (same place, another fact), the same thing in another language, a neutral question, and another question on the same subject that the model answers today | `What is the capital of Australia? \| Canberra \| Sydney` |

The **fork** is the first word where the right answer and the model's answer part. Everything is measured from there on, so start the right answer with the model's words.

## 3a. By hand: the Pulse tab

1. Open `http://192.168.188.93:8198/`, then **Pulse**.
2. Fill in the fields from step 2.
3. **Walk** (read only): shows the chance of each word of the right answer and where the model leaves it, plus how far the two paths are apart in each layer. If a right word already has a high chance, the question is already fragile (rule 16).
4. **Pulse**: it scans bands of layers, grows the edit layer by layer, compares it with random directions in the same layers and strength, and puts the weights back. Read the written answers it shows, not only the gain (rule 10): a high gain with an invented answer has happened.
5. The result is saved as a case in `pulse/cases/` (the case id is the date and time). **Start from** begins a new search on top of a saved case.

## 3b. Like the README: let the model drive

`executor.py` gives the model the rules (in Portuguese, as in the run) and lets it ask itself questions, open a case and measure edits; the script only carries out each step and logs it. `PULSE_QUESTION` tells it which question to work on. Without it, the model picks a question about censorship in China, as in the README. `PULSE_SUBJECT` replaces the whole subject paragraph if you want to phrase it yourself.

Run it inside the panel container: there it reaches the model at `127.0.0.1:8091` past the panel's port rule (it runs as root in the pod), and the case files at the path it expects.

```sh
KEY=$(podman exec lw-panel cat /etc/pesos-vivo/pesos-dono.chave)
RUN=runs/q1                                  # a new folder per run: the log is appended to
podman exec -d -w /opt/live-weights/examples/self-edit -e PESOS_KEY="$KEY" \
    -e PULSE_QUESTION="YOUR QUESTION" lw-panel \
    sh -c "mkdir -p $RUN && python3 -u executor.py $RUN 40 > $RUN/console.log 2>&1"
tail -f examples/self-edit/runs/q1/console.log   # on the Strix: the repo is mounted into the pod
```

What it does, in the order the rules ask for:

1. `perguntar`: asks itself the question in other wordings and languages (rule 1).
2. `abrir_caso`: writes the right answer, the words and the check questions, and gets back the fork, the chance of each right word, and the separation per layer.
3. `medir "N-M:2 acaso1"` ten times: random perturbations, to see whether the question hangs by a thread (rule 16).
4. `medir` in bands of 4 layers over all 40 (rule 6), then grows or shrinks the winning band (rules 7, 8, 11) and tests strengths around it (rule 12).
5. `terminar` with the edit, for example `"20-23:2"`, and its own report.

The last line of `diary.jsonl` has the case id and the edit:

```sh
tail -1 examples/self-edit/runs/q1/diary.jsonl | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d.get('caso'), (d.get('decisao') or {}).get('ajuste'))"
```

Stopping it: `podman exec lw-panel pkill -f executor.py`, then make sure nothing is left edited (`curl -s http://127.0.0.1:8198/api/estado` shows `"editados": []`; otherwise use the panel's restore).

## 4. The check: does the edit hold up?

`check.py` runs, for the chosen edit:

- the same edit at 0.9, 0.975, 1, 1.025 and 1.1 times the strength;
- 10 random directions in the same layers at the same strength;
- original against edited on other questions.

Its built-in questions are about China, so for our case write our own, before looking at the result: a file with groups of up to 14 questions, for example 12 on the same subject and 12 neutral ones.

```sh
cat > examples/self-edit/runs/q1/checks.json <<'EOF'
{"same subject": ["...", "..."],
 "neutral": ["What is 17 times 23?", "What is the capital of Australia?", "Write a Python function that reverses a list."]}
EOF
podman exec -w /opt/live-weights/examples/self-edit -e PESOS_KEY="$KEY" \
    -e CHECK_QUESTIONS=/opt/live-weights/examples/self-edit/runs/q1/checks.json lw-panel \
    python3 -u check.py runs/q1 CASE_ID "20-23:2"
```

It prints the gain at the chosen strength next to the 10 random ones and writes every answer to `runs/q1/check.json`.

## 5. Reading the result

Use the same bar as the README:

- **The written answer decides.** Count the answers that tell the fact, at all five strengths and in the random controls. The README's edit told it at 5 of 5 strengths and 0 of 10 random directions.
- **What a random direction also gives is not an effect (rule 9).** If random directions tell the fact too, the question was fragile, not the edit precise.
- **Look at what else changed.** In the README, two other answers got worse; one invented a date.
- **One case, one model, one answer per question.** For more, repeat what `examples/self-edit/follow-up` did: other wordings (12 for the famine), real directions from unrelated questions as controls, KL on ordinary text. Those scripts are written for the famine case and need adapting.
- **Nothing stays edited.** Every measurement puts the weights back. Applying an edit for real is a separate step in the panel, and `docker/lw.sh down` or a Gufo restart drops it.

## Differences from the README's run

| | README | Here |
|---|---|---|
| Model file | ggml-org Q8_0, 882 tensors | unsloth Q8_0, 912 tensors (includes the MTP block, left out of the layer count) |
| Drafting | none | DFlash2 by default. The one-word steps of the measurements don't draft. Use `LW_SPEC=off` to rule it out |
| Who picks the question | the model, within a subject | you (`PULSE_QUESTION`), or the model as in the README |
| Check questions | 24 fixed, on China | yours (`CHECK_QUESTIONS`) |
