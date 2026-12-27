# live-weights in containers

Runs Gufo and the panel as two containers in one rootless podman pod on a Strix Halo host. Nothing is installed on the host and nothing runs as host root.

```
pod "live-weights"  (shared network + process namespaces, only port 8198 published)
├── lw-gufo   ghcr.io/gufo-org/toolboxes/gufo-runtime:0.42.0, stock
│             gufo serve --host 127.0.0.1 --port 8091 llm --model /models/... --speculative $LW_SPEC
└── lw-panel  docker/Dockerfile: python + gdb + gcc + iptables
              live_weights_server.py, repo bind-mounted at /opt/live-weights
```

Because the panel is in the same pod, it sees Gufo's pid and can read and write `/proc/<pid>/mem`. It has `SYS_PTRACE` and `NET_ADMIN` inside the pod's user namespace only. Port 8091 is never published, so the panel's iptables rule really does shut out every other client while weights are edited.

## Model

live-weights needs a **GGUF** loaded by Gufo. MLX/safetensors checkpoints (such as `*-oQ4e-mtp`) do not work: Gufo won't load them, and the panel matches GGUF tensors to GPU memory.

`LW_QUANT` picks the file, both from `unsloth/Qwen4-35B-A3B-GGUF` at a pinned revision:

| `LW_QUANT` | Shards | Size | |
|---|---|---|---|
| `UD-Q8_K_XL` (default) | 2 | 62.3 GB | **Byte for byte the file Gufo 0.42 pins** for its `qwen4-35b-a3b-q8` model (same SHA-256). 912 tensors: Q8_0, BF16, F32, F16. Gufo holds many BF16 ones as F16; the panel handles that (see below). Only located tensors can be edited: 340 of 912 after the first map |
| `Q8_0` | 2 | 60.0 GB | Plain Q8_0, also 912 tensors. Not in Gufo's list |

Neither is the file behind the main README's numbers. That one has 882 tensors, which matches `ggml-org/Qwen4-35B-A3B-GGUF` Q8_0, so counts like "412 of 882 editable" will differ here. The UD file also carries Qwen4's own MTP block (used only with `LW_SPEC=mtp`).

Files go in `LW_MODELS/LW_QUANT/` (default `~/models/gufo/UD-Q8_K_XL/`), mounted read-only at `/models`. `install` downloads and resumes. `verify` checks every shard's size and SHA-256 against the pinned values and writes a stamp. `up` refuses to start without a valid stamp, so a truncated or corrupt shard never reaches the GPU. If you copy the shards in by hand, put them at those paths and run `verify`.

## Run

```sh
docker/lw.sh build                       # panel image (~1 min)
docker/lw.sh install                     # download UD-Q8_K_XL (62 GB) into ~/models/gufo/UD-Q8_K_XL
docker/lw.sh verify                      # size + SHA-256 of both shards
docker/lw.sh preflight                   # checks images, model, GPU memory, RAM, port; starts nothing
docker/lw.sh up
docker/lw.sh logs gufo                   # wait for the model to load
```

Then open `http://<strix-ip>:8198/` from any computer in `LW_VIEW_NETS` (default `192.168.188.0/24`, the wired LAN), or `http://127.0.0.1:8198/` on the Strix. `docker/lw.sh down` removes the pod. Every edit lives only in GPU memory, so `down` also undoes them.

## Who may edit

Default is view-only (below). To test freely, start with editing allowed and every address let in:

```sh
LW_VIEW_NETS=all LW_EDIT=1 docker/lw.sh up
```

With `LW_EDIT=1`, `PESOS_LOCAIS` is left empty, which is upstream's behaviour: every allowed client except the Strix itself may edit, with no password. On the Strix, `http://127.0.0.1:8198/` still needs the owner key (upstream rule); `http://<strix-ip>:8198/` arrives as `169.254.1.2` and may edit.

### View-only (default)

Upstream, `PESOS_REDES` decides both who can open the panel and who can edit: every address on it that isn't "this machine" may edit, with no password. For now nobody should change the weights, so `lw.sh` lists **every allowed address in `PESOS_LOCAIS` too**. The panel then treats all of them as "this machine", which may look and ask the model questions but is refused every owner-only route. Each tab adds its writing routes to that list (`SO_DONO` in `live_weights_server.py` and `tabs.py`).

- Allowed to connect: `127.0.0.0/8`, `169.254.1.2` (how rootless podman shows the Strix's own browser) and `LW_VIEW_NETS`. Anyone else gets 403.
- `PESOS_LOCAIS` is a small addition to `sandbox.py`: it takes addresses or networks. Without it the upstream panel can't do view-only for a LAN, and `preflight` fails if it's missing.
- **Owner-only also covers some tools that only read,** such as starting Pulse, State map measurements and Trace comparisons. In view-only mode they're refused too.
- Still able to write: anything with the owner key (`lw-state` volume, root inside the panel container only), and anyone who can `podman exec` as your user. Allowing edits is `LW_EDIT=1`, chosen at `up`.

## Performance

Numbers from Gufo 0.42's own docs (`docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md`, Strix Halo, greedy, thinking off), for UD-Q8_K_XL:

| `LW_SPEC` | Generation, 1 user | Extra file |
|---|---|---|
| `off` | ~34.7 tok/s (`gufo bench`) | none |
| `mtp` | ~59 tok/s (serving harness) | none: the UD file has its own MTP block |
| `dflash2` (default) | ~77 tok/s (serving harness) | `DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, 240 MB, the one Gufo pins |

Prompt processing is about 2,800 tok/s either way. Gufo states greedy output is identical with and without drafting ("Greedy output is identical to decoding without a draft", `docs/cli.md`), and its benchmarks found the same text in every mode. Drafting changes speed, not answers, at temperature 0.

What drafting may break here, untested so far:

- **Pulse and the Trace tabs** read every layer's state while Gufo computes. Their reader notes that Gufo shows the middle layers only when it computes one word at a time, and checking a draft computes several in one batch. Most of their reads ask for a single word (`n_predict: 1`), where no draft runs, but this is unverified. If they fail or say "the reader could not read the layers", restart with `LW_SPEC=off`.
- **Debugger** (patched engine only): refuses MTP. Its check doesn't look for DFlash2, but its tests ran without any drafting.
- **Speed after an edit:** the drafter keeps the original weights, so an edit lowers how many drafted words get accepted. Answers stay the edited model's own; only the speed-up shrinks.

## Strix Halo tuning

Checked against Gufo 0.42's docs and gufo-org/toolboxes (host-configuration.md, README, quadlet.md), the `docs/patches` folder, the changelog for 0.39 to 0.42, and the open issues.

**Applied in the container**

| What | Where it comes from |
|---|---|
| `--device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1` | toolboxes rootless podman example (needs crun: this host has it) |
| `--restart on-failure:3` | Gufo exits with status 75 after a GPU reset (`event=device_lost remedy=restart`) and expects a supervisor |
| `--stall-timeout-ms 120000` (`LW_STALL_MS`) | Gufo troubleshooting: turns a silent GPU hang into the same exit |
| Health check `curl /ready`, 300 s start, 90 s interval | toolboxes quadlet.md. Reports only: never restarts Gufo mid-edit. `lw.sh status` shows it |
| DFlash2 drafter pinned by Gufo 0.42 | Gufo Qwen4 docs: fastest mode; changelog 0.41/0.42 |

**Checked and deliberately not applied**

- **NPU (`/dev/accel/accel0`)**: Qwen4 doesn't use it, and Gufo warns heavy GPU and NPU work at once can hang Strix Halo until power-cycled.
- **`--userns=keep-id:uid=1000`** (toolboxes example): the panel needs to be root next to Gufo in one user namespace. Gufo runs as the namespace's root instead, which is you on the host. `gufo diagnose` passed this way.
- **`--ipc=host`, `seccomp=unconfined`**: seen in a bug report, not recommended by Gufo.
- **`docs/patches/batched-hc-q8-upstream.md`**: an upstream qualification note, not a patch for users ("No new speed claim").
- **`engine/gufo-residency`** (this repo): for Gufo 0.37 and Qwen3.8, so it doesn't match.
- **`engine/gufo-debugger`** (this repo): matches Gufo 0.42 and Qwen4, but needs Gufo built from source and refuses MTP. Optional later step, only for the Debugger tab.
- **`GPU_MAX_HW_QUEUES` and other HSA/HIP variables**: Gufo sets what it needs (`GPU_MAX_HW_QUEUES=2`) and documents nothing else for gfx1151.
- **Newer Gufo (0.43+)**: live-weights' layer reader and debugger patch are written against 0.42.0's symbols. Stay on 0.42.0.
- **`--stall-timeout-ms` and the Debugger**: a Debugger breakpoint holds the engine on purpose. With a patched engine, set `LW_STALL_MS=0`.

**Host settings, left for you** (`preflight` reports each one; none are changed by these scripts)

| Setting | This host | Gufo's guide |
|---|---|---|
| Kernel | 7.0.0 | ≥ 6.18.4. Load-hang issue #2042 affects only < 6.16 |
| linux-firmware | 20260319 | ≥ 20260110, never 20251125 |
| GTT | 120 GiB via `ttm.pages_limit=31457280`, no `amdgpu.gttsize` | `amdgpu.gttsize=126976 ttm.pages_limit=32505856` (124 GiB). Optional: 120 GiB is plenty for a 62 GB model |
| BIOS VRAM carve-out | 1 GiB | 512 MiB minimum. Minor |
| Memlock | unlimited (and set on the container) | unlimited |
| Power | power-profiles-daemon `balanced` | "throughput-performance" profile for sustained inference: `powerprofilesctl set performance` here |
| Load when Gufo starts | idle | Gufo calibrates its kernel layout during loading, so start it on an idle host |

## Export edits as a new model

Edits live in GPU memory. To use one outside the panel, `export` writes it as a new GGUF from the original file and the saved edit. It needs no engine or GPU, so it can run while the pod is up:

```sh
docker/lw.sh export refusal --pulse-case 20261227-010452 --dry-run   # list the tensors it would change
docker/lw.sh export refusal --pulse-case 20261227-010452             # a Pulse case, with the cases it starts from
docker/lw.sh export my-edit --edit edicoes/my-edit.pvz               # an edit saved in the panel
docker/lw.sh export refusal --pulse-case 20261227-010452 --verify    # re-read both models, recompute the edit, compare
```

The first argument is a suffix. The new files keep the original's name, with its model and quantization, and get `-SUFFIX` before the shard number, so Gufo still finds the shards by their `-0000N-of-0000M` part:

| Original | `export refusal` |
|---|---|
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | `exports/Qwen4-35B-A3B-UD-Q8_K_XL-refusal/Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00001-of-00002.gguf` |
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | `exports/Qwen4-35B-A3B-UD-Q8_K_XL-refusal/Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00002-of-00002.gguf` |

Only the file names change: the metadata inside (including `general.name`) and the tensor layout are the original's. Shards with no edit are hard links to the original files (no extra space). The edited shard is a copy where only the edited tensors differ. `export.json` records the source, each changed tensor and the SHA-256 of its new bytes. A Pulse case is recomputed from the file with the panel's own code (`live_weights.direcao_bytes`, the code `aplicar_direcao` uses). If the case lists other tensors than the ones the export would edit, the export stops. A saved edit is its stored difference applied to the file. The MTP block (`blk.40.nextn.*`) is never changed. The originals are only read, and their folder is refused as the output. `export` mounts `LW_MODELS` read-write because a hard link only works inside one mount.

**BF16 tensors that Gufo holds as F16.** Pulse's matrices are BF16 in the UD file, and Gufo edits them as F16 (above). By default (`--bf16 f16`) the export writes them as **F16**: the bytes are the ones the edited engine held, and only the tensor's type field in the header changes (BF16 → F16, same size, same offsets). `--bf16 bf16` keeps BF16 instead. That rounds the edit to BF16's coarser precision: a Pulse case is computed on the BF16 numbers, and a saved edit has its F16 numbers rounded back. Use it if an engine refuses F16 there.

Serve the export:

```sh
LW_GGUF=exports/Qwen4-35B-A3B-UD-Q8_K_XL-refusal/Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00001-of-00002.gguf docker/lw.sh preflight
LW_GGUF=exports/Qwen4-35B-A3B-UD-Q8_K_XL-refusal/Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00001-of-00002.gguf docker/lw.sh up
```

With `LW_GGUF` set, `up` still requires the original `LW_QUANT` to be verified. It also requires `export.json` beside the file, and shards named like the original's with one suffix, of the same sizes. The export's SHA-256 can't match Gufo's pinned list, so `verify` can't check it. `export SUFFIX --verify` is the check instead. The panel then counts the exported weights as the original: Restore goes back to the export, and new edits start from it.

What is and isn't known about Gufo loading an export (read in the Gufo 0.35 source; of 0.42 only the strings in its binary were looked at):
- `gufo serve llm --model PATH` does not check the file's SHA-256 against its catalogue in 0.35 (`src/cli/serve/serve.cpp:1795-1840`: the path goes straight to the loader with an empty fingerprint). The pinned hashes are only used by `gufo model install/verify` (`src/cli/model/model.cpp:306`). The load hashes the files only to name its disk cache, and only when one is set (`src/core/gguf_identity.cpp`, `src/models/qwen38_flash_next/runner.cpp:946`). 0.42 carries the same catalogue in its binary. That it doesn't check is inferred, not tested.
- Split files are found by name (`<name>-0000N-of-0000M.gguf` beside the first) and checked by `split.*` metadata (`src/core/gguf_reader.cpp:229-300`). The export keeps both.
- F16 where the file had BF16: 0.35's `qwen4exp` loader takes Q8_0, BF16, F16 or F32 for `attn_output`, `ssm_out` and `ffn_down_shexp` (`src/models/qwen38_flash_next/weights.cpp:141-142, 165, 172, 216`). It binds other tensor names than this file has, though (`attn_qkv` and `ssm_alpha`, not `attn_qkv_gate` and `ssm_beta_alpha`). So 0.42 loads this file with newer code, and whether that code takes F16 there **is not verified**. It converts BF16 to F16 itself (its binary has "BF16 weights exceed the F16 range"), so F16 kernels exist for these matrices. If it refuses, export again with `--bf16 bf16`.

## Differences from a bare-metal install

- **No systemd in the container.** `docker/systemd-run` and `docker/systemctl` are small shims for the Pulse and Trace helpers. They run the helpers without the MemoryMax/CPUQuota limits. **The Agent sandbox tab is refused**: its cage relies on systemd and must not be faked.
- **gdb across containers.** `docker/gdb` adds `set sysroot /proc/PID/root`, so gdb reads Gufo's binary through `/proc` and doesn't try to enter its mount namespace. libthread_db from the engine image is not loaded, so gdb warns that thread debugging is unavailable. Breakpoints and symbols still work.
- **gdb is let go with SIGINT, not SIGTERM** (`soltar_gdb` in `live_weights.py`, used by `layer_reader.py` and the server's router finder). Debian 12's gdb 13.1 exits on SIGTERM without taking its breakpoints out; Gufo then dies (`traps: ... trap int3` in the kernel log) on its next answer, and the panel shows `BrokenPipeError`. With SIGINT the engine stops under gdb, the script's `continue` returns and gdb detaches cleanly. Measured on Gufo 0.42: bytes at all three breakpoints back to the original, Gufo keeps running.
- **Layer count without the MTP block.** The UD file's `block_count` is 41: 40 layers plus Qwen4's MTP block (`blk.40.nextn.*`, `nextn_predict_layers = 1`), which the engine only runs to draft. Upstream counted 41, so Trace threw away every reading ("the model was busy with another request and the reading failed") and Skip-layer/Map would offer a layer that never runs. `pv.camadas_modelo` and `layer_reader.Lente` now leave MTP blocks out (Lente's cache file is now `.v2.json`). Measured: the spy sees all 40 layers, with and without DFlash2 drafting.
- **BF16 tensors that Gufo holds as F16.** Gufo converts many BF16 tensors to F16 at load (both 2 bytes per number, same offsets). In the UD file these include `attn_output`, `ssm_out` and `ffn_down_shexp`, the matrices Pulse edits, so upstream found none of them (0 of 82). The panel now also looks for BF16 tensors in their F16 form (`marcar_f16`, `amostra_disco` in `live_weights.py`), and every read of the file's bytes (match, read, diff, restore, save an edit) converts them the same way. Measured on Gufo 0.42: 200 tensors located this way, all equal byte for byte to numpy's conversion over the whole tensor; a scale-and-restore on `blk.20.ssm_out.weight` leaves 0 bytes different from the file; a Pulse case and measurement ran. A few BF16 tensors stay BF16 in Gufo (`ple_key`, `ple_value`, most `indexer.q_proj`) and are matched as before.
- **`answer_edit/vocab.json`** (the token list the Answer edit tab needs) is written by `lw.sh up` from the GGUF when missing; upstream only `examples/answer-swap/probe.py` writes one. `answer_edit/` is per model: delete it after switching to a model with another tokenizer.
- **Debugger tab:** needs a patched Gufo build (`engine/gufo-debugger`). The stock image doesn't have it.
- The owner key lives in the podman volume `lw-state`. Results (`pulse/`, `trace/cache/`, `edicoes/`...) are written into this checkout, owned by your user.

## Settings

| Variable | Default | |
|---|---|---|
| `LW_MODELS` | `~/models/gufo` | Host folder with the model files |
| `LW_QUANT` | `UD-Q8_K_XL` | `UD-Q8_K_XL` or `Q8_0` |
| `LW_SPEC` | `dflash2` | `dflash2`, `mtp` or `off` |
| `LW_GGUF` | none | First shard of an exported model, relative to `LW_MODELS`; `up` serves it (see Export) |
| `LW_GUFO_ARGS` | none | Extra `gufo serve llm` arguments, e.g. `--context 32768` |
| `LW_PORT` | `8198` | Host port |
| `LW_VIEW_NETS` | `192.168.188.0/24` | Networks that may open the panel; `all` = any address |
| `LW_EDIT` | `0` | `1`: clients in `LW_VIEW_NETS` may also edit |
| `LW_GGML` | none | Host path of `libggml-base.so` for K-quant edits |
| `HF_TOKEN` | none | Sent to Hugging Face by `install`, if set |
