#!/usr/bin/env bash
# live-weights in containers (rootless podman). See docker/README.md.
#
#   docker/lw.sh build        build the panel image
#   docker/lw.sh install      download the GGUF of LW_QUANT into $LW_MODELS/$LW_QUANT (resumes)
#   docker/lw.sh verify       check size and SHA-256 of every shard (a few minutes); `up` requires it
#   docker/lw.sh preflight    check everything `up` needs, without starting anything
#   docker/lw.sh up           start the pod: Gufo + panel
#   docker/lw.sh restart-gufo recreate only Gufo with the current settings; panel and ngrok (its URL) stay up
#   docker/lw.sh down         stop and remove the pod, ngrok included (edits live only in memory: this undoes them)
#   docker/lw.sh logs [gufo|panel]
#   docker/lw.sh status
#   docker/lw.sh export SUFFIX --pulse-case ID | --edit edicoes/FILE.pvz [--bf16 bf16] [--verify] [--dry-run]
#                 write the edits as a new model named like the original plus -SUFFIX before the shard number,
#                 in $LW_MODELS/exports/<original name>-SUFFIX/ (see docker/README.md)
#
# Settings (environment):
#   LW_QUANT      UD-Q8_K_XL (default) or Q8_0, both from unsloth/Qwen4-35B-A3B-GGUF
#   LW_SPEC       dflash2 (default), mtp or off: Gufo's speculative decoding, see docker/README.md
#   LW_MODELS     host folder holding the model files       (default: ~/models/gufo)
#   LW_PORT       host port for the panel                   (default: 8198)
#   LW_VIEW_NETS  networks that may open the panel (default: 192.168.188.0/24, the wired LAN); "all" = any address
#   LW_EDIT       1 = clients in LW_VIEW_NETS may also edit (default 0: view-only). This machine
#                 itself always needs the owner key to edit (upstream rule)
#   LW_GGML       host path to llama.cpp libggml-base.so, only for K-quant edits (optional)
#   LW_GUFO_ARGS  extra arguments for `gufo serve llm`, e.g. "--context 32768" (optional)
#   LW_STALL_MS   Gufo exits (and is restarted) after this long with no progress (default 120000; 0 = off)
#   LW_NGROK      ngrok's own config file, with your authtoken (default ~/.config/ngrok/ngrok.yml). If it exists,
#                 `up` also starts ngrok: a public HTTPS URL to Gufo's API (for Cursor), which only accepts
#                 requests with "Authorization: Bearer <key in ~/.config/ngrok/gufo-api-key>" (made on first use).
#                 `status` prints the URL
#   LW_GGUF       first shard of an exported model, relative to LW_MODELS, as `export` prints it
#                 (e.g. exports/Qwen4-35B-A3B-UD-Q8_K_XL-refusal/Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00001-of-00002.gguf):
#                 `up` serves it instead of LW_QUANT's file. Its shards must be LW_QUANT's verified shards'
#                 names with one suffix, and their sizes (an export of them)
#
# View-only (default): every address allowed to connect (PESOS_REDES) is also listed as "this
# machine" (PESOS_LOCAIS), which the panel lets look but never edit. LW_EDIT=1 leaves PESOS_LOCAIS
# empty, so every allowed client except this machine may edit (upstream's behaviour).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GUFO_IMAGE="${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:0.42.0}"
PANEL_IMAGE="${PANEL_IMAGE:-localhost/live-weights-panel:latest}"
LW_MODELS="${LW_MODELS:-$HOME/models/gufo}"
LW_QUANT="${LW_QUANT:-UD-Q8_K_XL}"
LW_SPEC="${LW_SPEC:-dflash2}"
# Rootless podman (pasta) shows connections from the host as coming from 169.254.1.2.
HOST_SEEN_AS=169.254.1.2
LW_VIEW_NETS="${LW_VIEW_NETS:-192.168.188.0/24}"
[[ "$LW_VIEW_NETS" == all ]] && LW_VIEW_NETS="0.0.0.0/0,::/0"
LW_EDIT="${LW_EDIT:-0}"
LW_NETS="127.0.0.0/8,$HOST_SEEN_AS/32,$LW_VIEW_NETS"   # PESOS_REDES: who may connect at all
if [[ "$LW_EDIT" == 1 ]]; then
    LW_LOCAIS=""                                       # PESOS_LOCAIS empty: every client in LW_NETS but this machine may edit
    ACCESS="editable"
else
    LW_LOCAIS="$LW_NETS"                               # PESOS_LOCAIS: the same set, so none of them may edit
    ACCESS="view-only"
fi
LW_PORT="${LW_PORT:-8198}"
POD=live-weights
GPU=(--device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --security-opt label=disable)

HF_REPO=unsloth/Qwen4-35B-A3B-GGUF
HF_REV=3260a77d6f04ad2a5b227b1915b6a1d148140fad   # repo revision the sizes and hashes below were read from (2026-12-26)
# shard (relative to LW_MODELS)  bytes  sha256
case "$LW_QUANT" in
UD-Q8_K_XL)   # Gufo 0.42 pins exactly these two hashes for its qwen4-35b-a3b-q8 model.
    SHARDS=("UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf 40530169952 30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8"
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf 21760487616 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e") ;;
Q8_0)
    SHARDS=("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf 38232743776 6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"
            "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf 21760487616 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e") ;;
*) echo "LW_QUANT must be UD-Q8_K_XL or Q8_0" >&2; exit 1 ;;
esac
GGUF="${SHARDS[0]%% *}"                # first shard: what Gufo's --model gets
ORIG_GGUF="$GGUF"
[[ -n "${LW_GGUF:-}" ]] && GGUF="${LW_GGUF#/}"
# DFlash2 drafter: the one Gufo 0.42 pins (same SHA-256), from its own repo.
DRAFT_REPO=gufo-org/Qwen4-35B-A3B-DFlash2-GGUF
DRAFT_REV=66d7eb473e4a26ce6331e7cf78a2551b439e341a
DRAFT="DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf 240356608 a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac"
case "$LW_SPEC" in
dflash2) SHARDS+=("$DRAFT"); SPEC_ARGS=(--speculative dflash2 --dflash-model "/models/${DRAFT%% *}") ;;
mtp)     SPEC_ARGS=(--speculative mtp) ;;    # the UD file carries its own MTP block: no extra file
off)     SPEC_ARGS=(--speculative off) ;;
*) echo "LW_SPEC must be dflash2, mtp or off" >&2; exit 1 ;;
esac
STAMP="$LW_MODELS/$LW_QUANT/.verified"

sizes_ok() {
    local s f n
    for s in "${SHARDS[@]}"; do
        read -r f n _ <<<"$s"
        [[ -f "$LW_MODELS/$f" && "$(stat -c %s "$LW_MODELS/$f")" == "$n" ]] || return 1
    done
}

verified() {   # stamp written by `verify`, and no shard changed since
    [[ -f "$STAMP" ]] && sizes_ok || return 1
    local s f
    for s in "${SHARDS[@]}"; do
        read -r f _ <<<"$s"
        [[ "$LW_MODELS/$f" -ot "$STAMP" ]] || return 1
    done
}

new_name() {    # original shard file name with -SUFFIX before the shard number (gguf_export.nome_novo)
    local b; b="$(basename "$1")"
    if [[ "$b" =~ ^(.*)(-[0-9]{5}-of-[0-9]{5})\.gguf$ ]]; then echo "${BASH_REMATCH[1]}-$2${BASH_REMATCH[2]}.gguf"
    else echo "${b%.gguf}-$2.gguf"; fi
}
ORIG_STEM="$(basename "$ORIG_GGUF")"; ORIG_STEM="${ORIG_STEM%.gguf}"; ORIG_STEM="${ORIG_STEM%-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9]}"

export_ok() {   # LW_GGUF unset, or an export of LW_QUANT's shards: export.json beside it, the original names plus one suffix, same sizes
    [[ -z "${LW_GGUF:-}" ]] && return 0
    [[ "$GGUF" == *..* ]] && { echo "LW_GGUF must be inside LW_MODELS (no ..): only LW_MODELS is mounted" >&2; return 1; }
    local d s f n suf b tail
    d="$(dirname "$LW_MODELS/$GGUF")"
    [[ -f "$d/export.json" ]] || { echo "No export.json beside $LW_MODELS/$GGUF: not made by 'lw.sh export'" >&2; return 1; }
    b="$(basename "$GGUF")"; tail="$(basename "$ORIG_GGUF")"; tail="${tail#"$ORIG_STEM"}"
    suf="${b#"$ORIG_STEM"-}"; suf="${suf%"$tail"}"
    [[ "$b" == "$ORIG_STEM-$suf$tail" && "$suf" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
        || { echo "LW_GGUF: $b is not $ORIG_STEM-<suffix>$tail (an export of $LW_QUANT)" >&2; return 1; }
    for s in "${SHARDS[@]}"; do
        read -r f n _ <<<"$s"
        [[ "$s" == "$DRAFT" ]] && continue
        f="$(new_name "$f" "$suf")"
        [[ -f "$d/$f" && "$(stat -c %s "$d/$f")" == "$n" ]] || { echo "$d/$f missing or not $n bytes" >&2; return 1; }
    done
}

LW_NGROK="${LW_NGROK:-$HOME/.config/ngrok/ngrok.yml}"
NGROK_DIR="$(dirname "$LW_NGROK")"
NGROK_IMAGE=docker.io/ngrok/ngrok:3.39.17-debian

run_gufo() {   # Gufo's container in the pod (its settings are fixed when the container is made)
    # shellcheck disable=SC2086
    podman run -d --pod "$POD" --name lw-gufo --user 0 "${GPU[@]}" \
        --restart on-failure:3 \
        --health-cmd 'curl -fsS -m 10 http://127.0.0.1:8091/ready' --health-start-period 300s \
        --health-interval 90s --health-timeout 15s --health-retries 3 \
        -v "$LW_MODELS:/models:ro" -e GUFO_MODELS_DIR=/models \
        "$GUFO_IMAGE" gufo serve --host 0.0.0.0 --port 8091 llm --model "/models/$GGUF" "${SPEC_ARGS[@]}" \
        --stall-timeout-ms "${LW_STALL_MS:-120000}" ${LW_GUFO_ARGS:-}
}

case "${1:-}" in
build)
    podman build -t "$PANEL_IMAGE" -f "$REPO/docker/Dockerfile" "$REPO"
    ;;
install)
    for s in "${SHARDS[@]}"; do
        read -r f n _ <<<"$s"
        mkdir -p "$(dirname "$LW_MODELS/$f")"
        if [[ -f "$LW_MODELS/$f" && "$(stat -c %s "$LW_MODELS/$f")" == "$n" ]]; then echo "have $f"; continue; fi
        # Shard 2 of Q8_0 and of UD-Q8_K_XL is the same file (same sha256): hard-link an existing copy
        # of the same size instead of downloading it again. `verify` checks the hash either way.
        same=$(find "$LW_MODELS" -type f -name '*.gguf' -size "${n}c" ! -path "$LW_MODELS/$f" 2>/dev/null | head -1)
        if [[ -n "$same" && ! -e "$LW_MODELS/$f" ]] && ln "$same" "$LW_MODELS/$f"; then echo "linked $f -> $same"; continue; fi
        if [[ "$s" == "$DRAFT" ]]; then url="https://huggingface.co/$DRAFT_REPO/resolve/$DRAFT_REV/$(basename "$f")"
        else url="https://huggingface.co/$HF_REPO/resolve/$HF_REV/$f"; fi
        # -C - resumes a partial download.
        curl -fL -C - --retry 5 --retry-delay 10 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$LW_MODELS/$f" "$url"
    done
    echo "Now: $0 verify"
    ;;
verify)
    rm -f "$STAMP"
    bad=0
    for s in "${SHARDS[@]}"; do
        read -r f n h <<<"$s"
        if [[ ! -f "$LW_MODELS/$f" ]]; then echo "MISSING  $f"; bad=1; continue; fi
        got=$(stat -c %s "$LW_MODELS/$f")
        if [[ "$got" != "$n" ]]; then echo "SIZE     $f: $got of $n bytes"; bad=1; continue; fi
        echo "hashing  $f ..."
        if [[ "$(sha256sum "$LW_MODELS/$f" | cut -d' ' -f1)" == "$h" ]]; then echo "OK       $f"; else echo "SHA256   $f does not match"; bad=1; fi
    done
    [[ $bad == 0 ]] && touch "$STAMP" && echo "All shards verified."
    exit $bad
    ;;
preflight)
    ok=1; say() { printf '%-6s %s\n' "$1" "$2"; [[ "$1" == FAIL ]] && ok=0; true; }
    podman image exists "$GUFO_IMAGE" && say ok "Gufo image $GUFO_IMAGE" || say FAIL "Gufo image missing: podman pull $GUFO_IMAGE"
    podman image exists "$PANEL_IMAGE" && say ok "panel image $PANEL_IMAGE" || say FAIL "panel image missing: $0 build"
    if verified; then say ok "model $LW_QUANT verified ($LW_MODELS/$ORIG_GGUF)$([[ $LW_SPEC == dflash2 ]] && echo ', with the DFlash2 drafter')"
    elif sizes_ok; then say FAIL "model $LW_QUANT complete but not verified: $0 verify"
    else say FAIL "model $LW_QUANT (LW_SPEC=$LW_SPEC) not fully downloaded: $0 install"; fi
    if [[ -n "${LW_GGUF:-}" ]]; then
        export_ok && say warn "serving the exported model $LW_GGUF (edited weights; content not re-checked: lw.sh export NAME --verify)" || say FAIL "LW_GGUF=$LW_GGUF is not an export of $LW_QUANT"
    fi
    [[ $LW_SPEC == off ]] && say ok "drafting off: slowest, safest for Pulse/Trace" \
        || say warn "drafting $LW_SPEC: ~2x faster answers; Pulse/Trace layer reads not yet verified with it (LW_SPEC=off if they fail)"
    [[ -r /dev/kfd && -d /dev/dri ]] && say ok "GPU devices /dev/kfd /dev/dri" || say FAIL "no /dev/kfd or /dev/dri"
    gtt=$(cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | sort -n | tail -1)
    (( ${gtt:-0} > 80 * 1024**3 )) && say ok "GPU can map $((gtt / 1024**3)) GiB (GTT)" || say FAIL "GTT only $((${gtt:-0} / 1024**3)) GiB; the model needs ~62 GB"
    avail=$(awk '/MemAvailable/ {print int($2/1024/1024)}' /proc/meminfo)
    (( avail > 75 )) && say ok "$avail GiB RAM available" || say FAIL "only $avail GiB RAM available; the model needs ~62 GB plus cache"
    podman pod exists "$POD" && say FAIL "pod $POD already exists: $0 down" || say ok "no pod $POD running"
    ss -Htln "sport = :$LW_PORT" | grep -q . && say FAIL "port $LW_PORT in use on the host" || say ok "port $LW_PORT free"
    pgrep -f '(gufo serve|llama-server)' >/dev/null && say warn "another gufo/llama-server runs on the host (memory)" || say ok "no other engine on the host"
    # Gufo calibrates its kernel layout at load time; under other host load it can choose another one.
    load=$(cut -d' ' -f1 /proc/loadavg)
    awk "BEGIN{exit !($load < 2)}" && say ok "host idle (load $load): load-time calibration is clean" || say warn "host load $load: Gufo may calibrate a slower layout; start when idle"
    prof=$(powerprofilesctl get 2>/dev/null || echo unknown)
    [[ $prof == performance ]] && say ok "power profile performance" || say warn "power profile $prof (Gufo's host guide recommends a throughput-performance profile for sustained inference: powerprofilesctl set performance)"
    vram=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | sort -n | tail -1)
    (( ${vram:-0} <= 536870912 )) && say ok "BIOS VRAM carve-out 512 MiB" || say warn "BIOS VRAM carve-out $((vram / 1024**2)) MiB; Gufo recommends the 512 MiB minimum (BIOS setting)"
    [[ "$LW_EDIT" == 1 ]] && say warn "LW_EDIT=1: every client in $LW_NETS may edit the weights" \
        || { grep -q LOCAIS_REDES "$REPO/sandbox.py" && say ok "view-only for $LW_NETS"; } \
        || say FAIL "sandbox.py does not read PESOS_LOCAIS networks: viewers would be able to edit"
    cmdline=$(cat /proc/cmdline)
    [[ $cmdline == *amdgpu.gttsize=* ]] && say ok "amdgpu.gttsize set" \
        || say warn "no amdgpu.gttsize on the kernel command line (GTT is $((gtt / 1024**3)) GiB from ttm.pages_limit; Gufo's guide for 128 GB: amdgpu.gttsize=126976 ttm.pages_limit=32505856)"
    kmaj=$(uname -r | cut -d. -f1); kmin=$(uname -r | cut -d. -f2)
    (( kmaj > 6 || (kmaj == 6 && kmin >= 18) )) && say ok "kernel $(uname -r) (Gufo needs >= 6.18.4; load-hang issue #2042 is < 6.16 only)" || say FAIL "kernel $(uname -r) below Gufo's 6.18.4 minimum"
    fw=$(dpkg-query -W -f '${Version}' linux-firmware 2>/dev/null | grep -oE '^[0-9]{8}')
    [[ -z $fw ]] && say warn "linux-firmware version unknown (needs >= 20260110, not 20251125)" \
        || { (( fw >= 20260110 )) && say ok "linux-firmware $fw (>= 20260110)" || say FAIL "linux-firmware $fw: Gufo needs >= 20260110 (20251125 breaks ROCm on gfx1151)"; }
    echo "gufo cmd: gufo serve --host 127.0.0.1 --port 8091 llm --model /models/$GGUF ${SPEC_ARGS[*]} --stall-timeout-ms ${LW_STALL_MS:-120000} ${LW_GUFO_ARGS:-}"
    [[ $ok == 1 ]] && echo "Ready for: $0 up" || { echo "Not ready."; exit 1; }
    ;;
up)
    verified || { echo "Model $LW_QUANT not verified. Run: $0 install && $0 verify" >&2; exit 1; }
    export_ok || exit 1
    [[ -n "${LW_GGUF:-}" ]] && echo "Serving the exported model $LW_GGUF (not the pinned file)"
    podman pod exists "$POD" && { echo "Pod $POD already exists. Run: $0 down" >&2; exit 1; }
    # One pod, shared network and process namespaces: the panel sees Gufo's pid and its 127.0.0.1:8091.
    # Panel on LW_PORT, Gufo's OpenAI API on 8091 (no key: clients send any token). The panel's
    # "exclusive window" only stops clients inside the pod, not these, while weights are edited.
    podman pod create --name "$POD" --share net,ipc,uts,pid -p "$LW_PORT:8198" -p 8091:8091
    # Gufo, stock image. Drafting per LW_SPEC: Gufo states greedy output is identical with and without it.
    # shellcheck disable=SC2086
    # After a GPU reset Gufo logs event=device_lost and exits with status 75, expecting a supervisor
    # to restart it; --stall-timeout-ms turns a silent GPU hang into the same exit (Gufo docs:
    # troubleshooting.md, server.md). on-failure:3 stops a crash loop. The health check is
    # Gufo's own /ready probe (toolboxes quadlet.md: 300 s start period, 90 s interval); it does
    # no GPU work, and only reports: it never restarts the engine in the middle of an edit.
    # No /dev/accel/accel0: Qwen4 doesn't use the NPU, and Gufo warns heavy GPU+NPU work can hang Strix Halo.
    run_gufo
    # ngrok (optional): Cursor calls custom endpoints from its own servers, so it needs a public HTTPS URL.
    # Policy from ngrok's Cursor guide: no "Bearer <api-key>", no entry (401 before reaching Gufo).
    if [[ -s "$LW_NGROK" ]]; then
        [[ -s "$NGROK_DIR/gufo-api-key" ]] || (umask 077; openssl rand -hex 32 > "$NGROK_DIR/gufo-api-key")
        (umask 077; cat > "$NGROK_DIR/gufo-policy.yml" <<YML
on_http_request:
  - expressions:
      - "!hasReqHeader('Authorization') || getReqHeader('Authorization')[0] != 'Bearer $(cat "$NGROK_DIR/gufo-api-key")'"
    actions:
      - type: deny
        config:
          status_code: 401
YML
)
        # --user 0 = you on the host (rootless), so it can read your 600 files
        podman run -d --pod "$POD" --name lw-ngrok --user 0 --restart on-failure:3 --security-opt label=disable \
            -v "$LW_NGROK:/etc/ngrok/ngrok.yml:ro" -v "$NGROK_DIR/gufo-policy.yml:/etc/ngrok/gufo-policy.yml:ro" \
            "$NGROK_IMAGE" http 8091 --config /etc/ngrok/ngrok.yml --traffic-policy-file /etc/ngrok/gufo-policy.yml \
            --log stdout --log-format logfmt
    fi
    GGML=()
    if [[ -n "${LW_GGML:-}" ]]; then GGML=(-v "$LW_GGML:/opt/lib/libggml-base.so:ro" -e PESOS_GGML=/opt/lib/libggml-base.so); fi
    # Panel: root inside the rootless user namespace (= you on the host), with ptrace for
    # /proc/<pid>/mem and gdb, and NET_ADMIN for its iptables rule. The model files are
    # mounted at the same path as in the Gufo container, because the panel reads the path
    # from Gufo's command line.
    podman run -d --pod "$POD" --name lw-panel \
        --cap-add SYS_PTRACE --cap-add NET_ADMIN --cap-add NET_RAW --security-opt label=disable \
        -v "$REPO:/opt/live-weights" -v "$LW_MODELS:/models:ro" -v lw-state:/etc/pesos-vivo \
        -e PESOS_REDES="$LW_NETS" -e PESOS_LOCAIS="$LW_LOCAIS" "${GGML[@]}" \
        "$PANEL_IMAGE"
    # The Answer edit tab needs the model's token list in answer_edit/vocab.json and nothing in the
    # panel writes it (only examples/answer-swap/probe.py does). Same recipe, from the GGUF.
    # answer_edit/ is per model: remove it after changing LW_QUANT to another tokenizer.
    if [[ ! -s "$REPO/answer_edit/vocab.json" ]]; then
        podman exec lw-panel python -c '
import json, os, sys
from gguf import GGUFReader
f = GGUFReader(sys.argv[1]).fields["tokenizer.ggml.tokens"]
os.makedirs("answer_edit", exist_ok=True)
json.dump([bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data], open("answer_edit/vocab.json", "w"))
' "/models/$GGUF" && echo "Wrote answer_edit/vocab.json (token list for the Answer edit tab)"
    fi
    echo "Started. Loading the model takes a few minutes: $0 logs gufo"
    echo "Panel ($ACCESS): http://$(hostname -I | awk '{print $1}'):$LW_PORT/ from $LW_VIEW_NETS, or http://127.0.0.1:$LW_PORT/ here"
    ;;
export)
    name="${2:-}"; shift 2 || true
    [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "usage: $0 export SUFFIX --pulse-case ID | --edit edicoes/FILE.pvz [gguf_export.py options]" >&2; exit 1; }
    [[ -n "${LW_GGUF:-}" ]] && { echo "Unset LW_GGUF: an export starts from LW_QUANT's original file" >&2; exit 1; }
    verified || { echo "Model $LW_QUANT not verified. Run: $0 verify" >&2; exit 1; }
    mkdir -p "$LW_MODELS/exports"
    # LW_MODELS is mounted read-write here, once: shards with no edit are hard-linked, and a link only
    # works inside one mount. gguf_export.py opens the original shards read-only and refuses to write
    # into their folder. No GPU, no network; Pulse cases and edicoes/ come from this checkout.
    podman run --rm --network none --security-opt label=disable \
        -v "$REPO:/opt/live-weights" -v "$LW_MODELS:/models" -w /opt/live-weights \
        "$PANEL_IMAGE" ionice -c3 python -u gguf_export.py --model "/models/$GGUF" --out "/models/exports/$ORIG_STEM-$name" --suffix "$name" "$@"
    [[ " $* " == *" --dry-run "* || " $* " == *" --verify "* ]] || \
        echo "Serve it with: LW_GGUF=exports/$ORIG_STEM-$name/$(new_name "$GGUF" "$name") $0 up"
    ;;
restart-gufo)   # new Gufo settings (LW_GUFO_ARGS, LW_GGUF, LW_SPEC...) without touching the panel or ngrok (same URL)
    podman pod exists "$POD" || { echo "No pod: $0 up" >&2; exit 1; }
    verified || { echo "Model $LW_QUANT not verified. Run: $0 verify" >&2; exit 1; }
    export_ok || exit 1
    podman rm -f lw-gufo >/dev/null
    run_gufo
    echo "Gufo recreated; loading takes a few seconds to minutes: $0 status"
    ;;
down)
    podman pod rm -f "$POD"
    ;;
logs)
    podman logs -f "lw-${2:-panel}"
    ;;
status)
    podman pod ps --filter name="$POD"; podman ps --pod --filter pod="$POD"
    podman healthcheck run lw-gufo >/dev/null 2>&1 && echo "gufo /ready: ready" || echo "gufo /ready: not ready (loading, or down)"
    if podman container exists lw-ngrok; then
        u="$(podman logs lw-ngrok 2>&1 | grep -o 'url=https://[^ ]*' | tail -1)"
        echo "public API (Cursor): ${u#url=}/v1   key: $(cat "$NGROK_DIR/gufo-api-key")"
    fi
    ;;
*)
    sed -n 2,39p "$0"; exit 1
    ;;
esac
