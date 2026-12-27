#!/usr/bin/env python3
"""gguf_export: writes edits as a new GGUF model, for an engine to load like any other.

The new model has the same shards, metadata and layout as the original, under the original's file names with a
suffix before the shard number: Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf with --suffix refusal becomes
Qwen4-35B-A3B-UD-Q8_K_XL-refusal-00001-of-00002.gguf (so the model and quantization stay readable in the name,
and the engine still finds the shards by their -0000N-of-0000M part). Only the edited tensors differ: their data,
and their type when the engine held a BF16 tensor as F16 (see --bf16). Shards with no edit are hard-linked
(same filesystem) or copied. The original files are only read. No engine is needed: everything comes from the
original GGUF plus the saved edit.

  python3 gguf_export.py --model FIRST.gguf --out DIR --suffix S --pulse-case ID [--cases pulse/cases]
  python3 gguf_export.py --model FIRST.gguf --out DIR --suffix S --edit edicoes/NAME.pvz
  python3 gguf_export.py --model FIRST.gguf --out DIR ... --dry-run    lists what would change, writes nothing

--bf16 f16 (default): an edited BF16 tensor is computed the way Gufo holds it (as F16, from the file converted to F16)
and written as F16: the exported bytes are the ones the edited engine had in memory. Same size, so no offset moves;
only the tensor's type field in the header changes (BF16 30 -> F16 1).
--bf16 bf16: the type stays BF16. Pulse: computed on the file's BF16 numbers (what an engine that keeps BF16 holds).
Saved edit: the edited F16 numbers rounded to BF16 (numbers the edit did not change keep their original bytes).
Use it if the engine refuses an F16 tensor where the file has BF16.

export.json in DIR records the source shards, every changed tensor (type before/after, SHA-256 of its new bytes)
and the source of the edit."""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import time
import zipfile
import zlib

import numpy as np

import live_weights as pv

FAMILIAS = ('attn_output', 'ssm_out', 'ffn_down_shexp')     # what Pulse edits (tabs.pulse_FAMILIAS)
PEDACO = 256 << 20                                          # bytes per copy step


# ---------- the original model

def shards(primeiro):
    """Every shard of the model, in order, from the path of any of them."""
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', primeiro)
    if not m:
        return [primeiro]
    achados = sorted(glob.glob(f'{glob.escape(m.group(1))}-*-of-{m.group(2)}.gguf'))
    if len(achados) != int(m.group(2)):
        pv.fim(f'{len(achados)} of {int(m.group(2))} shards found next to {primeiro}')
    return achados


SUFIXO = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')


def nome_novo(arquivo, sufixo):
    """The original's file name with the suffix before the shard number (or before .gguf when there is none).
    sufixo None = the original name (exports made before suffixes existed)."""
    b = os.path.basename(arquivo)
    if sufixo is None:
        return b
    if not SUFIXO.fullmatch(sufixo) or re.search(r'\d{5}-of-\d{5}', sufixo):
        pv.fim(f'Suffix {sufixo!r}: letters, digits, . _ - only, starting with a letter or digit, and no shard number')
    m = re.fullmatch(r'(.*?)(-\d{5}-of-\d{5})?\.gguf', b)
    if not m:
        pv.fim(f'{b}: not a .gguf file name')
    return f'{m.group(1)}-{sufixo}{m.group(2) or ""}.gguf'


def tensores_de(arqs):
    ts = {}
    for a in arqs:
        ts.update(pv.ler_gguf(a))
    return ts


def tronco(ts):
    """Layers that run (MTP/nextn blocks left out)."""
    return {int(n.split('.')[1]) for n in ts if n.startswith('blk.') and '.nextn.' not in n} - \
        {int(n.split('.')[1]) for n in ts if n.startswith('blk.') and '.nextn.' in n}


def _como_motor(t, bf16):
    """The tensor as the edit sees it: BF16 held as F16 (marcar_f16) unless bf16 == 'bf16'."""
    t = dict(t)
    if t['tipo'] == 'BF16' and bf16 == 'f16':
        pv.marcar_f16(t)
    return t


# ---------- edits: {name: (new type, function giving the new bytes)}

def direcoes_caso(pasta, i):
    """{layer: [(direction, strength)]} of a saved Pulse case, with the cases under it (same as tabs._direcoes)."""
    if not i:
        return {}
    if not re.fullmatch(r'[0-9]{8}-[0-9]{6}', str(i)):
        pv.fim(f'unknown case {i!r}')
    c = json.load(open(os.path.join(pasta, i + '.json'), encoding='utf-8'))
    d, V = direcoes_caso(pasta, c.get('base')), np.load(os.path.join(pasta, i + '.npy'))
    for a in c.get('ajuste') or []:
        d.setdefault(a['camada'], []).append((V[a['camada']], c['dose'] if a['modo'] == 'afrouxar' else -c['dose']))
    return d


def cadeia(pasta, i):
    """The case and the ones under it, top first."""
    sai = []
    while i:
        c = json.load(open(os.path.join(pasta, i + '.json'), encoding='utf-8'))
        sai.append({'id': i, 'dose': c.get('dose'), 'ajuste': [[a['camada'], a['modo']] for a in c.get('ajuste') or []], 'pergunta': c.get('pergunta'),
                    'pecas': {a['camada']: a['pecas'] for a in c.get('ajuste') or [] if 'pecas' in a}})
        i = c.get('base')
    return sai


def edicoes_pulse(ts, pasta, caso, bf16='f16'):
    """The weights a Pulse case puts on, from the original file: per layer, the same math as tabs._pulse_poe -> aplicar_direcao."""
    ds, vivas, ed = direcoes_caso(pasta, caso), tronco(ts), {}
    if not ds:
        pv.fim(f'case {caso} turns nothing on (no "ajuste": the pulse found no part to keep)')
    for k in sorted(ds):
        if k not in vivas:
            pv.fim(f'case {caso} edits layer {k}, which is not a trunk layer of this model')
        r, f = ds[k][0] if len(ds[k]) == 1 else (np.array([d for d, _ in ds[k]]), np.array([x for _, x in ds[k]]))
        r = pv.unitaria(r)
        for fam in FAMILIAS:
            n = f'blk.{k}.{fam}.weight'
            if n not in ts:
                continue
            t = _como_motor(ts[n], bf16)
            if not pv.cabe_direcao(t, r):
                continue
            ed[n] = (t['tipo'], lambda t=t, r=r, f=f: pv.direcao_bytes(t, pv.amostra_disco(t, 0, t['bytes']), r, f)[0])
    # the panel records which tensors each layer touched: the same ones, or this is not the model the case was made on
    for x in cadeia(pasta, caso):
        for k, ns in x['pecas'].items():
            aqui = {n for n in ed if n.startswith(f'blk.{k}.')}
            if set(ns) != aqui:
                pv.fim(f'case {x["id"]} edited {sorted(ns)} in layer {k} on the model it was made on; here it would be {sorted(aqui)}')
    return ed


def _xor_guardado(z, e):
    """(position, memory XOR disk) chunks of one tensor of a saved edit (live_weights_server._xor_guardado)."""
    dec, p0 = zlib.decompressobj(), 0
    with z.open(e['arquivo']) as ent:
        while p0 < e['bytes'] and not dec.eof:
            bruto = dec.unconsumed_tail or ent.read(8 << 20)
            if not bruto:
                break
            x = dec.decompress(bruto, 64 << 20)
            if x:
                yield p0, np.frombuffer(x, 'u1')
            p0 += len(x)


def _f16_a_bf16(novo, orig):
    """F16 bytes back to BF16, rounded to nearest even; numbers equal to the original (converted) keep its bytes."""
    a = np.frombuffer(novo, '<f2')
    o = np.frombuffer(orig, '<u2').copy()
    mudou = a != np.frombuffer(pv._bf16_a_f16(orig), '<f2')
    u = a[mudou].astype(np.float32).view(np.uint32).astype(np.uint64)
    o[mudou] = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return o.tobytes()


def edicoes_zip(ts, arq, bf16='f16', modelo=None):
    """A saved edit of the panel (edicoes/*.pvz: memory XOR disk per tensor). The disk side is the bytes as the engine held them:
    for a BF16 tensor saved as F16 that is the file converted to F16."""
    with zipfile.ZipFile(arq) as z:
        man = json.loads(z.read('manifesto.json'))
    if modelo and man['modelo'] != modelo:
        pv.fim(f'This edit belongs to model {man["modelo"]}, not to {modelo} (--any-model to export anyway)')
    ed = {}
    for e in man['tensores']:
        if e['nome'] not in ts:
            pv.fim(f'{e["nome"]} is not in this model')
        t = dict(ts[e['nome']])
        if e['tipo'] == 'F16' and t['tipo'] == 'BF16':
            pv.marcar_f16(t)
        elif e['tipo'] != t['tipo']:
            pv.fim(f'{e["nome"]}: saved as {e["tipo"]}, the file has {t["tipo"]}')
        if e['bytes'] != t['bytes']:
            pv.fim(f'{e["nome"]}: saved {e["bytes"]} bytes, the file has {t["bytes"]}')

        def dados(t=t, e=e):
            with zipfile.ZipFile(arq) as z:
                partes = [(x ^ np.frombuffer(pv.amostra_disco(t, p, len(x)), 'u1')).tobytes() for p, x in _xor_guardado(z, e)]
            b = b''.join(partes)
            if len(b) != t['bytes']:
                pv.fim(f'{e["nome"]}: the saved edit has {len(b)} bytes, expected {t["bytes"]}')
            if t.get('de_bf16') and bf16 == 'bf16':
                with open(t['arq'], 'rb') as f:
                    f.seek(t['pos'])
                    b = _f16_a_bf16(b, f.read(t['bytes']))
            return b
        ed[e['nome']] = ('BF16' if t.get('de_bf16') and bf16 == 'bf16' else t['tipo'], dados)
    return ed, man


# ---------- writing

def _copiar(origem, destino):
    """Byte copy in steps, without filling the page cache with the whole model."""
    with open(origem, 'rb') as fo, open(destino, 'wb') as fd:
        tam, p = os.fstat(fo.fileno()).st_size, 0
        while p < tam:
            n = min(PEDACO, tam - p)
            try:
                feito = os.copy_file_range(fo.fileno(), fd.fileno(), n, p, p)
            except OSError:
                feito = os.pwrite(fd.fileno(), os.pread(fo.fileno(), n, p), p)
            if feito <= 0:
                pv.fim(f'copy of {origem} stopped at byte {p}')
            os.fdatasync(fd.fileno())
            for x in (fo, fd):
                os.posix_fadvise(x.fileno(), p, feito, os.POSIX_FADV_DONTNEED)
            p += feito


def exportar(primeiro, saida, edicoes, fonte, sufixo, copiar=False, forcar=False, avisa=print):
    """Writes the model with the edits into the folder saida. edicoes: {name: (type, bytes function)}. Returns the manifest."""
    arqs = shards(primeiro)
    ts = tensores_de(arqs)
    for n, (tipo, _) in edicoes.items():
        if n not in ts:
            pv.fim(f'{n} is not in the model')
        if '.nextn.' in n:
            pv.fim(f'{n} is in the MTP block, which the export leaves untouched')
        t = ts[n]
        if tipo != t['tipo'] and {tipo, t['tipo']} != {'BF16', 'F16'}:
            pv.fim(f'{n}: {t["tipo"]} -> {tipo} would change its size')
    saida = os.path.abspath(saida)
    if os.path.realpath(saida) == os.path.realpath(os.path.dirname(os.path.abspath(arqs[0]))):
        pv.fim('The output folder is the folder of the original model: choose another one.')
    os.makedirs(saida, exist_ok=True)
    for a in arqs:
        d = os.path.join(saida, nome_novo(a, sufixo))
        if os.path.lexists(d) and not forcar:
            pv.fim(f'{d} already exists (--force replaces it)')
    if os.path.exists(os.path.join(saida, 'export.json')):
        os.remove(os.path.join(saida, 'export.json'))    # a half-written export must not look finished
    man = {'criado': time.strftime('%Y-%m-%d %H:%M:%S'), 'fonte': fonte, 'bf16': fonte.get('bf16'), 'sufixo': sufixo,
           'original': [{'arquivo': os.path.basename(a), 'novo': nome_novo(a, sufixo), 'bytes': os.path.getsize(a)} for a in arqs], 'tensores': []}
    for a in arqs:
        d = os.path.join(saida, nome_novo(a, sufixo))
        aqui = sorted((n for n in edicoes if ts[n]['arq'] == a), key=lambda n: ts[n]['pos'])
        for x in (d, d + '.tmp'):
            if os.path.lexists(x):
                os.remove(x)                    # never write through an old hard link into the original
        if not aqui:
            if not copiar:
                try:
                    os.link(a, d)
                    avisa(f'linked   {os.path.basename(d)}  (= {os.path.basename(a)})')
                    continue
                except OSError:
                    pass
            avisa(f'copying  {os.path.basename(a)} -> {os.path.basename(d)} ({os.path.getsize(a) / 2**30:.1f} GB)')
            _copiar(a, d + '.tmp')
            os.replace(d + '.tmp', d)
            continue
        avisa(f'copying  {os.path.basename(a)} -> {os.path.basename(d)} ({os.path.getsize(a) / 2**30:.1f} GB), then {len(aqui)} edited tensor(s)')
        _copiar(a, d + '.tmp')
        with open(d + '.tmp', 'r+b') as f:
            for n in aqui:
                t, (tipo, dados) = ts[n], edicoes[n]
                b = dados()
                if len(b) != t['bytes']:
                    pv.fim(f'{n}: {len(b)} bytes, expected {t["bytes"]}')
                os.pwrite(f.fileno(), b, t['pos'])
                if tipo != t['tipo']:
                    os.pwrite(f.fileno(), struct.pack('<I', pv.NUM_TIPO[tipo]), t['campo'])
                man['tensores'].append({'nome': n, 'arquivo': os.path.basename(a), 'tipo_original': t['tipo'], 'tipo': tipo,
                                        'bytes': t['bytes'], 'sha256': hashlib.sha256(b).hexdigest(),
                                        'bytes_diferentes': int((np.frombuffer(b, 'u1') != np.frombuffer(_original(t), 'u1')).sum())})
            os.fsync(f.fileno())
        conferir(d + '.tmp', a, {x['nome']: x for x in man['tensores'] if x['arquivo'] == os.path.basename(a)})
        os.replace(d + '.tmp', d)
    json.dump(man, open(os.path.join(saida, 'export.json'), 'w'), indent=1, ensure_ascii=False)
    return man


def _original(t):
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'])
        return f.read(t['bytes'])


def conferir(novo, original, mudados):
    """Header of the new shard: same tensors, offsets and sizes as the original; types only where changed; edited data as recorded."""
    a, b = pv.ler_gguf(original), pv.ler_gguf(novo)
    if os.path.getsize(novo) != os.path.getsize(original) or list(a) != list(b):
        pv.fim(f'{novo}: size or tensor list differs from the original')
    for n, t in a.items():
        u = b[n]
        if (t['pos'], t['dims'], t['bytes']) != (u['pos'], u['dims'], u['bytes']):
            pv.fim(f'{novo}: {n} moved or changed shape')
        if u['tipo'] != (mudados[n]['tipo'] if n in mudados else t['tipo']):
            pv.fim(f'{novo}: {n} has type {u["tipo"]}')
    for n, m in mudados.items():
        if hashlib.sha256(_original(b[n])).hexdigest() != m['sha256']:
            pv.fim(f'{novo}: {n} was not written as computed')


def verificar(primeiro, pasta, edicoes=None, avisa=print):
    """Checks an exported model against the original, byte by byte: every byte is the same except the data and the type field of
    the tensors in export.json; gguf.GGUFReader reads every new shard with the same metadata, names, shapes and offsets;
    the edited data has the recorded SHA-256 and, given edicoes, equals what they compute now. Returns the names that differ."""
    from gguf import GGUFReader
    man = json.load(open(os.path.join(pasta, 'export.json'), encoding='utf-8'))
    feitos = {x['nome']: x for x in man['tensores']}
    achados = set()
    for a in shards(primeiro):
        d = os.path.join(pasta, nome_novo(a, man.get('sufixo')))
        ta, td = pv.ler_gguf(a), pv.ler_gguf(d)
        aqui = {n for n in feitos if feitos[n]['arquivo'] == os.path.basename(a)}
        livre = sorted([(ta[n]['pos'], ta[n]['pos'] + ta[n]['bytes']) for n in aqui] +
                       [(ta[n]['campo'], ta[n]['campo'] + 4) for n in aqui if feitos[n]['tipo'] != feitos[n]['tipo_original']])
        if os.path.getsize(a) != os.path.getsize(d):
            pv.fim(f'{d}: size differs')
        if os.path.samefile(a, d):
            if aqui:
                pv.fim(f'{d} is the original file but should have edits')
            avisa(f'same file (hard link)  {os.path.basename(d)}')
        else:
            with open(a, 'rb') as fa, open(d, 'rb') as fd:
                tam, p = os.path.getsize(a), 0
                while p < tam:
                    n = min(64 << 20, tam - p)
                    x, y = np.frombuffer(os.pread(fa.fileno(), n, p), 'u1'), np.frombuffer(os.pread(fd.fileno(), n, p), 'u1')
                    dif = x != y
                    for i, j in livre:
                        if i < p + n and j > p:
                            dif[max(i, p) - p:min(j, p + n) - p] = False
                    if dif.any():
                        k = p + int(np.argmax(dif))
                        pv.fim(f'{d}: byte {k} differs outside the edited tensors')
                    for f in (fa, fd):
                        os.posix_fadvise(f.fileno(), p, n, os.POSIX_FADV_DONTNEED)
                    p += n
            avisa(f'bytes ok outside {len(aqui)} edited tensor(s)  {os.path.basename(d)}')
        ra, rd = GGUFReader(a), GGUFReader(d)
        if [(k, f.types) for k, f in ra.fields.items()] != [(k, f.types) for k, f in rd.fields.items()]:
            pv.fim(f'{d}: metadata keys differ')
        for k, f in ra.fields.items():
            g = rd.fields[k]
            if len(f.parts) != len(g.parts) or any(bytes(f.parts[i]) != bytes(g.parts[i]) for i in f.data):
                pv.fim(f'{d}: metadata {k} differs')
        for u, v in zip(ra.tensors, rd.tensors):
            mud = u.name in aqui
            tipo = pv.NUM_TIPO[feitos[u.name]['tipo']] if mud else int(u.tensor_type)
            if (u.name, list(u.shape), u.data_offset, u.n_bytes) != (v.name, list(v.shape), v.data_offset, v.n_bytes) or int(v.tensor_type) != tipo:
                pv.fim(f'{d}: tensor {u.name} differs in the header')
            if mud:
                b = bytes(np.asarray(v.data).view('u1').reshape(-1))
                if hashlib.sha256(b).hexdigest() != feitos[u.name]['sha256']:
                    pv.fim(f'{d}: {u.name} differs from export.json')
                if edicoes is not None and edicoes[u.name][1]() != b:
                    pv.fim(f'{d}: {u.name} differs from the edit computed now')
                achados.add(u.name)
        avisa(f'GGUFReader ok: {len(rd.tensors)} tensors, {len(rd.fields)} keys  {os.path.basename(d)}')
    if achados != set(feitos) or (edicoes is not None and set(edicoes) != achados):
        pv.fim(f'edited tensors do not match: {sorted(achados ^ set(feitos))}')
    return achados


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--model', required=True, help='first shard of the original model')
    a.add_argument('--out', required=True, help='folder for the new model (not the folder of the original)')
    a.add_argument('--suffix', help='added to the original file names, before the shard number (required to export)')
    a.add_argument('--verify', action='store_true', help='check an export already in --out against the original (reads both whole); with the source, also recomputes the edits')
    q = a.add_mutually_exclusive_group()
    q.add_argument('--pulse-case', metavar='ID', help='a saved Pulse case (with the cases it starts from)')
    q.add_argument('--edit', metavar='FILE.pvz', help='a saved edit of the panel (edicoes/)')
    a.add_argument('--cases', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pulse', 'cases'), help='folder of the Pulse cases')
    a.add_argument('--bf16', choices=('f16', 'bf16'), default='f16', help='how to write edited BF16 tensors (see above; default f16)')
    a.add_argument('--copy', action='store_true', help='copy unchanged shards instead of hard-linking them')
    a.add_argument('--force', action='store_true', help='replace files already in --out')
    a.add_argument('--any-model', action='store_true', help='export a saved edit made on another model file name')
    a.add_argument('--dry-run', action='store_true', help='only list what would change')
    a = a.parse_args(argv)
    ts = tensores_de(shards(a.model))
    if a.verify and not (a.pulse_case or a.edit):
        verificar(a.model, a.out)
        print('export verified')
        return
    if not (a.pulse_case or a.edit):
        pv.fim('one of --pulse-case or --edit is needed')
    if not a.verify:
        if not a.suffix:
            pv.fim('--suffix is needed: the new files are named like the original, with it before the shard number')
        print(f'name     {nome_novo(a.model, a.suffix)}  (from {os.path.basename(a.model)})')
    if a.pulse_case:
        ed = edicoes_pulse(ts, a.cases, a.pulse_case, a.bf16)
        fonte = {'pulse_case': a.pulse_case, 'casos': cadeia(a.cases, a.pulse_case)}
    else:
        ed, m = edicoes_zip(ts, a.edit, a.bf16, None if a.any_model else os.path.basename(a.model))
        fonte = {'edit': os.path.basename(a.edit), 'criado': m['criado'], 'modelo': m['modelo']}
    fonte['bf16'] = a.bf16
    if a.verify:
        verificar(a.model, a.out, ed)
        print('export verified, edits recomputed')
        return
    for n in sorted(ed, key=lambda n: (ts[n]['arq'], ts[n]['pos'])):
        print(f'{"edit":8} {n:32} {ts[n]["tipo"]:>5} -> {ed[n][0]:5} {ts[n]["bytes"] / 2**20:7.1f} MB  {os.path.basename(ts[n]["arq"])}')
    if a.dry_run:
        return
    man = exportar(a.model, a.out, ed, fonte, a.suffix, a.copy, a.force)
    print(f'{len(man["tensores"])} tensor(s) edited; model in {os.path.abspath(a.out)} (first shard: {man["original"][0]["novo"]})')


if __name__ == '__main__':
    main()
