#!/usr/bin/env python3
"""Local V import DAG and strict Phase-06 allow-list audit for radoxv/ai."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'vendor', 'drift_tests', 'dist', 'build', 'profiles', 'governance', 'verifier', 'bridges', 'tools', '__pycache__'}
IMPORT = re.compile(r'^\s*import\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\s|$|\{)', re.M)
MODULE = re.compile(r'^\s*module\s+([A-Za-z_]\w*)', re.M)
VMOD_NAME = re.compile(r"^\s*name:\s*'([^']+)'", re.M)

# Strict per-module allowed runtime imports (Phase 06 DAG):
# - External runtime dependencies limited strictly to permitted Phase-06 lower layers:
#   radoxv/app, radoxv/base, radoxv/bench, radoxv/check, radoxv/codec, radoxv/collections,
#   radoxv/compute, radoxv/embedded, radoxv/flow, radoxv/inspect, radoxv/kernels,
#   radoxv/linalg, radoxv/memory, radoxv/observe, radoxv/search, radoxv/security,
#   radoxv/state, radoxv/storage, radoxv/tasks, radoxv/tensor (+ audited vlib modules).
# - Strictly acyclic 4-layer internal DAG across all 22 modules (root ai + 21 submodules).
# - Zero imports of drift_v, vlib/log, or any lateral/upper ecosystem repo.
ALLOWED_RUNTIME_IMPORTS = {
    'ai': {
        'base.context',
        'base.errors',
        'base.resources',
        'inspect',
        'memory',
        'security.primitives',
    },
    'ai.models': {
        'ai',
        'base.errors',
        'codec.json',
        'inspect',
        'memory',
        'security.primitives',
        'tensor',
    },
    'ai.tokenizer': {
        'ai',
        'base.errors',
        'codec.text',
        'inspect',
        'memory',
        'security.primitives',
    },
    'ai.kvcache': {
        'ai',
        'base.errors',
        'collections.slots',
        'inspect',
        'memory',
        'memory.pool',
        'tensor',
    },
    'ai.guard': {
        'ai',
        'base.context',
        'base.errors',
        'base.resources',
        'codec.json',
        'codec.schema',
        'inspect',
        'observe',
        'security',
        'security.capabilities',
        'security.primitives',
        'sync',
    },
    'ai.multimodal': {
        'ai',
        'app.media',
        'base.errors',
        'kernels',
        'math',
        'memory',
        'tensor',
    },
    'ai.structured': {
        'ai',
        'base.errors',
        'base.validate',
        'codec.json',
        'codec.schema',
        'inspect',
        'security.primitives',
    },
    'ai.inference': {
        'ai',
        'ai.models',
        'base.context',
        'base.errors',
        'base.resources',
        'compute',
        'inspect',
        'kernels',
        'linalg',
        'math',
        'memory',
        'tensor',
        'time',
    },
    'ai.generate': {
        'ai',
        'ai.models',
        'ai.tokenizer',
        'base.context',
        'base.errors',
        'base.resources',
        'kernels',
        'kernels.random',
        'math',
        'observe',
    },
    'ai.retrieval': {
        'ai',
        'base.context',
        'base.errors',
        'collections.bitset',
        'inspect',
        'math',
        'search',
        'search.analyzer',
        'search.fulltext',
        'search.vector',
        'security.primitives',
    },
    'ai.eval': {
        'ai',
        'base.clock',
        'base.context',
        'base.errors',
        'base.resources',
        'codec.json',
        'codec.text',
        'inspect',
        'kernels',
        'kernels.stats',
        'math',
        'security.primitives',
    },
    'ai.toolcall': {
        'ai',
        'ai.guard',
        'base.context',
        'base.errors',
        'codec.json',
        'codec.schema',
        'inspect',
        'observe',
        'security',
        'security.capabilities',
    },
    'ai.runs': {
        'ai',
        'base.context',
        'base.errors',
        'base.resources',
        'codec',
        'inspect',
        'memory',
        'observe',
        'security.primitives',
        'state',
        'storage.journal',
        'storage.pages',
    },
    'ai.training': {
        'ai',
        'ai.models',
        'base.context',
        'base.errors',
        'compute',
        'inspect',
        'kernels',
        'linalg.autodiff',
        'math',
        'memory',
        'security.primitives',
        'tensor',
    },
    'ai.embodied': {
        'ai',
        'ai.guard',
        'base.errors',
        'inspect',
        'math',
        'observe',
    },
    'ai.serving': {
        'ai',
        'ai.kvcache',
        'base.context',
        'base.errors',
        'compute',
        'kernels',
        'kernels.stats',
        'math',
        'observe',
    },
    'ai.skills': {
        'ai',
        'ai.guard',
        'ai.toolcall',
        'base.errors',
        'codec.schema',
        'security.capabilities',
    },
    'ai.agents': {
        'ai',
        'ai.guard',
        'ai.runs',
        'ai.toolcall',
        'base.context',
        'base.errors',
        'base.resources',
        'inspect',
        'observe',
        'security',
        'security.capabilities',
        'security.sandbox',
    },
    'ai.edge': {
        'ai',
        'ai.inference',
        'ai.models',
        'base.errors',
        'base.resources',
        'compute',
        'math',
        'tensor',
    },
    'ai.tiny': {
        'ai',
        'ai.models',
        'base.errors',
        'embedded.staticmem',
        'inspect',
        'kernels',
        'math',
        'memory',
        'tensor',
        'tensor.quantized',
    },
    'ai.vla': {
        'ai',
        'ai.embodied',
        'ai.models',
        'ai.multimodal',
        'base.context',
        'base.errors',
        'inspect',
        'kernels',
        'kernels.stats',
        'math',
        'tensor',
    },
    'ai.world': {
        'ai',
        'ai.embodied',
        'ai.models',
        'base.context',
        'base.errors',
        'inspect',
        'kernels',
        'kernels.stats',
        'math',
    },
}

EXPECTED_MODULES = set(ALLOWED_RUNTIME_IMPORTS.keys())

ALLOWED_ENTRYPOINT_IMPORTS = set(ALLOWED_RUNTIME_IMPORTS.keys()) | {
    'app.media',
    'base.clock',
    'base.context',
    'base.errors',
    'base.resources',
    'base.validate',
    'check',
    'codec',
    'codec.json',
    'codec.schema',
    'codec.text',
    'collections.bitset',
    'collections.slots',
    'compute',
    'embedded.staticmem',
    'inspect',
    'kernels',
    'kernels.random',
    'kernels.stats',
    'linalg',
    'linalg.autodiff',
    'math',
    'memory',
    'memory.pool',
    'observe',
    'os',
    'search',
    'search.analyzer',
    'search.fulltext',
    'search.vector',
    'security',
    'security.capabilities',
    'security.primitives',
    'security.sandbox',
    'state',
    'storage.journal',
    'storage.pages',
    'tensor',
    'tensor.quantized',
}

FORBIDDEN_PREFIXES = (
    'drift_v',
    'wire',
    'iot',
    'query',
    'energy',
    'geometry',
    'observations',
    'quantum',
    'robotics',
    'science',
    'simulation',
    'syncdata',
    'log',
)


def root_module_name(root: Path) -> str:
    vmod = root / 'v.mod'
    if vmod.is_file():
        m = VMOD_NAME.search(vmod.read_text(encoding='utf-8'))
        if m:
            return m[1]
    return root.name


def module_key_for_path(root: Path, root_mod: str, path: Path) -> str:
    rel_parts = path.parent.relative_to(root).parts
    if not rel_parts:
        return root_mod
    if rel_parts[0] == root_mod:
        return '.'.join(rel_parts)
    return '.'.join((root_mod, *rel_parts))


def scan(root: Path, require_complete: bool = True):
    root_mod = root_module_name(root)
    paths = []
    for p in root.rglob('*.v'):
        rel_parts = p.relative_to(root).parts
        if not rel_parts or rel_parts[0].startswith('.') or rel_parts[0] in EXCLUDED:
            continue
        if any(seg.startswith('.') for seg in rel_parts):
            continue
        paths.append(p)
    modules = {}
    file_mod = {}
    violations = []
    for p in paths:
        if p.name.endswith('_test.v'):
            continue
        rel = str(p.relative_to(root))
        m = MODULE.search(p.read_text(encoding='utf-8'))
        if not m:
            violations.append(f'{rel}: missing module declaration')
            continue
        if m[1] == 'main':
            if not p.relative_to(root).parts or p.relative_to(root).parts[0] != 'examples':
                violations.append(f'{rel}: module main is only allowed under examples/')
            continue
        key = module_key_for_path(root, root_mod, p)
        expected_leaf = key.split('.')[-1]
        if m[1] != expected_leaf:
            violations.append(f'{rel}: declared module {m[1]} does not match directory path {key}')
        modules.setdefault(key, set()).add(m[1])
        file_mod[p] = key

    edges, entrypoints, external = set(), set(), set()
    for mod_key in sorted(modules):
        if mod_key not in ALLOWED_RUNTIME_IMPORTS:
            violations.append(f'undeclared production module {mod_key}')
    if require_complete:
        for expected in sorted(EXPECTED_MODULES - set(modules)):
            violations.append(f'missing expected production module {expected}')
    for p in paths:
        if p.name.endswith('_test.v'):
            continue
        src = file_mod.get(p, '')
        rel = str(p.relative_to(root))
        for dst in IMPORT.findall(p.read_text(encoding='utf-8')):
            if any(dst == pref or dst.startswith(pref + '.') for pref in FORBIDDEN_PREFIXES):
                violations.append(f'{rel} imports forbidden dependency {dst} in production')
            if src in modules:
                allowed = ALLOWED_RUNTIME_IMPORTS.get(src)
                if allowed is None:
                    violations.append(f'{rel}: undeclared production module {src}')
                elif dst not in allowed:
                    violations.append(f'{rel}: disallowed runtime import {dst} from {src}')
                if dst in modules:
                    edges.add((src, dst))
                else:
                    external.add((rel, dst))
            elif dst in modules:
                entrypoints.add((rel, dst))
            else:
                if dst not in ALLOWED_ENTRYPOINT_IMPORTS:
                    violations.append(f'{rel}: disallowed entrypoint import {dst}')
                external.add((rel, dst))

    adj = {n: [] for n in modules}
    for a, b in edges:
        adj[a].append(b)
    visiting, done = set(), set()

    def visit(n):
        if n in visiting:
            violations.append(f'local import cycle through {n}')
            return
        if n in done:
            return
        visiting.add(n)
        for x in adj[n]:
            visit(x)
        visiting.remove(n)
        done.add(n)

    for n in sorted(adj):
        visit(n)

    return {
        'scope': 'direct local source imports with strict Phase-06 DAG and audited vlib allow-list enforcement',
        'modules': sorted(modules),
        'runtime_import_candidates': sorted(edges),
        'entrypoint_import_candidates': sorted(entrypoints),
        'allowed_external_and_vlib_imports': sorted(external),
        'violations': sorted(violations),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--allow-incomplete', action='store_true', help='Skip required module completeness check (pre-implementation only)')
    a = p.parse_args()
    report = scan(a.root.resolve(), require_complete=not a.allow_incomplete)
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report['violations'] else 0)


if __name__ == '__main__':
    main()
