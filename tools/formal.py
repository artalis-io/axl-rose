#!/usr/bin/env python3
"""Formal checks (make formal-check): Lean proofs over tables exported from the
C code, and TLC model checking, per area of formal/.

  formal.py --build BUILD --output DIR [--area NAME ...] [--skip NAME ...] [--slow]
            [--group NAME]
  formal.py --build BUILD --regenerate     rewrite the *Data.lean tables
  formal.py --review                       re-pin source-map.json after review
  formal.py --fetch DIR                    fetch the pinned TLC and Lean into DIR

Tools come from XLM_LEAN, XLM_TLA_JAR and XLM_JAVA (default: java); their
versions and checksums must match formal/tools.json. For each area:
1. Its Lean files contain no sorry, admit or axiom, and every C file in its
   source-map.json still has the reviewed SHA-256: a code change needs a
   review of the model before the check passes again.
2. The area's driver (BUILD/formal_<area>, built from formal/<area>/driver.c
   against the library) regenerates the data table, which must equal the
   committed one.
3. Lean checks the theorems. Table theorems must use no axioms at all, and
   the others only propext, Quot.sound and Classical.choice. A copy of the
   table with one row removed must make Lean fail.
   Each C mutant in checks.json ("c_mutants") applies one edit to a copy of
   the library sources, rebuilds the driver from them, regenerates the table
   and requires Lean to fail with a proof error in the named theorem: the
   proof depends on that C check.
4. TLC checks every configuration in checks.json: "ok" ones completely,
   including liveness; buggy and witness ones must be violated on the named
   invariant ("temporal" for liveness), through the listed events in order.
5. CBMC ("cbmc" in checks.json) checks each entry of the area's harness
   against the library sources: every property must hold and every loop be
   fully unwound. Each CBMC mutant edits a copy of the sources and must make
   its named check fail. A cursor rule lists the only functions of a file
   that may name the parser cursor; a mutant of it must be refused.
A JSON report with tool, input and source hashes is written to the output
directory. CBMC comes from XLM_CBMC (default: cbmc on PATH), with goto-cc and
goto-instrument beside it; its version must match formal/tools.json.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / 'formal'
ALLOWED_AXIOMS = {'propext', 'Quot.sound', 'Classical.choice'}


# Run the CBMC checks marked "slow" (many minutes, several GB); off in CI.
SLOW = False
# Run only the CBMC checks (and their mutants) of this group; a check without
# "group" in checks.json is in "main". None runs every group.
GROUP = None

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(command, timeout=1800, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=timeout, **kwargs)


def fail(message, log=''):
    if log:
        print(log[-20000:])
    raise SystemExit('formal: ' + message)


def pins():
    return json.loads((FORMAL / 'tools.json').read_text(encoding='utf-8'))


def lean_host():
    system, machine = platform.system(), platform.machine()
    if system == 'Linux' and machine in ('x86_64', 'AMD64'):
        return 'linux'
    if system == 'Darwin' and machine == 'arm64':
        return 'darwin_aarch64'
    fail('no pinned Lean build for %s %s' % (system, machine))


def fetch(directory):
    """Downloads the pinned tools, checks their SHA-256 and prints the
    environment for formal-check."""
    p = pins()
    d = Path(directory).resolve()
    d.mkdir(parents=True, exist_ok=True)
    host = p['lean'][lean_host()]
    for name, url, want in (('tla2tools.jar', p['tlc']['url'], p['tlc']['sha256']),
                            ('lean.tar.zst', host['url'], host['sha256'])):
        path = d / name
        if not path.exists() or sha256(path) != want:
            with urllib.request.urlopen(url, timeout=300) as r, open(path, 'wb') as f:
                shutil.copyfileobj(r, f)
        if sha256(path) != want:
            fail('checksum mismatch for ' + name)
    if not (d / host['dir']).exists():
        result = run(['tar', '-xf', d / 'lean.tar.zst', '-C', d])
        if result.returncode:
            fail('cannot extract Lean (tar needs zstd support)', result.stdout + result.stderr)
    print('XLM_TLA_JAR=%s' % (d / 'tla2tools.jar'))
    print('XLM_LEAN=%s' % (d / host['dir'] / 'bin' / 'lean'))
    cbmc = p['cbmc'].get(lean_host())
    if cbmc:  # elsewhere: install CBMC p['cbmc']['version'] and set XLM_CBMC
        path = d / 'cbmc.deb'
        if not path.exists() or sha256(path) != cbmc['sha256']:
            with urllib.request.urlopen(cbmc['url'], timeout=300) as r, open(path, 'wb') as f:
                shutil.copyfileobj(r, f)
        if sha256(path) != cbmc['sha256']:
            fail('checksum mismatch for cbmc.deb')
        result = run(['dpkg-deb', '-x', path, d / 'cbmc'])
        if result.returncode:
            fail('cannot extract CBMC', result.stdout + result.stderr)
        print('XLM_CBMC=%s' % (d / 'cbmc' / 'usr' / 'bin' / 'cbmc'))


def areas():
    return sorted(p.name for p in FORMAL.iterdir() if (p / 'checks.json').exists())


def data_lean(area, namespace, exported):
    text = 'import Std\nnamespace %s\n' % namespace
    for key in sorted(exported):
        text += 'def %s : List (List Nat) := %s\n' % (key, json.dumps(exported[key]).replace(' ', ''))
    return text + 'end %s\n' % namespace


def namespace_of(area):
    return 'Xlm' + ''.join(w.capitalize() for w in re.split(r'[-_]', area))


def regenerated(area, build):
    driver = Path(build).resolve() / ('formal_' + area)
    result = run([driver])
    if result.returncode:
        fail('driver failed: ' + str(driver), result.stdout + result.stderr)
    return data_lean(area, namespace_of(area), json.loads(result.stdout)), driver


def source_check(area):
    model = FORMAL / area
    for path in model.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            fail('unreviewed Lean assumption in %s/%s' % (area, path.name))
    mapping = json.loads((model / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if sha256(ROOT / file) != wanted:
            fail('%s changed since the %s model was reviewed: review formal/%s, then run '
                 'tools/formal.py --review' % (file, area, area))
    return mapping


def review():
    for area in areas():
        path = FORMAL / area / 'source-map.json'
        mapping = json.loads(path.read_text(encoding='utf-8'))
        mapping['files'] = {f: sha256(ROOT / f) for f in mapping['files']}
        path.write_text(json.dumps(mapping, indent=2) + '\n', encoding='utf-8')
        print('re-pinned', path.relative_to(ROOT))


# Kernel evaluation of the `decide` tables recurses once per row. Lean's default
# thread stack is platform dependent (enough on macOS, not on Linux x86-64), so
# set it explicitly, with a wide margin over what the tables need.
LEAN_STACK_KB = 65536


def lean_command(lean):
    return [lean, '-s', str(LEAN_STACK_KB)]


def check_lean(area, cfg, lean, output, record):
    lean = lean_command(lean)
    model = FORMAL / area
    data, main = cfg.get('data'), cfg['main']
    if data:
        stem = data[:-len('.lean')]
        result = record('lean-data', lean + ['-o', output / (stem + '.olean'), model / data])
        if result.returncode:
            fail(area + ': Lean data does not compile', result.stdout + result.stderr)
    env = dict(os.environ, LEAN_PATH=str(output))
    result = record('lean', lean + [model / main], env=env)
    log = result.stdout + result.stderr
    if result.returncode or 'error' in log:
        fail(area + ': Lean proof failed', log)
    found = {}
    for name, deps in re.findall(r"'[\w.]*?\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])", log):
        found[name] = set() if deps.startswith('does not') else set(
            x.strip() for x in deps[deps.index('[') + 1:-1].split(','))
    for name in cfg['theorems']:
        if name not in found:
            fail('%s: theorem %s not checked' % (area, name), log)
        if name in cfg['axiom_free'] and found[name]:
            fail('%s: table theorem %s uses axioms %s' % (area, name, sorted(found[name])))
        if found[name] - ALLOWED_AXIOMS:
            fail('%s: %s uses axioms %s' % (area, name, sorted(found[name] - ALLOWED_AXIOMS)))
    report = {'theorems': {n: sorted(found[n]) for n in cfg['theorems']}}
    report['lean_mutants'] = check_lean_mutants(area, cfg, lean, output, record, env)
    if not data:
        return report
    # Mutation: a table missing its first row must not prove.
    mutant = output / 'missing-row'
    mutant.mkdir()
    text = (model / data).read_text(encoding='utf-8')
    changed = re.sub(r':= \[\[[0-9,]*\],', ':= [', text, count=1)
    if changed == text:
        fail(area + ': row mutation did not apply')
    (mutant / data).write_text(changed, encoding='utf-8', newline='\n')
    result = record('lean-mutant-data', lean + ['-o', mutant / (stem + '.olean'), mutant / data])
    if result.returncode:
        fail(area + ': mutated data does not compile', result.stdout + result.stderr)
    result = record('lean-mutant', lean + [model / main], env=dict(os.environ, LEAN_PATH=str(mutant)))
    log = result.stdout + result.stderr
    if not result.returncode:
        fail(area + ': Lean accepted a table with a missing row')
    # The rejection must be a proof error, not a crash such as a stack overflow.
    if 'error:' not in log or 'Stack overflow' in log:
        fail(area + ': Lean did not reject the missing row with a proof error', log)
    report['missing_row_rejected'] = True
    return report


def check_lean_mutants(area, cfg, lean, output, record, env):
    """Edits of the Lean model that must make the named theorem fail."""
    model = FORMAL / area
    owner = theorem_spans(model / cfg['main'])
    results = []
    for m in cfg.get('lean_mutants', []):
        text = (model / cfg['main']).read_text(encoding='utf-8')
        if text.count(m['from']) != 1:
            fail('%s: Lean mutant %s does not apply exactly once' % (area, m['name']))
        d = output / ('lean-mutant-' + m['name'])
        d.mkdir()
        (d / cfg['main']).write_text(text.replace(m['from'], m['to']), encoding='utf-8', newline='\n')
        result = record('lean-mutant-' + m['name'], lean + [d / cfg['main']], env=env)
        log = result.stdout + result.stderr
        failing = sorted({owner.get(int(n)) or '?' for n in re.findall(r':(\d+):\d+: error', log)})
        if not result.returncode or 'Stack overflow' in log or m['theorem'] not in failing:
            fail('%s: Lean mutant %s did not fail %s (failing: %s)' % (area, m['name'], m['theorem'], failing), log)
        results.append({'name': m['name'], 'failing_theorems': failing})
        print('  Lean mutant %s: rejected by %s' % (m['name'], ', '.join(failing)))
    return results


def theorem_spans(path):
    """Name of the theorem each line of a Lean file belongs to."""
    owner, current = {}, None
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        m = re.match(r'theorem (\w+)', line)
        if m:
            current = m.group(1)
        elif re.match(r'(def|inductive|#print|end|namespace|/-)', line):
            current = None
        owner[number] = current
    return owner


def check_c_mutants(area, cfg, lean, output, record):
    model = FORMAL / area
    data, main = cfg['lean']['data'], cfg['lean']['main']
    stem = data[:-len('.lean')]
    owner = theorem_spans(model / main)
    cc = os.environ.get('CC', 'cc')
    results = []
    for m in cfg.get('c_mutants', []):
        d = output / ('mutant-' + m['name'])
        shutil.copytree(ROOT / 'src', d / 'src')
        shutil.copytree(ROOT / 'include', d / 'include')
        target = d / m['file']
        text = target.read_text(encoding='utf-8')
        if text.count(m['from']) != 1:
            fail('%s: mutant %s does not apply exactly once to %s' % (area, m['name'], m['file']))
        target.write_text(text.replace(m['from'], m['to']), encoding='utf-8', newline='\n')
        includes = [x for sub in ('include', 'src/core', 'src/model', 'src/engine') for x in ('-I', d / sub)]
        driver = d / 'driver'
        result = record('mutant-%s-build' % m['name'],
                        [cc, '-std=c11', '-O2'] + includes + [model / 'driver.c'] +
                        [d / f for f in cfg['driver_sources']] + ['-lm', '-o', driver])
        if result.returncode:
            fail('%s: mutant %s does not build' % (area, m['name']), result.stdout + result.stderr)
        result = record('mutant-%s-driver' % m['name'], [driver])
        if result.returncode:
            fail('%s: mutant %s driver failed' % (area, m['name']), result.stdout + result.stderr)
        (d / data).write_text(data_lean(area, namespace_of(area), json.loads(result.stdout)),
                              encoding='utf-8', newline='\n')
        result = record('mutant-%s-data' % m['name'], lean + ['-o', d / (stem + '.olean'), d / data])
        if result.returncode:
            fail('%s: mutant %s data does not compile' % (area, m['name']), result.stdout + result.stderr)
        result = record('mutant-%s-lean' % m['name'], lean + [model / main],
                        env=dict(os.environ, LEAN_PATH=str(d)))
        log = result.stdout + result.stderr
        failing = sorted({owner.get(int(n)) or '?' for n in re.findall(r':(\d+):\d+: error', log)})
        if not result.returncode or 'Stack overflow' in log or not failing:
            fail('%s: Lean did not reject mutant %s with a proof error' % (area, m['name']), log)
        if m['theorem'] not in failing:
            fail('%s: mutant %s failed %s, not %s' % (area, m['name'], failing, m['theorem']), log)
        results.append({'name': m['name'], 'file': m['file'], 'failing_theorems': failing})
        print('  C mutant %s: rejected by %s' % (m['name'], ', '.join(failing)))
    return results


def cursor_offenders(text, rule):
    """Functions outside rule['functions'] that name the cursor."""
    current, bad = None, set()
    for line in text.splitlines():
        m = re.match(r'^[A-Za-z_][\w \*]*?\b(\w+)\([^;]*$', line)
        if m and not line.startswith(' '):
            current = m.group(1)
        if re.search(rule['pattern'], line) and current not in rule['functions']:
            bad.add(current)
    return sorted(bad, key=str)


def c_literals(text):
    """The string literals in C source text, as spelled."""
    return re.findall(r'"((?:[^"\\\n]|\\.)*)"', text)


def literal_offenders(rule):
    """Literals compared in rule['functions'] (functions or arrays) that the
    harness table rule['table'] lacks. Error messages (rule['messages'],
    calls whose literals are not compared) are left out."""
    source = (ROOT / rule['file']).read_text(encoding='utf-8')
    used = set()
    for name in rule['functions']:
        m = (re.search(r'^static [^\n]*\b%s\([\s\S]*?^\}$' % re.escape(name), source, re.M) or
             re.search(r'^static [^\n]*\b%s\[[^;]*;' % re.escape(name), source, re.M))
        if not m:
            fail('%s: no function or array %s' % (rule['file'], name))
        body = re.sub(r'\b(%s)\("(?:[^"\\]|\\.)*"' % '|'.join(rule['messages']), '', m.group(0))
        used.update(c_literals(body))
    harness = (FORMAL / rule['area'] / rule['harness']).read_text(encoding='utf-8')
    m = re.search(r'\b%s\[\] = \{([\s\S]*?)\};' % re.escape(rule['table']), harness)
    if not m:
        fail('%s: no table %s' % (rule['harness'], rule['table']))
    return sorted(used - set(c_literals(m.group(1))))


def cbmc_tools():
    cbmc = Path(os.environ.get('XLM_CBMC') or shutil.which('cbmc') or
                fail('set XLM_CBMC (tools/formal.py --fetch DIR, or install CBMC)'))
    return cbmc, cbmc.parent / 'goto-cc', cbmc.parent / 'goto-instrument'


def cbmc_build(area, cfg, src_root, output, record, tag, length):
    """The area's harness and sources, from the tree at src_root, as one goto
    program whose inputs are at most length bytes (XLM_CBMC_LEN)."""
    _, goto_cc, _ = cbmc_tools()
    c = cfg['cbmc']
    includes = ['-D_FORTIFY_SOURCE=0', '-I', src_root / 'include', '-I', src_root / 'src/core',
                '-I', src_root / 'src/model']
    objects = []
    tag = '%s-%d' % (tag, length)
    units = [(FORMAL / area / c['harness'], ['-DXLM_CBMC_LEN=%d' % length])]
    units += [(src_root / f, flags) for f, flags in c['sources'].items()]
    for i, (source, flags) in enumerate(units):
        obj = output / ('%s-%d.o' % (tag, i))
        result = record('cbmc-%s-cc-%d' % (tag, i), [goto_cc] + includes + flags + ['-c', source, '-o', obj])
        if result.returncode:
            fail('%s: goto-cc failed on %s' % (area, source), result.stdout + result.stderr)
        objects.append(obj)
    program = output / (tag + '.gb')
    result = record('cbmc-%s-link' % tag, [goto_cc] + objects + ['-o', program])
    if result.returncode:
        fail('%s: goto-cc link failed' % area, result.stdout + result.stderr)
    return program


def cbmc_run(area, cfg, program, check, output, record, tag):
    cbmc, _, goto_instrument = cbmc_tools()
    c = cfg['cbmc']
    target = program
    if check.get('replace'):
        target = output / ('%s-%s.gb' % (tag, check['function']))
        swaps = [x for r in check['replace'] for x in ('--replace-calls', r)]
        result = record('cbmc-%s-%s-instrument' % (tag, check['function']),
                        [goto_instrument] + swaps + [program, target])
        if result.returncode:
            fail('%s: goto-instrument failed for %s' % (area, check['function']),
                 result.stdout + result.stderr)
    # Every loop runs at most length + 1 times unless the check says
    # otherwise; --unwinding-assertions proves that the bounds are enough.
    unwind = check.get('unwind', check['length'] + 2)
    unwindset = check.get('unwindset', c['unwindset'])
    result = record('cbmc-%s-%s' % (tag, check['function']),
                    [cbmc, target, '--function', check['function']] + c['flags'] +
                    check.get('flags', []) + ['--unwind', str(unwind), '--unwindset', unwindset],
                    timeout=3600)
    log = result.stdout + result.stderr
    counts = re.search(r'\*\* (\d+) of (\d+) failed', log)
    return result.returncode, log, (int(counts.group(2)) if counts else None)


def check_cbmc(area, cfg, output, record):
    cbmc, _, _ = cbmc_tools()
    want = pins()['cbmc']['version']
    version = run([cbmc, '--version'])
    if version.returncode or not version.stdout.startswith(want + ' '):
        fail('CBMC is not version ' + want, version.stdout + version.stderr)
    c = cfg['cbmc']
    rule = c.get('cursor')
    if rule:
        text = (ROOT / rule['file']).read_text(encoding='utf-8')
        bad = cursor_offenders(text, rule)
        if bad:
            fail('%s: %s names the cursor outside the checked functions: %s' %
                 (area, rule['file'], bad))
    literals = c.get('literals')
    if literals:
        missing = literal_offenders(dict(literals, area=area, harness=c['harness']))
        if missing:
            fail('%s: %s lacks literals the layout checks use: %s' %
                 (area, literals['table'], ', '.join('"%s"' % s for s in missing)))
    programs = {}
    results = {'version': version.stdout.strip(), 'checks': [], 'mutants': []}
    for check in c['checks']:
        if GROUP and check.get('group', 'main') != GROUP:
            continue
        if check.get('slow') and not SLOW:
            print('  CBMC %s: slow, left out (--slow runs it)' % check['function'])
            results['checks'].append({'function': check['function'], 'skipped': 'slow'})
            continue
        n = check['length']
        if n not in programs:
            programs[n] = cbmc_build(area, cfg, ROOT, output, record, 'tree', n)
        start = time.monotonic()
        code, log, total = cbmc_run(area, cfg, programs[n], check, output, record, 'tree-%d' % n)
        if code or 'VERIFICATION SUCCESSFUL' not in log:
            fail('%s: CBMC check %s failed' % (area, check['function']), log)
        results['checks'].append({'function': check['function'], 'length': n, 'properties': total,
                                  'seconds': round(time.monotonic() - start, 1)})
        print('  CBMC %s (%d bytes): %s properties hold' % (check['function'], n, total))
    for m in c.get('mutants', []):
        if GROUP and m['check'] != 'cursor' and next(
                x for x in c['checks'] if x['function'] == m['check']).get('group', 'main') != GROUP:
            continue
        d = output / ('cbmc-mutant-' + m['name'])
        shutil.copytree(ROOT / 'src', d / 'src')
        shutil.copytree(ROOT / 'include', d / 'include')
        target = d / m['file']
        source = target.read_text(encoding='utf-8')
        if source.count(m['from']) != 1:
            fail('%s: CBMC mutant %s does not apply exactly once to %s' % (area, m['name'], m['file']))
        source = source.replace(m['from'], m['to'])
        target.write_text(source, encoding='utf-8', newline='\n')
        if m['check'] == 'cursor':
            if not cursor_offenders(source, rule):
                fail('%s: the cursor rule accepted mutant %s' % (area, m['name']))
            print('  CBMC mutant %s: refused by the cursor rule' % m['name'])
        else:
            check = next(x for x in c['checks'] if x['function'] == m['check'])
            if check.get('slow') and not SLOW:
                print('  CBMC mutant %s: its check is slow, left out' % m['name'])
                continue
            mutant = cbmc_build(area, cfg, d, d, record, 'mutant-' + m['name'], check['length'])
            code, log, _ = cbmc_run(area, cfg, mutant, check, d, record, 'mutant-' + m['name'])
            if 'VERIFICATION FAILED' not in log:
                fail('%s: CBMC did not reject mutant %s in %s' % (area, m['name'], m['check']), log)
            print('  CBMC mutant %s: rejected by %s' % (m['name'], m['check']))
        results['mutants'].append({'name': m['name'], 'file': m['file'], 'check': m['check']})
    return results


def check_tlc(area, spec, cases, java, jar, output, record):
    model = FORMAL / area
    results = []
    for case in cases:
        name = case['name']
        start = time.monotonic()
        result = record(name, [java, '-Xmx3g', '-XX:+UseParallelGC', '-cp', jar, 'tlc2.TLC',
                               '-workers', '1', '-seed', '20261207', '-fp', '0', '-metadir',
                               output / ('tlc-' + name), '-config', model / (name + '.cfg'),
                               model / spec])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                fail('%s: TLC did not complete %s' % (area, name), log)
        elif case['expect'] == 'temporal':
            if result.returncode != 13 or 'Temporal properties were violated' not in log:
                fail('%s: %s did not violate liveness' % (area, name), log)
        elif result.returncode != 12 or 'Invariant %s is violated' % case['expect'] not in log:
            fail('%s: %s did not violate %s' % (area, name, case['expect']), log)
        events = re.findall(r'event = "([^"]+)"', log)
        cursor = 0
        for trigger in case.get('events', []):
            try:
                cursor = events.index(trigger, cursor) + 1
            except ValueError:
                fail('%s: %s trace lacks event %s in order' % (area, name, trigger), log)
        states = re.findall(r'([0-9,]+) distinct states found', log)
        results.append({'name': name, 'expect': case['expect'],
                        'distinct_states': int(states[-1].replace(',', '')) if states else None,
                        'seconds': round(time.monotonic() - start, 1)})
        print('  %s: %s (%s)' % (name, case['expect'], results[-1]['distinct_states']))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--build', default='build')
    ap.add_argument('--output')
    ap.add_argument('--area', action='append')
    ap.add_argument('--skip', action='append', default=[], help='leave out this area')
    ap.add_argument('--regenerate', action='store_true')
    ap.add_argument('--slow', action='store_true', help='also run the CBMC checks marked slow')
    ap.add_argument('--group', help='run only the CBMC checks of this group (default: all)')
    ap.add_argument('--review', action='store_true')
    ap.add_argument('--fetch')
    args = ap.parse_args()
    if args.fetch:
        return fetch(args.fetch)
    if args.review:
        return review()
    global SLOW, GROUP
    SLOW = args.slow
    GROUP = args.group
    selected = [a for a in (args.area or areas()) if a not in args.skip]
    if args.regenerate:
        for area in selected:
            cfg = json.loads((FORMAL / area / 'checks.json').read_text(encoding='utf-8')).get('lean', {})
            if not cfg.get('data'):
                continue
            text, _ = regenerated(area, args.build)
            (FORMAL / area / cfg['data']).write_text(text, encoding='utf-8', newline='\n')
            print('regenerated formal/%s/%s' % (area, cfg['data']))
        return
    if not args.output:
        fail('--output is required')
    p = pins()
    lean = os.environ.get('XLM_LEAN') or fail('set XLM_LEAN (tools/formal.py --fetch DIR)')
    jar = os.environ.get('XLM_TLA_JAR') or fail('set XLM_TLA_JAR (tools/formal.py --fetch DIR)')
    java = os.environ.get('XLM_JAVA', 'java')
    if sha256(jar) != p['tlc']['sha256']:
        fail('TLC jar does not match formal/tools.json')
    version = run([lean, '--version'])
    if version.returncode or not version.stdout.startswith('Lean (version %s,' % p['lean']['version']):
        fail('Lean is not version ' + p['lean']['version'], version.stdout + version.stderr)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'lean_version': version.stdout.strip(),
              'tlc_sha256': p['tlc']['sha256'], 'runner_sha256': sha256(__file__), 'areas': {}}
    for area in selected:
        print('formal/%s' % area, flush=True)
        started = time.monotonic()
        cfg = json.loads((FORMAL / area / 'checks.json').read_text(encoding='utf-8'))
        out = output / area
        out.mkdir()

        def record(name, command, **kwargs):
            result = run(command, **kwargs)
            (out / (name + '.log')).write_text(result.stdout + result.stderr, encoding='utf-8')
            return result

        mapping = source_check(area)
        entry = {'source_map': mapping,
                 'inputs': {f.name: sha256(f) for f in sorted((FORMAL / area).iterdir()) if f.is_file()}}
        lean_cfg = cfg.get('lean', {})
        if lean_cfg.get('data'):
            text, driver = regenerated(area, args.build)
            committed = (FORMAL / area / cfg['lean']['data']).read_text(encoding='utf-8')
            if text != committed:
                fail('%s: %s differs from what the C code exports; run tools/formal.py --regenerate '
                     'and review' % (area, cfg['lean']['data']))
            entry['driver_sha256'] = sha256(driver)
        if lean_cfg:  # an area may be checked by CBMC alone
            entry['lean'] = check_lean(area, lean_cfg, lean, out, record)
            print('  Lean: %d theorems%s' % (len(lean_cfg['theorems']),
                                             ', missing row rejected' if lean_cfg.get('data') else ''))
        if cfg.get('c_mutants'):
            entry['c_mutants'] = check_c_mutants(area, cfg, lean_command(lean), out, record)
        if cfg.get('tlc'):
            entry['tlc'] = check_tlc(area, cfg['tla'], cfg['tlc'], java, jar, out, record)
        if cfg.get('cbmc'):
            entry['cbmc'] = check_cbmc(area, cfg, out, record)
        entry['seconds'] = round(time.monotonic() - started, 1)
        print('  formal/%s: %.0f s' % (area, entry['seconds']), flush=True)
        report['areas'][area] = entry
    report['passed'] = True
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('formal: passed (%s)' % ', '.join(selected))


if __name__ == '__main__':
    sys.exit(main())
