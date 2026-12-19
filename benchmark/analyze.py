"""Analyze shared predictions and verify exact Julia regression equivalence."""
import csv
from pathlib import Path
import sys
import numpy as np


def read_cases(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def metrics(path, raw, reference):
    max_diff = 0.
    errors, native, drift, delta = [], [], [], []
    with path.open('rb') as f, reference.open('rb') as ref:
        for x in raw:
            n, = np.fromfile(f, '<i8', 1)
            assert 2 <= n <= 100*len(x)
            y = np.fromfile(f, '<f8', n)
            assert len(y) == n and np.isfinite(y).all()
            count, = np.fromfile(ref, '<i8', 1)
            if n != count:
                max_diff = np.nan
            z = np.fromfile(ref, '<f8', count)
            if n == count:
                max_diff = max(max_diff, abs(y-z).max())
            delta.append(len(y)-len(x))
            drift.append(abs(x[-1]-y[-1]))
            # Natural durations may differ. Report both the normalized timeline
            # and a fixed clock with truncation or repeated last values.
            aligned = y if n == len(x) else np.interp(np.linspace(0, n-1, len(x)), np.arange(n), y)
            errors.append(x-aligned)
            native.append(x-y[np.minimum(np.arange(len(x)), n-1)])
        assert not f.read(1)
    e = np.asarray(errors)
    return dict(max_vs_baseline=max_diff, rmse=np.sqrt(np.mean(e**2)), mae=np.mean(abs(e)), max_error=abs(e).max(),
                clock_rmse=np.sqrt(np.mean(np.square(native))), mean_end_error=np.mean(drift),
                changed_rows=np.count_nonzero(delta), max_length_delta=max(map(abs, delta)))


def analyze(data, directories):
    cases = {(c['name'], c['mode']): c for c in read_cases(data / 'cases.csv')}
    baseline, output = {}, []
    seen = set()
    for i, directory in enumerate(directories):
        backend = directory.name
        rows = read_cases(directory / 'results.csv')
        assert rows and len({(r['name'], r['mode'], r['jobs']) for r in rows}) == len(rows)
        if i < 2:
            assert {(r['name'], r['mode']) for r in rows if r['jobs'] == '1'} == cases.keys()
        else:
            main = {k for k in cases if not k[0].startswith(('sweep', 'bits'))}
            assert {(r['name'], r['mode']) for r in rows} == main
        for r in rows:
            key = r['name'], r['mode'], r['jobs']
            c = cases[key[:2]]
            raw = np.fromfile(data / (r['name']+'.test'), '<f8').reshape(int(c['rows']), int(c['width']))
            path = directory / ('-'.join(key)+'.bin')
            if i == 0:
                baseline[key] = (r['hash'], path)
            if i == 1:
                digest, old = baseline[key]
                if not digest or digest != r['hash'] or old.read_bytes() != path.read_bytes():
                    raise ValueError(f'Julia regression: {key}')
                seen.add(key)
                if r['jobs'] != '1':
                    digest, old = baseline[key[:2]+('1',)]
                    assert digest == r['hash'] and old.read_bytes() == path.read_bytes()
            k, symbols = int(r['k']), int(r['symbols'])
            # Byte-aligned numeric ID stream + per-row start and symbol count.
            label_bytes = 1 if k <= 256 else 2 if k <= 65536 else 4
            book = 16*k
            if r['mode'] in ('Q', 'X'):
                book = 32 + k*sum((int(c[b])+7)//8 for b in ('len_bits', 'inc_bits'))
            size = book + symbols*label_bytes + len(raw)*12
            times = sum(float(r[p+'_ms'] or 0) for p in ('fit','encode','decode'))
            output.append(dict(backend=backend, **(c | r), sum_ms=times,
                               points_per_symbol=raw.size/symbols, payload_bytes=size,
                               byte_ratio=raw.nbytes/size, **metrics(path, raw, baseline[key][1])))
    assert seen == baseline.keys()
    print('Julia identical symbols, centers, row sizes and predictions:', len(seen))
    with (data / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in output for k in r)))
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    analyze(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
