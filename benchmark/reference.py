"""Time the selected fABBA installation. Keep its checkout on PYTHONPATH."""
import csv
import gc
from pathlib import Path
import struct
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np
from fABBA import fABBA, JABBA, QABBA, XABBA
from fABBA.fabba import compress
from fABBA.jabba.jabba import aggregate


def measure(f, reps):
    f()
    f()
    gc.collect()
    times = []
    for _ in range(reps):
        start = perf_counter_ns()
        val = f()
        times.append((perf_counter_ns()-start)/1e6)
        del val
    gc.collect()
    tracemalloc.start()
    val = f()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return [np.median(times), min(times), max(times), peak]


def run(data, out, reps=7):
    print(compress.__module__, aggregate.__module__, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with (out / 'results.csv').open('w', newline='') as dst, (data / 'cases.csv').open() as src:
        writer = csv.writer(dst)
        writer.writerow('name mode jobs k symbols retained hash'.split() +
                        [f'{p}_{v}' for p in ('fit', 'encode', 'decode')
                         for v in ('ms', 'min', 'max', 'peak')])
        for c in csv.DictReader(src):
            name, mode = c['name'], c['mode']
            if name.startswith(('bits', 'sweep')):
                continue
            def load(part):
                return np.fromfile(data / f'{name}.{part}', '<f8').reshape(int(c['rows']), -1)
            train, test = load('train'), load('test')
            args = dict(tol=float(c['tol']), alpha=float(c['alpha']), verbose=0)
            if mode == 'f':
                x = train[0]
                model = fABBA(sorting='2-norm', **args)
                fit = lambda: model.fit_transform(x)
                s = fit()
                symbols = [s]
                decode = lambda: model.inverse_transform(s, x[0])
                enc = ['']*4
            else:
                model = dict(J=JABBA, Q=QABBA, X=XABBA)[mode](**args)
                fit = lambda: model.fit_transform(train, n_jobs=1)
                fit()
                encode = lambda: model.transform(test, n_jobs=1)
                symbols, starts = encode()
                decode = lambda: model.inverse_transform(symbols, start_set=starts, n_jobs=1)
                enc = measure(encode, reps)
            dec = measure(decode, reps)
            result = [decode()] if mode == 'f' else decode()
            assert len(result) == len(test)
            with (out / f'{name}-{mode}-1.bin').open('wb') as file:
                for row in result:
                    file.write(struct.pack('<q', len(row)))
                    np.asarray(row, dtype='<f8').tofile(file)
            training = measure(fit, reps)
            writer.writerow([name, mode, 1, len(model.parameters.centers),
                             sum(map(len, symbols)), '', '', *training, *enc, *dec])
            dst.flush()
    if sys.platform == 'win32':
        import psutil
        print('process peak working set', psutil.Process().memory_info().peak_wset)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
