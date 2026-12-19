"""Create shared binary inputs. Argument 2 is the root of a local fABBA checkout."""
from pathlib import Path
import csv
import sys
import numpy as np


def generate(root, repo):
    rng = np.random.default_rng(2026)
    root.mkdir(parents=True, exist_ok=True)
    cases = []

    def case(name, train, test=None, tol=.001, alpha=.1, modes=None, lb=8, vb=16):
        train = np.atleast_2d(train)
        single = test is None
        test = train if single else np.atleast_2d(test)
        assert train.shape == test.shape
        for part, x in [('train', train), ('test', test)]:
            np.asarray(x, dtype='<f8', order='C').tofile(root / f'{name}.{part}')
        for mode in modes or (['f'] if single else ['J', 'Q', 'X']):
            cases.append((name, mode, *test.shape, tol, alpha, lb, vb))

    def waves(n, m):
        t = np.arange(m) * .04
        return np.sin(t + rng.normal(size=(n, 1))) + .15*np.cos(3.1*t) + .02*rng.normal(size=(n, m))

    case('sine4k', np.sin(.04*np.arange(4096)))
    case('sine32k', np.sin(.04*np.arange(32768)))
    case('steps', np.repeat(rng.normal(size=256), 32))
    case('walk', np.cumsum(.1*rng.normal(size=8192)))
    case('noise', rng.normal(size=8192))
    data = repo / 'fABBA' / 'jabba' / 'data'
    train, test = (np.load(data / f'beef_{split}.npy') for split in ('train', 'test'))
    case('beef', train, test, tol=.0005)
    case('waves', waves(8, 4096), waves(8, 4096))
    case('rough', rng.normal(size=(4, 2048)), rng.normal(size=(4, 2048)))
    case('large', waves(16, 20000), waves(16, 20000), modes=['J'])
    for tol in (.00005, .0005, .005):
        for alpha in (.025, .1, .4):
            if (tol, alpha) != (.0005, .1):
                case(f'sweep{len(cases)}', train, test, tol, alpha)
    for lb, vb in [(4, 4), (8, 8), (16, 16)]:
        case(f'bits{lb}', train, test, .0005, .1, ['Q', 'X'], lb, vb)
    case('bits16v8', train, test, .0005, .1, ['Q', 'X'], 16, 8)
    with (root / 'cases.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow('name mode rows width tol alpha len_bits inc_bits'.split())
        writer.writerows(cases)


if __name__ == '__main__':
    generate(*map(Path, sys.argv[1:]))
