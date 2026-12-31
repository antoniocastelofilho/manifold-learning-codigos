# Seção 11.3: tempo do FCH com vários threads (Tabela "O FCH com vários threads")
# Precisa da interface em Python do FCH (fch_wrapper.py e lib/liblib_fch_cpu.so).
# Uso: NUMBA_CACHE_DIR=/tmp/novo python tempos_fch.py PASTA_DO_FCH LADO CONTAS
# Use uma pasta de cache nova a cada valor de CONTAS: o Numba pode reaproveitar
# a função compilada antes, mesmo que só um número tenha mudado.
import math, os, sys, tempfile, time
import numpy as np
pasta, h, contas = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, pasta)
from fch_wrapper import FCH_CPU_Runner
r = FCH_CPU_Runner(os.path.join(pasta, 'lib') + '/')
g = np.random.default_rng(3)
n, k = 4, 2
Q = np.linalg.qr(g.normal(size=(n, n)))[0]

def F(x, y):                      # esfera S^2 em R^4, mais contas inúteis
    s = -1.0
    for i in range(3):
        a = 0.0
        for j in range(n): a += Q[j, i] * x[j]
        s += a * a
    z = 0.0
    for i in range(contas): z += math.sin(x[0] + i) * 1e-13
    y[0] = s + z
    a = 0.0
    for j in range(n): a += Q[j, 3] * x[j]
    y[1] = a

N = int(np.ceil(2.4 / h))
lo = -N * h / 2 - g.uniform(size=n) * h
hi = lo + N * h + h
tmp = tempfile.mkdtemp()
u = np.array([.5, .7, .51])
r.find_first_simplex(ndim=n, kdim=k, math_func=F, domain_min=lo, domain_max=hi,
                     domain_div=np.full(n, N + 1), out_path=tmp + '/p.bin',
                     PRE_ROOT=Q[:, :3] @ u / np.linalg.norm(u))
p = r.read_find_first_simplex_binary(tmp + '/p.bin')
for threads in (1, 2, 4, 1, 2, 4):
    t = time.time()
    r.run_threadpool(math_func=F, domain_min=p['dmin'], domain_max=p['dmax'],
                     domain_div=p['ddiv'], first_coord=p['first_coord'],
                     first_eidx=p['first_eidx'], out_path=tmp + '/r.bin',
                     n_threads=threads, print_interval=10**9)
    t = time.time() - t
    print('threads', threads, 'tempo %.3f' % t,
          'arestas', len(r.read_fch_output_binary(tmp + '/r.bin')))
