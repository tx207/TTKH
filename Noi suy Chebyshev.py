"""
5.5.4 Noi suy Chebyshev (Python: numpy, scipy, matplotlib)
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from math import factorial
from numpy.polynomial import chebyshev as C
from scipy.interpolate import BarycentricInterpolator, CubicSpline

# Da thuc Chebyshev: truy hoi T_{n+1} = 2x T_n - T_{n-1} 
def cheb_T(n, x):
    x = np.asarray(x, dtype=float)
    T0, T1 = np.ones_like(x), x.copy()
    if n == 0: return T0
    for _ in range(n - 1):
        T0, T1 = T1, 2 * x * T1 - T0
    return T1

def check_cos_identity(n=7):
    """Dinh ly 5.10: T_n(x) = cos(n arccos x) tren [-1,1]"""
    x = np.linspace(-1, 1, 1001)
    return np.max(np.abs(cheb_T(n, x) - np.cos(n * np.arccos(x))))

# Nut Chebyshev 
def cheb_nodes(n, a=-1.0, b=1.0):
    """n+1 nut: z_i = cos((2i-1)pi / (2(n+1))), i=1..n+1, doi bien sang [a,b]"""
    i = np.arange(1, n + 2)
    z = np.cos((2 * i - 1) * np.pi / (2 * (n + 1)))
    return 0.5 * (a + b + (b - a) * z)

def equi_nodes(n, a=-1.0, b=1.0):
    return np.linspace(a, b, n + 1)

# Noi suy (barycentric: on dinh so, khong tu dung ma tran Vandermonde)
def interpolate(f, nodes):
    return BarycentricInterpolator(nodes, f(nodes))

def max_error(f, p, a, b, m=20001):
    x = np.linspace(a, b, m)
    return np.max(np.abs(f(x) - p(x)))

# Can sai so (Dinh ly 5.8)
def cheb_error_bound(deriv_norm, n, a, b):
    """|f-p_n| <= ||f^(n+1)|| / (2^n (n+1)!) * ((b-a)/2)^(n+1)"""
    return deriv_norm / (2.0**n * factorial(n + 1)) * ((b - a) / 2) ** (n + 1)

# Ve hinh
def plot_T(nmax=5, fname="chebyshev_T.png"):
    x = np.linspace(-1, 1, 400)
    plt.figure(figsize=(6, 4))
    for n in range(nmax + 1):
        plt.plot(x, cheb_T(n, x), label=f"$T_{n}$")
    plt.legend(); plt.grid(True); plt.title("Da thuc Chebyshev"); plt.savefig(fname, dpi=150); plt.close(); plt.show()

def plot_nodes(n=10, fname="chebyshev_nodes.png"):
    th = np.linspace(0, np.pi, 200)
    z = cheb_nodes(n)
    plt.figure(figsize=(6, 3.2))
    plt.plot(np.cos(th), np.sin(th), "b-")
    for zi in z:
        plt.plot([0, zi], [0, np.sqrt(1 - zi**2)], "b-", lw=.5)
        plt.plot([zi, zi], [0, np.sqrt(1 - zi**2)], "r--", lw=.5)
    plt.plot(z, np.zeros_like(z), "ro"); plt.axis("equal"); plt.title(f"{n+1} nut Chebyshev")
    plt.savefig(fname, dpi=150); plt.close(); plt.show()

def plot_runge(n=12, fname="runge.png"):
    f = lambda x: 1 / (1 + 25 * x**2)
    x = np.linspace(-1, 1, 1000)
    pe, pc = interpolate(f, equi_nodes(n)), interpolate(f, cheb_nodes(n))
    plt.figure(figsize=(6, 4))
    plt.plot(x, f(x), "k", label="f")
    plt.plot(x, pe(x), "r--", label="nut deu")
    plt.plot(x, pc(x), "g", label="nut Chebyshev")
    plt.ylim(-0.5, 1.5); plt.legend(); plt.grid(True); plt.title(f"Hien tuong Runge, n={n}")
    plt.savefig(fname, dpi=150); plt.close(); plt.show()

if __name__ == "__main__":
    print("T_n = cos(n arccos x), sai lech:", check_cos_identity())
    print("He so cao nhat T_5 :", C.cheb2poly([0, 0, 0, 0, 0, 1])[-1], "= 2^4 =", 2**4)

    # Vi du 1: n=2 tren [-1,1], q3 = x^3 - 3x/4 va q = x^3 - x
    x = np.linspace(-1, 1, 100001)
    print("max|q3| Chebyshev (ly thuyet 1/4):", np.max(np.abs(x**3 - 0.75 * x)))
    print("max|q|  nut deu -1,0,1 (~0.385):", np.max(np.abs(x**3 - x)))

    # Vi du 2: f = cos(2 pi x) tren [0,1]
    f2 = lambda x: np.cos(2 * np.pi * x)
    for n in (8, 9, 18, 36):
        bound = cheb_error_bound((2 * np.pi) ** (n + 1), n, 0, 1)
        print(f"n={n:2d}  can sai so = {bound:.2e}")
    p = interpolate(f2, cheb_nodes(9, 0, 1))
    print("n=9 (10 diem) sai so thuc te:", max_error(f2, p, 0, 1), "(~4.2e-5)")

    # So voi clamped spline (22 doan ~ 23 diem)
    xs = np.linspace(0, 1, 23)
    cs = CubicSpline(xs, f2(xs), bc_type=((1, 0.0), (1, 0.0)))  # f'(0)=f'(1)=0
    print("clamped spline 23 diem:", max_error(f2, cs, 0, 1))

    # Vi du 3: Runge, n = 40
    f3 = lambda x: 1 / (1 + 25 * x**2)
    print("Runge n=40 nut deu     :", max_error(f3, interpolate(f3, equi_nodes(40)), -1, 1))
    print("Runge n=40 nut Chebyshev:", max_error(f3, interpolate(f3, cheb_nodes(40)), -1, 1))

    plot_T(); plot_nodes(10); plot_runge()