"""P3.0 (models/p3.py): identidad exacta (g = 0, sin evidencia), conservacion de masa en la
ventana, sin cambios donde V = 0 ni fuera de la ventana, geometria epipolar frente a
geometria_espejo.py (beta 45 y 40, invariancia a phi y p0), lado del espejo, gradientes finitos
y correctos (gradcheck), lectura de z igual a postproc.detectar, evidencia fuera de la ventana
sin efecto, y una prueba corta de aprendizaje (el modulo aprende a acercar z al reflejo)."""
import sys
from pathlib import Path

import numpy as np
import torch

import comun  # noqa: F401  (sys.path)
from config import ConfigTarget, ConfigPostproc
from data.target import RejillaVoxeles
from models.p3 import P3Epipolar, coordenadas_espejo, lectura_z
from postproc import detectar

sys.path.append(str(Path(__file__).resolve().parents[2]))
from geometria_espejo import GeometriaEspejo  # noqa: E402

PX = 98.48484848484848
H, W = 24, 40                                                      # H != W: un intercambio x/y falla
REJ = RejillaVoxeles(ConfigTarget(upsampling=4, dz_nm=100.0, planos_margen=2, sigma_xy_vox=1.0, sigma_z_vox=1.0),
                     H, W, (-2500.0, 2500.0), PX)               # la rejilla de A45
PP = ConfigPostproc()


def _volumen(emisores, B=1):
    """Target exacto (escala 100) de emisores [(b, x_px, y_px, z_nm)]."""
    E = max(1, max(sum(1 for e in emisores if e[0] == b) for b in range(B)))
    pos = torch.zeros(B, E, 3, dtype=torch.float64)
    val = torch.zeros(B, E, dtype=torch.bool)
    n = [0] * B
    for b, x, y, z in emisores:
        pos[b, n[b]] = torch.tensor([x, y, z], dtype=torch.float64)
        val[b, n[b]] = True
        n[b] += 1
    V = REJ.target(pos, val).float()
    return torch.where(V > 1e-3, V, torch.zeros_like(V))                # como A45 (hardtanh): ceros exactos


def _geo(beta=45.0, phi=30.0, p0=(5.0, 4.0), B=1):
    return {"beta": torch.full((B,), beta), "phi": torch.full((B,), phi),
            "p0x": torch.full((B,), p0[0]), "p0y": torch.full((B,), p0[1])}


def _cand(lista, B=1):
    """lista de (b, x_px, y_px, origen, calidad)."""
    J = max(1, max(sum(1 for c in lista if c[0] == b) for b in range(B)))
    C = {"x_px": torch.zeros(B, J), "y_px": torch.zeros(B, J), "calidad": torch.ones(B, J),
         "origen": torch.zeros(B, J, dtype=torch.long), "valido": torch.zeros(B, J, dtype=torch.bool)}
    n = [0] * B
    for b, x, y, o, q in lista:
        j = n[b]
        C["x_px"][b, j], C["y_px"][b, j], C["origen"][b, j], C["calidad"][b, j], C["valido"][b, j] = x, y, o, q, True
        n[b] += 1
    return C


def _reflejo_px(geo, x, y, z):
    """Posicion (x', y') [px] del reflejo de un real (x, y, z) con GeometriaEspejo."""
    g = GeometriaEspejo(float(geo["beta"][0]), float(geo["phi"][0]),
                        (float(geo["p0x"][0]) * PX, float(geo["p0y"][0]) * PX, 0.0), -1e5, 1e5)
    r = g.reflejar_nm(np.array([[x * PX, y * PX, z]]))[0]
    return r[0] / PX, r[1] / PX, r[2]


def _modulo(**kw):
    return P3Epipolar(REJ.z_planos, PX, escala=REJ.escala, **kw)


def test_identidad_g0_y_sin_evidencia():
    V = _volumen([(0, 20.3, 11.7, 400.0), (0, 9.1, 15.2, -1300.0)])
    geo = _geo()
    xr, yr, _ = _reflejo_px(geo, 20.3, 11.7, 400.0)
    m = _modulo()
    Vp = m(V, geo, _cand([(0, xr, yr, 0, 1.0)]), REJ.s)                  # g = 0: identidad exacta
    assert torch.equal(Vp, V)
    m.pi_fijo = 1.0
    Vp = m(V, geo, _cand([]), REJ.s)                                     # sin candidatos
    assert torch.equal(Vp, V)
    xr, yr, _ = _reflejo_px(geo, 20.3, 11.7, 400.0)
    s0, _ = coordenadas_espejo(torch.tensor(20.3), torch.tensor(11.7), geo["phi"][0], geo["p0x"][0], geo["p0y"][0], PX)
    f = torch.deg2rad(geo["phi"][0])
    xo, yo = 20.3 + 3 * float(torch.cos(f)), 11.7 + 3 * float(torch.sin(f))   # del lado del real (s_j > s): sin evidencia
    assert torch.equal(m(V, geo, _cand([(0, xo, yo, 0, 1.0)]), REJ.s), V)


def test_conservacion_y_ceros():
    V = _volumen([(0, 20.3, 11.7, 430.0)])
    geo = _geo()
    xr, yr, _ = _reflejo_px(geo, 20.3, 11.7, 560.0)                      # reflejo coherente con z = 560 (dentro de la ventana)
    m = _modulo()
    m.pi_fijo = 0.9
    Vp = m(V, geo, _cand([(0, xr, yr, 0, 1.0)]), REJ.s)
    assert torch.equal(Vp[V == 0], V[V == 0])                            # no crea masa
    col = V.sum(1) > 0
    kA = V.argmax(1)
    k = torch.arange(REJ.Nz)[None, :, None, None]
    Wm = (k - kA[:, None]).abs() <= m.K
    sV, sVp = (V * Wm).sum(1)[col], (Vp * Wm).sum(1)[col]
    assert ((sVp - sV).abs() / sV).max() < 1e-5                          # masa de la ventana conservada
    assert torch.equal(Vp[~Wm.expand_as(V)], V[~Wm.expand_as(V)])        # fuera de la ventana, igual
    assert not torch.equal(Vp, V)


def test_geometria_epipolar():
    for beta in (45.0, 40.0):
        for phi, p0 in ((30.0, (5.0, 4.0)), (200.0, (30.0, 18.0))):
            geo = _geo(beta, phi, p0)
            x, y, z = 21.4, 12.6, 800.0
            xr, yr, zr = _reflejo_px(geo, x, y, z)
            s, t = coordenadas_espejo(torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64),
                                      torch.tensor(phi, dtype=torch.float64), torch.tensor(p0[0], dtype=torch.float64),
                                      torch.tensor(p0[1], dtype=torch.float64), PX)
            sr, tr = coordenadas_espejo(torch.tensor(xr, dtype=torch.float64), torch.tensor(yr, dtype=torch.float64),
                                        torch.tensor(phi, dtype=torch.float64), torch.tensor(p0[0], dtype=torch.float64),
                                        torch.tensor(p0[1], dtype=torch.float64), PX)
            b = np.radians(beta)
            assert abs(float(-s * np.cos(2 * b) - z * np.sin(2 * b) - sr)) < 1e-6      # s' = -s cos 2b - z sin 2b
            assert abs(float(tr - t)) < 1e-6                                           # t' = t
            # evidencia del candidato en la columna del real: maxima en el plano de z
            m = _modulo().double()
            cand = {k_: v.double() if v.is_floating_point() else v for k_, v in _cand([(0, xr, yr, 0, 1.0)]).items()}
            cand["s"], cand["t"] = sr.reshape(1, 1), tr.reshape(1, 1)
            E = m.evidencia(s.reshape(1), t.reshape(1), torch.zeros(1, dtype=torch.long), cand,
                            torch.tensor([beta], dtype=torch.float64))[0, 0]
            kz = (E * torch.arange(REJ.Nz)).sum() / E.sum()
            zc = REJ.z_min + (float(kz) - REJ.m) * REJ.dz
            assert abs(zc - z) < 5.0, (beta, phi, zc, z)                 # centro de la evidencia (sigma 60 nm)
            # lado: un candidato del lado del real (s_j > s) no da evidencia
            cand["s"] = s.reshape(1, 1) + 50.0
            assert float(m.evidencia(s.reshape(1), t.reshape(1), torch.zeros(1, dtype=torch.long), cand,
                                     torch.tensor([beta], dtype=torch.float64)).abs().max()) == 0.0


def test_lectura_z_igual_a_postproc():
    V = _volumen([(0, 20.3, 11.7, 437.0), (0, 9.1, 15.2, -1312.0), (0, 30.2, 6.4, 2041.0)])
    d = detectar(V, REJ, PP)
    k0 = torch.tensor(np.rint((d.z_nm - REJ.z_min) / REJ.dz + REJ.m).astype(int))
    u0 = torch.tensor(np.rint((d.y_px + 0.5) * REJ.s - 0.5).astype(int))
    v0 = torch.tensor(np.rint((d.x_px + 0.5) * REJ.s - 0.5).astype(int))
    z = lectura_z(V, torch.zeros(len(d), dtype=torch.long), k0, u0, v0, REJ)
    assert np.allclose(z.numpy(), d.z_nm.to_numpy(), atol=1e-3)


def test_evidencia_fuera_de_ventana_y_ajeno():
    V = _volumen([(0, 20.3, 11.7, 400.0)])
    geo = _geo()
    m = _modulo()
    m.pi_fijo = 1.0
    xr, yr, _ = _reflejo_px(geo, 20.3, 11.7, 1300.0)                     # +9 planos: fuera de la ventana
    assert (m(V, geo, _cand([(0, xr, yr, 0, 1.0)]), REJ.s) - V).abs().max() < 1e-3
    # dos reflejos en la recta (ambiguo): la z leida queda dentro de la ventana y entre los dos
    xa, ya, _ = _reflejo_px(geo, 20.3, 11.7, 300.0)
    xb, yb, _ = _reflejo_px(geo, 20.3, 11.7, 600.0)
    Vp = m(V, geo, _cand([(0, xa, ya, 0, 1.0), (0, xb, yb, 0, 1.0)]), REJ.s)
    d = detectar(Vp, REJ, PP)
    assert len(d) == 1 and 250.0 < d.z_nm.iloc[0] < 650.0


def test_gradientes():
    from torch.func import functional_call
    torch.manual_seed(0)
    V = _volumen([(0, 20.3, 11.7, 430.0)]).double()
    geo = {k: v.double() for k, v in _geo().items()}
    xr, yr, _ = _reflejo_px(_geo(), 20.3, 11.7, 520.0)
    m = _modulo().double()
    with torch.no_grad():
        m.mlp[2].weight.normal_(0, 0.1)
    C = {k: (val.double() if val.is_floating_point() else val) for k, val in _cand([(0, xr, yr, 0, 1.0)]).items()}
    pesos = torch.arange(REJ.Nz, dtype=torch.float64)[None, :, None, None]

    def f(g, alfa, xc):
        Vp = functional_call(m, {"g": g, "alfa": alfa}, (V, geo, dict(C, x_px=xc), REJ.s))
        return (Vp * pesos).sum()
    args = (torch.tensor(0.7, dtype=torch.float64, requires_grad=True),
            m.alfa.detach().clone().requires_grad_(True), C["x_px"].clone().requires_grad_(True))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5)
    f(*args).backward()
    assert all(torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0 for a in args)
    g0 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)   # g = 0 (inicio): gradiente no nulo
    f(g0, args[1].detach(), args[2].detach()).backward()
    assert float(g0.grad.abs()) > 0


def test_aprendizaje_corto():
    """Emisores sinteticos con la "red" sesgada (+150 nm) y el reflejo en la z verdadera: el
    modulo aprende (perdida axial a la mitad, g > 0.1) a acercar z al reflejo."""
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    geo = _geo()
    m = _modulo()
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    lotes = []
    for _ in range(6):
        em, ca = [], []
        for x in (14.0, 24.0, 34.0):                                     # separados en x
            y, z = rng.uniform(4, 20), rng.uniform(-1500, 1500)
            xr, yr, _ = _reflejo_px(geo, x, y, z)
            em.append((x, y, z))
            ca.append((0, xr, yr, 0, 1.0))
        V = _volumen([(0, x, y, z + 150.0) for x, y, z in em])
        d = detectar(V, REJ, PP)
        zt = torch.tensor([em[int(np.argmin([abs(e[0] - x) for e in em]))][2] for x in d.x_px], dtype=torch.float32)
        k0 = torch.tensor(np.rint((d.z_nm - REJ.z_min) / REJ.dz + REJ.m).astype(int))
        u0 = torch.tensor(np.rint((d.y_px + 0.5) * REJ.s - 0.5).astype(int))
        v0 = torch.tensor(np.rint((d.x_px + 0.5) * REJ.s - 0.5).astype(int))
        lotes.append((V, _cand(ca), k0, u0, v0, zt))

    def perdida():
        tot = 0.0
        for V, cand, k0, u0, v0, zt in lotes:
            z = lectura_z(m(V, geo, cand, REJ.s), torch.zeros(len(zt), dtype=torch.long), k0, u0, v0, REJ)
            tot = tot + torch.nn.functional.huber_loss(z / 50, zt / 50, delta=1.0)
        return tot
    antes = float(perdida())
    for _ in range(200):
        L = perdida()
        opt.zero_grad()
        L.backward()
        opt.step()
    despues = float(perdida())
    assert despues < 0.5 * antes, (antes, despues)
    assert float(m.g.clamp(0, 1)) > 0.1
