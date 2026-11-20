"""
P3.0 (physics-informed): fusion epipolar dentro del volumen de una red de localizacion
CONGELADA (A45). Diseno: resultados/diseno_p3_physics_informed.md.

La red base no se toca: P3 recibe su volumen V (B, Nz, s H, s W) y devuelve V' con la masa
de cada columna (u, v) redistribuida en z, solo localmente (+-K planos), segun la evidencia
de los reflejos observados (candidatos de la union P2 + clasico, sin GT):

    geometria (geometria_espejo.py, z_ref = 0): s, t [nm] respecto de la linea del espejo,
        s' = -s cos 2b - z sin 2b, t' = t  (a 45 grados s' = -z)
    evidencia por origen o (0 = P2, 1 = clasico), en el plano k de la columna (s, t):
        E^o_k = sum_j a_o(q_j) exp(-(s'_k - s_j)^2 / 2 sig_s,o^2 - (t - t_j)^2 / 2 sig_t,o^2) [s - s_j > delta]
    ventana de la columna:          W = {k : |k - kA| <= K}, kA = argmax_k V_k
    normalizacion con piso:         Et_k = (E_k + eps0) / (max_{i in W} E_i + eps0)
    peso:                           w_k = (1 - pi) + pi Et_k en W (1 fuera),  pi = clamp(g, 0, 1) sigmoid(MLP(f))
    redistribucion conservativa:    V'_k = V_k w_k sum_W V_i / sum_W V_i w_i en W; V'_k = V_k fuera de W
    (la masa de W se conserva exactamente; una evidencia fuera de W no tiene efecto)

Con g = 0 (inicio) o sin evidencia, V' = V exactamente; donde V = 0, V' = 0 (no crea
detecciones). Solo se calculan las columnas con alguna masa (V > 0); el resto queda igual.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_RASGOS = 7
ORIGENES = ("p2", "clasico")


def coordenadas_espejo(x_px, y_px, phi_deg, p0x, p0y, px):
    """(s, t) [nm] de puntos (x_px, y_px) respecto de la linea del espejo (tracking/espejo.py)."""
    f = torch.deg2rad(phi_deg)
    dx, dy = (x_px - p0x) * px, (y_px - p0y) * px
    return dx * torch.cos(f) + dy * torch.sin(f), -dx * torch.sin(f) + dy * torch.cos(f)


class P3Epipolar(nn.Module):
    def __init__(self, z_planos, px_nm, K=3, sigma_s=(60.0, 70.7), sigma_t=(51.0, 67.0), q_ref=(1.0, 10.0),
                 eps0=0.05, delta_nm=0.0, oculta=16, escala=100.0):
        super().__init__()
        self.register_buffer("z", torch.as_tensor(z_planos, dtype=torch.float32))
        self.px, self.K, self.eps0, self.delta, self.escala = float(px_nm), int(K), float(eps0), float(delta_nm), float(escala)
        self.register_buffer("sig_s", torch.tensor(sigma_s, dtype=torch.float32))
        # sigma_t = sqrt(sigma_t,origen^2 + (2 voxeles)^2): 13.9 / 45.5 nm (calibrados en la union) mas el
        # radio lateral (2 voxeles = 49 nm) de la ventana del centro de masa del postproc, para que todas
        # las columnas de un emisor reciban la misma evidencia (con 14 nm solo la central se repondera)
        self.register_buffer("sig_t", torch.tensor(sigma_t, dtype=torch.float32))
        self.register_buffer("q_ref", torch.tensor(q_ref, dtype=torch.float32))
        self.alfa = nn.Parameter(torch.full((2,), math.log(math.e - 1)))      # softplus = 1
        self.gama = nn.Parameter(torch.zeros(2))                              # a_o(q) = softplus(alfa) (q / q_ref)^gama
        self.mlp = nn.Sequential(nn.Linear(N_RASGOS, oculta), nn.ReLU(), nn.Linear(oculta, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.g = nn.Parameter(torch.zeros(()))                                # confianza global: 0 = identidad
        self.pi_fijo = None                                                   # fusion fija (sin aprendizaje)

    # ------------------------------------------------------------------
    def evidencia(self, s, t, b, cand, beta_deg):
        """E (N, 2, Nz) de las columnas (s, t, imagen b) con los candidatos de su imagen.
        cand: s, t (B, J) [nm], origen (B, J) long, calidad (B, J), valido (B, J) bool."""
        sc, tc, oc = cand["s"][b], cand["t"][b], cand["origen"][b]                # (N, J)
        qc, ok = cand["calidad"][b], cand["valido"][b]
        bb = torch.deg2rad(beta_deg[b])                                             # (N,)
        s_ref = -s[:, None] * torch.cos(2 * bb)[:, None] - self.z[None] * torch.sin(2 * bb)[:, None]   # (N, Nz)
        sig_s, sig_t = self.sig_s[oc], self.sig_t[oc]                              # (N, J)
        a = F.softplus(self.alfa)[oc] * torch.clamp(qc / self.q_ref[oc], min=1e-6) ** self.gama[oc]
        lado = (s[:, None] - sc) > self.delta
        peso = a * torch.exp(-(t[:, None] - tc) ** 2 / (2 * sig_t ** 2)) * (lado & ok)           # (N, J)
        g = torch.exp(-(s_ref[:, None, :] - sc[:, :, None]) ** 2 / (2 * sig_s[:, :, None] ** 2))  # (N, J, Nz)
        E = torch.stack([(g * (peso * (oc == o))[:, :, None]).sum(1) for o in range(2)], 1)     # (N, 2, Nz)
        return E

    def _ventana(self, x, op):
        k = 2 * self.K + 1
        if op == "max":
            return F.max_pool1d(x[:, None], k, 1, self.K)[:, 0]
        return F.avg_pool1d(x[:, None], k, 1, self.K, count_include_pad=True)[:, 0] * k

    def rasgos(self, Vc, E, s):
        """Rasgos por columna (N, 7), sin GT."""
        N, Nz = Vc.shape
        k = torch.arange(Nz, device=Vc.device, dtype=Vc.dtype)
        masa = Vc.sum(1)
        kA = Vc.argmax(1)
        cerca = (k[None] - kA[:, None]).abs() <= self.K                              # ventana alrededor del maximo de la red
        kc = (Vc * k).sum(1) / masa.clamp_min(1e-9)
        ancho = torch.sqrt((Vc * (k[None] - kc[:, None]) ** 2 * cerca).sum(1) / (Vc * cerca).sum(1).clamp_min(1e-9))
        Ew = E * cerca[:, None]
        emax = Ew.amax(2)                                                            # (N, 2)
        Et = Ew.sum(1)
        kE = Et.argmax(1)
        loc = (Et > F.pad(Et, (1, 0))[:, :-1]) & (Et >= F.pad(Et, (0, 1))[:, 1:]) & (Et > 0.1 * Et.amax(1, keepdim=True)) \
            & (Et > self.eps0)
        npicos = loc.sum(1).to(Vc.dtype)
        dk = torch.where(Et.amax(1) > self.eps0, (kA - kE).abs().to(Vc.dtype), torch.zeros_like(masa))
        return torch.stack([torch.log1p(masa / self.escala), ancho, emax[:, 0], emax[:, 1], npicos, dk / self.K,
                            s / 1000.0], 1)

    def columnas(self, Vc, s, t, b, cand, beta_deg):
        """V' (N, Nz), pi (N,) y E (N, 2, Nz) de las columnas Vc (N, Nz). La redistribucion
        ocurre solo en la ventana W = {|k - kA| <= K} alrededor del maximo kA de la columna,
        conserva exactamente su masa y deja igual el resto de la columna."""
        E2 = self.evidencia(s, t, b, cand, beta_deg)
        E = E2.sum(1)
        Nz = Vc.shape[1]
        kA = Vc.argmax(1)
        W = (torch.arange(Nz, device=Vc.device)[None] - kA[:, None]).abs() <= self.K
        M = torch.where(W, E, torch.zeros_like(E)).amax(1, keepdim=True)
        Et = (E + self.eps0) / (M + self.eps0)
        if self.pi_fijo is not None:
            pi = torch.full_like(s, float(self.pi_fijo))
        else:
            pi = self.g.clamp(0.0, 1.0) * torch.sigmoid(self.mlp(self.rasgos(Vc, E2, s))[:, 0])
        w = torch.where(W, (1 - pi)[:, None] + pi[:, None] * Et, torch.ones_like(Et))
        S = (Vc * W).sum(1, keepdim=True)
        T = (Vc * w * W).sum(1, keepdim=True)
        r = S / torch.where(T > 0, T, torch.ones_like(T))                  # = 1 exacto si w = 1
        Vp = torch.where(W & (T > 0), Vc * w * r, Vc)
        return Vp, pi, E2

    def forward(self, V, geo, cand, s_up):
        """V (B, Nz, sH, sW) -> V' igual salvo en las columnas con masa.
        geo: dict de tensores (B,) beta, phi, p0x, p0y; cand: dict (B, J) x_px, y_px, origen,
        calidad, valido (s y t se calculan aqui); s_up = vóxeles por pixel."""
        b, u, v = torch.nonzero(V.sum(1) > 0, as_tuple=True)
        if len(b) == 0:
            return V
        x = (v.to(V.dtype) + 0.5) / s_up - 0.5
        y = (u.to(V.dtype) + 0.5) / s_up - 0.5
        s, t = coordenadas_espejo(x, y, geo["phi"][b], geo["p0x"][b], geo["p0y"][b], self.px)
        sc, tc = coordenadas_espejo(cand["x_px"], cand["y_px"], geo["phi"][:, None], geo["p0x"][:, None],
                                    geo["p0y"][:, None], self.px)
        cc = dict(cand, s=sc, t=tc)
        Vp_c, _, _ = self.columnas(V[b, :, u, v], s, t, b, cc, geo["beta"])
        Vp = V.clone()
        Vp[b, :, u, v] = Vp_c
        return Vp


def lectura_z(V, b, k0, u0, v0, rejilla, rz=3, cz=2, cxy=2):
    """z [nm] diferenciable de detecciones (b, k0, u0, v0): maximo de la columna (u0, v0)
    en k0 +- rz y centro de masa en (k +- cz, u0 +- cxy, v0 +- cxy), como postproc.detectar."""
    B, Nz, Hs, Ws = V.shape
    dk = torch.arange(-rz, rz + 1, device=V.device)
    kk = (k0[:, None] + dk[None]).clamp(0, Nz - 1)
    col = V[b[:, None], kk, u0[:, None], v0[:, None]]
    col = torch.where((k0[:, None] + dk[None] >= 0) & (k0[:, None] + dk[None] < Nz), col, torch.full_like(col, -1))
    k1 = kk.gather(1, col.argmax(1, keepdim=True))[:, 0]
    Vp = F.pad(V, (cxy, cxy, cxy, cxy, cz, cz))
    a, c, e = torch.meshgrid(torch.arange(-cz, cz + 1, device=V.device), torch.arange(-cxy, cxy + 1, device=V.device),
                             torch.arange(-cxy, cxy + 1, device=V.device), indexing="ij")
    a, c, e = a.reshape(-1), c.reshape(-1), e.reshape(-1)
    w = Vp[b[:, None], k1[:, None] + cz + a, u0[:, None] + cxy + c, v0[:, None] + cxy + e]
    kc = k1 + (w * a).sum(1) / w.sum(1).clamp_min(1e-12)
    return rejilla.z_min + (kc - rejilla.m) * rejilla.dz
