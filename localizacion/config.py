"""
Configuracion de una corrida: una dataclass por seccion, cargada desde YAML y
modificable desde la linea de comandos con --set seccion.campo=valor (el valor
se lee con sintaxis YAML, p. ej. --set datos.simulador.H=32).

Las rutas relativas se interpretan desde el directorio de trabajo, asi que la
misma configuracion corre en el portatil y en el cluster.
"""
import argparse
import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

NORMALIZACIONES = ("robusta", "fija")
VISIBILIDADES = ("snr", "todos")


def _exige(cond, msg):
    if not cond:
        raise ValueError(msg)


@dataclass
class ConfigDatos:
    simulador: dict = field(default_factory=dict)   # campos de simulador.Config; lo que falte usa su valor por defecto
    canales: int = 1                    # C canales por imagen (2 = biplano, pendiente del simulador biplano)

    # randomizacion extra por muestra, encima de la del simulador (n emisores, fotones, fondo)
    fotones_dispersion: float = None    # razon max/min de fotones dentro de una imagen; None -> todo fotones_rango
    prob_rango_completo: float = 0.0    # probabilidad de ignorar fotones_dispersion (tenues junto a brillantes)
    prob_fondo_uniforme: float = 0.0    # probabilidad de fondo uniforme en vez del gaussiano del simulador
    read_noise_rango: tuple = None      # ADU rms, uniforme por muestra; None -> el del simulador

    # entrada de la red
    normalizacion: str = "robusta"      # "robusta": (e- - mediana) / (1.4826 MAD); "fija": e- / escala_entrada
    escala_entrada: float = 100.0

    # splits: semillas distintas -> muestras distintas
    n_train: int = 20000
    n_val: int = 1000
    seed_train: int = 1
    seed_val: int = 2
    renovar_por_epoca: bool = False     # True: muestras de train nuevas en cada epoca

    # espejo (requiere datos.simulador.usar_espejo: true; sus campos y anillos_hacia_objetivo van en
    # datos.simulador). Geometria aleatoria por muestra, con su propio flujo aleatorio (data/simulacion.py)
    espejo_angulo_eje_rango_deg: tuple = None   # beta (angulo desde el EJE OPTICO) uniforme en [min, max];
                                                # None -> angulo_espejo_eje_deg de datos.simulador
    espejo_orientacion_aleatoria: bool = False  # phi uniforme en [0, 360)
    espejo_punto_aleatorio: bool = False    # punto de la linea del espejo aleatorio: uniforme en el FOV o, con
                                            # espejo_linea_rango_fov, con la linea en el borde de la imagen
    espejo_linea_rango_fov: tuple = None    # [min, max]: la interseccion del espejo con el plano focal queda a
                                            # u * h del centro del FOV, u uniforme en [min, max], h = semiancho del
                                            # FOV a lo largo de m (1 = el borde), con el centro del lado de la
                                            # muestra (phi apunta hacia el interior). [1/3, 1.1]: tercio exterior
    canal_distancia_espejo: bool = False    # entrada con un canal mas: distancia con signo a la interseccion del
                                            # espejo con el plano focal (+ hacia la muestra), / escala_distancia_px
    escala_distancia_px: float = None       # None -> max(H, W) de datos.simulador (el FOV de entrenamiento)
    max_reintentos_espejo: int = 20         # una muestra con algun reflejo sin dibujar (fuera del banco) se
                                            # regenera con otro video_id del simulador; se cuenta en meta

    ratio_reflejo_rango: tuple = None       # ratio_reflejo uniforme en [min, max] por muestra (su propio flujo);
                                            # None -> el de datos.simulador. Requiere el espejo
    prob_sin_emisor: float = 0.0            # probabilidad de que una muestra no tenga emisores (n = 0; su propio
                                            # flujo, un uniforme por muestra, solo si > 0): escenas vacias para
                                            # entrenar a no detectar. 0 -> las muestras de siempre, bit a bit

    # celula (requiere datos.simulador.usar_celula: true): sorteada por muestra con su propio flujo
    celula_diametro_rango_um: tuple = None  # diametro uniforme en [min, max]; None -> el de datos.simulador
    celula_altura_rango_nm: tuple = None    # z del centro uniforme en [min, max]; None -> el de datos.simulador
    celula_contacto_centrado: bool = False  # el contacto celula-espejo en el centro del FOV (mas un
                                            # desplazamiento uniforme de +-celula_desplazamiento_px por eje);
                                            # fija espejo_punto_px y celula_centro_px de cada muestra
    celula_desplazamiento_px: float = 0.0

    # PSF aleatorizada por muestra (simulador v2), con su propio flujo: la pupila de la muestra la comparten
    # el real y su reflejo. None -> el valor de datos.simulador (sin aleatorizar)
    psf_amp_esferica_rango: tuple = None    # amp_esferica [rad] uniforme en [min, max] (mascara esferica)
    psf_astig_rango: tuple = None           # amp_astig [rad] uniforme en [min, max], angulo uniforme en [0, 180)
    psf_coma_rango: tuple = None            # amp_coma [rad] uniforme en [min, max], angulo uniforme en [0, 360)

    # P2 (cabeza de reflejos; resultados/resultados_physics_informed_paso0.md): el item lleva las posiciones
    # (x', y') de los reflejos objetivo y el GT gana snr_reflejo y reflejo_visible. Requiere el espejo
    reflejos: bool = False
    reflejos_visibilidad: str = "snr"       # "snr": solo los reflejos en el FOV con snr_reflejo >= reflejos_snr_min;
                                            # "todos": todos los reflejos en el FOV (ablacion)
    reflejos_snr_min: float = 3.46          # SNR del pixel pico del reflejo con P(deteccion clasica) = 0.5, ajustado
                                            # en entrenamiento (semilla 1) en el Paso 0; fijado antes de ver el test

    def __post_init__(self):
        if self.read_noise_rango is not None:
            self.read_noise_rango = tuple(float(v) for v in self.read_noise_rango)
        if self.espejo_angulo_eje_rango_deg is not None:
            self.espejo_angulo_eje_rango_deg = tuple(float(v) for v in self.espejo_angulo_eje_rango_deg)
        if self.espejo_linea_rango_fov is not None:
            self.espejo_linea_rango_fov = tuple(float(v) for v in self.espejo_linea_rango_fov)
        for c in ("celula_diametro_rango_um", "celula_altura_rango_nm", "ratio_reflejo_rango",
                  "psf_amp_esferica_rango", "psf_astig_rango", "psf_coma_rango"):
            if getattr(self, c) is not None:
                setattr(self, c, tuple(float(v) for v in getattr(self, c)))
        self.validar()

    @property
    def usa_espejo(self):
        """True si alguna opcion de espejo de esta seccion esta activa."""
        return (self.espejo_angulo_eje_rango_deg is not None or self.espejo_orientacion_aleatoria
                or self.espejo_punto_aleatorio or self.canal_distancia_espejo)

    @property
    def celula_aleatoria(self):
        """True si la celula se sortea o se ubica por muestra."""
        return (self.celula_diametro_rango_um is not None or self.celula_altura_rango_nm is not None
                or self.celula_contacto_centrado)

    @property
    def psf_aleatoria(self):
        """True si la pupila se sortea por muestra."""
        return any(r is not None for r in (self.psf_amp_esferica_rango, self.psf_astig_rango, self.psf_coma_rango))

    @property
    def canales_entrada(self):
        """Canales de entrada de la red: los de la imagen mas el de distancia al espejo."""
        return self.canales + int(self.canal_distancia_espejo)

    def validar(self):
        _exige(isinstance(self.simulador, dict), "datos.simulador debe ser un diccionario")
        _exige(self.canales >= 1, "datos.canales debe ser >= 1")
        _exige(self.fotones_dispersion is None or self.fotones_dispersion >= 1,
               "datos.fotones_dispersion debe ser >= 1 (o null)")
        _exige(0 <= self.prob_rango_completo <= 1, "datos.prob_rango_completo debe estar en [0, 1]")
        _exige(0 <= self.prob_fondo_uniforme <= 1, "datos.prob_fondo_uniforme debe estar en [0, 1]")
        if self.read_noise_rango is not None:
            lo, hi = self.read_noise_rango
            _exige(0 <= lo <= hi, "datos.read_noise_rango: se requiere 0 <= min <= max")
        _exige(self.normalizacion in NORMALIZACIONES, f"normalizacion desconocida: {self.normalizacion}")
        _exige(self.escala_entrada > 0, "datos.escala_entrada debe ser positiva")
        _exige(self.n_train >= 1 and self.n_val >= 1, "datos.n_train y datos.n_val deben ser >= 1")
        _exige(self.seed_train != self.seed_val, "seed_train y seed_val deben ser distintas (si no, train y val se solapan)")
        if self.espejo_angulo_eje_rango_deg is not None:
            lo, hi = self.espejo_angulo_eje_rango_deg
            _exige(-90 < lo <= hi < 90, "datos.espejo_angulo_eje_rango_deg: se requiere -90 < min <= max < 90")
        if self.espejo_linea_rango_fov is not None:
            lo, hi = self.espejo_linea_rango_fov
            _exige(0 <= lo <= hi, "datos.espejo_linea_rango_fov: se requiere 0 <= min <= max")
            _exige(self.espejo_punto_aleatorio, "datos.espejo_linea_rango_fov requiere espejo_punto_aleatorio: true")
        _exige(self.escala_distancia_px is None or self.escala_distancia_px > 0,
               "datos.escala_distancia_px debe ser positiva (o null)")
        _exige(self.max_reintentos_espejo >= 0, "datos.max_reintentos_espejo debe ser >= 0")
        _exige(not self.usa_espejo or self.simulador.get("usar_espejo", False),
               "las opciones datos.espejo_* y canal_distancia_espejo requieren datos.simulador.usar_espejo: true")
        _exige(0.0 <= self.prob_sin_emisor < 1.0, "datos.prob_sin_emisor debe estar en [0, 1)")
        if self.ratio_reflejo_rango is not None:
            lo, hi = self.ratio_reflejo_rango
            _exige(0 <= lo <= hi <= 1, "datos.ratio_reflejo_rango: se requiere 0 <= min <= max <= 1")
            _exige(self.simulador.get("usar_espejo", False), "datos.ratio_reflejo_rango requiere el espejo")
        _exige(not self.celula_aleatoria or self.simulador.get("usar_celula", False),
               "las opciones datos.celula_* requieren datos.simulador.usar_celula: true")
        if self.celula_diametro_rango_um is not None:
            lo, hi = self.celula_diametro_rango_um
            _exige(0 < lo <= hi, "datos.celula_diametro_rango_um: se requiere 0 < min <= max")
        if self.celula_altura_rango_nm is not None:
            lo, hi = self.celula_altura_rango_nm
            _exige(lo <= hi, "datos.celula_altura_rango_nm: se requiere min <= max")
        _exige(self.celula_desplazamiento_px >= 0, "datos.celula_desplazamiento_px debe ser >= 0")
        if self.celula_contacto_centrado:
            _exige(self.simulador.get("usar_espejo", False) and not self.espejo_punto_aleatorio,
                   "datos.celula_contacto_centrado requiere el espejo y espejo_punto_aleatorio: false "
                   "(el contacto fija la linea del espejo)")
        for c in ("psf_amp_esferica_rango", "psf_astig_rango", "psf_coma_rango"):
            if getattr(self, c) is not None:
                lo, hi = getattr(self, c)
                _exige(0 <= lo <= hi, f"datos.{c}: se requiere 0 <= min <= max")
        if self.psf_amp_esferica_rango is not None:
            _exige(self.simulador.get("mascara", "esferica") == "esferica",
                   "datos.psf_amp_esferica_rango requiere datos.simulador.mascara: esferica")
        _exige(isinstance(self.reflejos, bool), "datos.reflejos debe ser true o false")
        _exige(self.reflejos_visibilidad in VISIBILIDADES, f"datos.reflejos_visibilidad desconocida: "
               f"{self.reflejos_visibilidad} (opciones: {VISIBILIDADES})")
        _exige(self.reflejos_snr_min >= 0, "datos.reflejos_snr_min debe ser >= 0")
        if self.reflejos:
            _exige(self.simulador.get("usar_espejo", False), "datos.reflejos requiere datos.simulador.usar_espejo: true")
            beta_fija = (self.espejo_angulo_eje_rango_deg is None
                         or self.espejo_angulo_eje_rango_deg[0] == self.espejo_angulo_eje_rango_deg[1])
            _exige(self.reflejos_visibilidad == "todos" or (beta_fija and not self.psf_aleatoria),
                   "datos.reflejos con visibilidad snr usa una tabla de p_max(z') por (beta, pupila): requiere beta "
                   "fijo y la pupila sin sortear (con beta o pupila por muestra no esta implementado)")


@dataclass
class ConfigTarget:
    upsampling: int = 4                 # voxeles por pixel en x e y
    dz_nm: float = 50.0                 # tamano del voxel en z
    planos_margen: int = 2              # planos extra bajo y sobre z_rango_nm: gaussianas sin truncar en los bordes
    sigma_xy_vox: float = 1.0           # sigma de la gaussiana del target, en voxeles
    sigma_z_vox: float = 1.0
    escala: float = 100.0               # valor pico de cada gaussiana (factor de escala de DeepSTORM3D)
    sigma_reflejo_nm: float = 25.0      # P2: sigma lateral de la gaussiana 2D de cada reflejo (pico = escala)

    def __post_init__(self):
        self.validar()

    def validar(self):
        _exige(self.sigma_reflejo_nm > 0, "target.sigma_reflejo_nm debe ser positivo")
        _exige(int(self.upsampling) == self.upsampling and self.upsampling >= 1,
               "target.upsampling debe ser un entero >= 1")
        _exige(self.dz_nm > 0, "target.dz_nm debe ser positivo")
        _exige(self.planos_margen >= 0, "target.planos_margen debe ser >= 0")
        _exige(self.sigma_xy_vox > 0 and self.sigma_z_vox > 0, "las sigmas del target deben ser positivas")
        _exige(self.escala > 0, "target.escala debe ser positiva")


MODOS_UPSAMPLING = ("bilinear", "nearest")
NORMS = ("batch", "grupo")
ACTIVACIONES = ("hardtanh", "sigmoide")


@dataclass
class ConfigModelo:
    canales_base: int = 64              # filtros por capa (DeepSTORM3D: 64)
    dilataciones: tuple = (1, 2, 4, 8, 16)   # capas del encoder tras la primera; campo receptivo 1 + 2 (1 + suma)
    modo_upsampling: str = "bilinear"   # interpolacion x2 del decoder
    capas_salida: int = 2               # capas residuales con Nz canales antes de la conv 1x1
    norm: str = "batch"                 # "batch" o "grupo" (GroupNorm, para batches muy pequenos)
    pendiente_leaky: float = 0.2
    activacion_salida: str = "hardtanh" # "hardtanh": recorta a [0, escala] (DeepSTORM3D); "sigmoide": escala * sigmoid
    cabeza_reflejos: bool = False       # P2: cabeza 2D de reflejos sobre las caracteristicas del decoder; la red
                                        # devuelve (volumen, mapa de reflejos). Apagada: la red de siempre
    canales_cabeza_reflejos: int = 16   # canales intermedios de esa cabeza (conv 3x3 F -> C_r -> conv 1x1 -> 1)

    def __post_init__(self):
        self.dilataciones = tuple(int(d) for d in self.dilataciones)
        self.validar()

    def validar(self):
        _exige(isinstance(self.cabeza_reflejos, bool), "modelo.cabeza_reflejos debe ser true o false")
        _exige(self.canales_cabeza_reflejos >= 1, "modelo.canales_cabeza_reflejos debe ser >= 1")
        _exige(self.canales_base >= 1, "modelo.canales_base debe ser >= 1")
        _exige(all(d >= 1 for d in self.dilataciones), "modelo.dilataciones deben ser >= 1")
        _exige(self.modo_upsampling in MODOS_UPSAMPLING, f"modo_upsampling desconocido: {self.modo_upsampling}")
        _exige(self.capas_salida >= 0, "modelo.capas_salida debe ser >= 0")
        _exige(self.norm in NORMS, f"norm desconocida: {self.norm}")
        _exige(self.activacion_salida in ACTIVACIONES, f"activacion_salida desconocida: {self.activacion_salida}")


@dataclass
class ConfigPerdida:
    terminos: dict = field(default_factory=lambda: {"mse": 1.0, "dice": 1.0})   # termino -> peso
    suavizado_dice: float = 1.0
    # P2 (solo con modelo.cabeza_reflejos): total = sum terminos(volumen) + peso_reflejos * sum terminos_reflejos(mapa)
    peso_reflejos: float = 1.0
    terminos_reflejos: dict = field(default_factory=lambda: {"mse": 1.0, "dice": 1.0})

    def __post_init__(self):
        self.validar()

    def validar(self):
        _exige(isinstance(self.terminos, dict) and self.terminos, "perdida.terminos debe ser un dict no vacio")
        _exige(all(w >= 0 for w in self.terminos.values()), "los pesos de la perdida deben ser >= 0")
        _exige(isinstance(self.terminos_reflejos, dict) and self.terminos_reflejos,
               "perdida.terminos_reflejos debe ser un dict no vacio")
        _exige(self.peso_reflejos >= 0 and all(w >= 0 for w in self.terminos_reflejos.values()),
               "los pesos de la perdida de reflejos deben ser >= 0")
        _exige(self.suavizado_dice > 0, "perdida.suavizado_dice debe ser positivo")


MODOS_AMP = ("fp16", "bf16", "no")


@dataclass
class ConfigEntrenamiento:
    nombre: str = "corrida"             # prefijo de la carpeta de la corrida
    epocas: int = 30
    batch: int = 8
    acumulacion: int = 1                # batches por paso del optimizador (batch efectivo = batch * acumulacion)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    amp: str = "fp16"                   # "fp16" (con GradScaler), "bf16" o "no"; en CPU fp16 se desactiva
    clip_grad: float = None             # norma maxima del gradiente; None -> sin recorte
    factor_lr: float = 0.5              # ReduceLROnPlateau sobre la perdida de validacion
    paciencia_lr: int = 3
    lr_min: float = 1e-5
    parada_temprana: int = None         # epocas sin mejorar en val antes de parar; None -> nunca
    workers: int = 2                    # procesos del DataLoader (simulan on-the-fly)
    dispositivo: str = "auto"           # "auto", "cpu" o "cuda"
    semilla: int = 0                    # pesos iniciales y orden de los batches
    log_cada: int = 50                  # iteraciones entre lineas de log_iter.csv
    checkpoint_cada: int = 0            # > 0: guarda tambien epoca_XXX.pt cada tantas epocas (0: no)
    metricas_val: bool = False          # recall, precision, Jaccard y RMSE de val en log.csv cada epoca
    datos_train: str = None             # carpeta de pregenerar.py; None -> on-the-fly
    datos_val: str = None
    carpeta_corridas: str = None        # None -> localizacion/corridas/; si no, relativa al directorio de trabajo
    inicializar_desde: str = None       # checkpoint (.pt) cuyos pesos del modelo inicializan la corrida (fine-tuning;
                                        # no el optimizador ni la epoca, eso es --reanudar). Se copia a la carpeta de la
                                        # corrida (inicializacion.pt + inicializacion.yaml con su sha256); el original
                                        # no se toca. Exige la misma arquitectura, rejilla y canales. None -> pesos nuevos

    def __post_init__(self):
        self.validar()

    def validar(self):
        _exige(self.epocas >= 1 and self.batch >= 1 and self.acumulacion >= 1,
               "epocas, batch y acumulacion deben ser >= 1")
        _exige(self.lr > 0 and self.weight_decay >= 0, "se requiere lr > 0 y weight_decay >= 0")
        _exige(self.amp in MODOS_AMP, f"amp desconocido: {self.amp}")
        _exige(self.clip_grad is None or self.clip_grad > 0, "clip_grad debe ser positivo (o null)")
        _exige(0 < self.factor_lr < 1 and self.paciencia_lr >= 0, "se requiere 0 < factor_lr < 1 y paciencia_lr >= 0")
        _exige(self.parada_temprana is None or self.parada_temprana >= 1, "parada_temprana debe ser >= 1 (o null)")
        _exige(self.workers >= 0 and self.log_cada >= 1, "se requiere workers >= 0 y log_cada >= 1")
        _exige(isinstance(self.checkpoint_cada, int) and self.checkpoint_cada >= 0,
               "checkpoint_cada debe ser un entero >= 0 (0: sin checkpoints por epoca)")
        _exige(isinstance(self.metricas_val, bool), "metricas_val debe ser true o false")
        _exige(self.dispositivo in ("auto", "cpu", "cuda"), f"dispositivo desconocido: {self.dispositivo}")


CONFIANZAS = ("pico", "masa")


@dataclass
class ConfigPostproc:
    """Salida de la red -> detecciones (postproc.py). No afecta el entrenamiento:
    infer.py y evaluate.py la cambian con --set postproc.campo=valor."""
    # por defecto: la mejor combinacion del barrido de checks/check_postproc.py en validacion (Jaccard 0.825)
    umbral: float = 0.4                 # confianza minima de una deteccion
    radio_xy_vox: int = 3               # semiancho de la ventana del maximo local, en voxeles (x, y)
    radio_z_planos: int = 3             # ... y en planos (z)
    radio_cm_xy_vox: int = 2            # semiancho de la ventana del centro de masa
    radio_cm_z_planos: int = 2
    confianza: str = "masa"             # "pico": maximo / escala; "masa": suma en la ventana del centro de masa / la de
                                        # una gaussiana del target (puede pasar de 1); "masa" depende menos del umbral
    # P2: mapa de reflejos (postproc.detectar_reflejos), igual pero en 2D
    reflejo_umbral: float = 0.4
    reflejo_radio_xy_vox: int = 3
    reflejo_radio_cm_xy_vox: int = 2
    reflejo_confianza: str = "masa"

    def __post_init__(self):
        self.validar()

    def validar(self):
        _exige(self.reflejo_umbral >= 0, "postproc.reflejo_umbral debe ser >= 0")
        _exige(all(int(r) == r and r >= 0 for r in (self.reflejo_radio_xy_vox, self.reflejo_radio_cm_xy_vox)),
               "los radios de postproc.reflejo_* deben ser enteros >= 0")
        _exige(self.reflejo_confianza in CONFIANZAS, f"postproc.reflejo_confianza desconocida: {self.reflejo_confianza}")
        _exige(self.umbral >= 0, "postproc.umbral debe ser >= 0")
        _exige(all(int(r) == r and r >= 0 for r in (self.radio_xy_vox, self.radio_z_planos,
                                                     self.radio_cm_xy_vox, self.radio_cm_z_planos)),
               "los radios de postproc deben ser enteros >= 0")
        _exige(self.confianza in CONFIANZAS, f"postproc.confianza desconocida: {self.confianza}")


@dataclass
class ConfigCorrida:
    datos: ConfigDatos = field(default_factory=ConfigDatos)
    target: ConfigTarget = field(default_factory=ConfigTarget)
    modelo: ConfigModelo = field(default_factory=ConfigModelo)
    perdida: ConfigPerdida = field(default_factory=ConfigPerdida)
    entrenamiento: ConfigEntrenamiento = field(default_factory=ConfigEntrenamiento)
    postproc: ConfigPostproc = field(default_factory=ConfigPostproc)

    def __post_init__(self):
        _exige(not self.modelo.cabeza_reflejos or self.datos.reflejos,
               "modelo.cabeza_reflejos requiere datos.reflejos: true (los items deben traer los reflejos)")


SECCIONES = {f.name: f.type for f in dataclasses.fields(ConfigCorrida)}


# ----------------------------------------------------------------------------
# YAML y linea de comandos
# ----------------------------------------------------------------------------

def aplicar_overrides(d, overrides):
    """Modifica el dict anidado d con entradas "a.b.c=valor" (valor en sintaxis YAML)."""
    for o in overrides:
        clave, sep, valor = o.partition("=")
        _exige(sep and clave.strip(), f"override invalido (se espera clave=valor): {o!r}")
        *ruta, hoja = clave.strip().split(".")
        nodo = d
        for k in ruta:
            nodo = nodo.setdefault(k, {})
            _exige(isinstance(nodo, dict), f"override {o!r}: {k} no es una seccion")
        nodo[hoja] = yaml.safe_load(valor)
    return d


def desde_dict(d):
    """ConfigCorrida desde un dict {seccion: {campo: valor}}; rechaza claves desconocidas."""
    desconocidas = set(d) - set(SECCIONES)
    _exige(not desconocidas, f"secciones desconocidas: {sorted(desconocidas)}")
    kw = {}
    for nombre, clase in SECCIONES.items():
        sec = d.get(nombre) or {}
        extra = set(sec) - {f.name for f in dataclasses.fields(clase)}
        _exige(not extra, f"{nombre}: campos desconocidos {sorted(extra)}")
        kw[nombre] = clase(**sec)
    return ConfigCorrida(**kw)


def cargar_config(ruta=None, overrides=()):
    """Lee el YAML (o los valores por defecto si ruta es None) y aplica los overrides."""
    d = yaml.safe_load(Path(ruta).read_text()) if ruta else None
    return desde_dict(aplicar_overrides(d or {}, overrides))


def _a_listas(x):
    """Tuplas -> listas, recursivo (yaml.safe_dump no acepta tuplas)."""
    if isinstance(x, dict):
        return {k: _a_listas(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_a_listas(v) for v in x]
    return x


def a_dict(cfg):
    """Dataclass (anidada) -> dict serializable a YAML."""
    return _a_listas(asdict(cfg))


def guardar_yaml(d, ruta):
    Path(ruta).write_text(yaml.safe_dump(_a_listas(d), sort_keys=False))


def agregar_argumentos(parser: argparse.ArgumentParser):
    """--config y --set, comunes a todos los scripts."""
    parser.add_argument("--config", default=None, help="YAML de la corrida (sin el: valores por defecto)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="modifica campos del YAML, p. ej. --set datos.simulador.H=32 target.dz_nm=100")
    return parser


def config_desde_args(args):
    return cargar_config(args.config, args.set)
