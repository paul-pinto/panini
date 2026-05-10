import io
from dataclasses import dataclass, replace
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# PaniniLab Bolivia 2026
# Streamlit simulator + exchange + resale + public FAQ
# Jhonny Paul Pinto Phillips
# ============================================================

st.set_page_config(
    page_title="PaniniLab Bolivia 2026",
    page_icon="⚽",
    layout="wide",
)


# ============================================================
# Configuración
# ============================================================

@dataclass(frozen=True)
class PaniniConfig:
    n_stickers: int = 980
    stickers_per_pack: int = 7
    packs_per_box: int = 104

    album_cost: float = 21.0
    pack_cost: float = 9.50
    box_cost: float = 894.40
    direct_cost: float = 5.0

    direct_limit: Optional[int] = None
    seed: int = 1337


@dataclass(frozen=True)
class ExchangeConfig:
    network_size: int = 0
    base_match_probability: float = 0.015
    trade_interval_packs: int = 10
    max_trades_per_event: Optional[int] = None


@dataclass(frozen=True)
class ResaleConfig:
    enabled: bool = False
    resale_price: float = 1.50
    sale_probability: float = 0.25
    sale_interval_packs: int = 10
    max_sales_per_event: Optional[int] = None
    priority: str = "Intercambiar primero"  # Intercambiar primero | Vender primero | Automático por valor esperado


# ============================================================
# Tutorial público / FAQ colapsable
# ============================================================

def render_public_tutorial() -> None:
    """Sección pública de ayuda para usuarios no técnicos."""
    with st.expander("📘 ¿Cómo usar PaniniLab? Guía rápida para coleccionistas", expanded=False):
        st.markdown(
            """
            ### ¿Qué es PaniniLab?

            **PaniniLab Bolivia 2026** es un simulador que estima cuánto podría costar completar el álbum Panini FIFA World Cup 2026 bajo distintas estrategias.

            El simulador compara cinco caminos principales:

            1. Comprar sobres hasta completar.
            2. Comprar sobres hasta cierto punto y luego comprar faltantes directamente.
            3. Comprar una o más cajas al inicio.
            4. Intercambiar repetidas con una red de coleccionistas.
            5. Vender repetidas para recuperar parte del gasto.

            El resultado no es una promesa exacta. Es una estimación estadística basada en muchas simulaciones.
            """
        )

        st.markdown("---")
        st.markdown("### Configuración recomendada para empezar")
        st.code(
            """Costo álbum = 21 Bs
Costo sobre = 9.50 Bs
Costo caja = 894.40 Bs
Compra directa = 5 Bs
Cajas iniciales = 1
Red = 10 o 50
Probabilidad base de match = 0.015
Intercambio cada 10 sobres
Reventa = desactivada al inicio
Simulaciones = 3,000""",
            language="text",
        )

        st.markdown("---")
        st.markdown("### Cómo leer las métricas")
        st.markdown(
            """
            - **Costo medio:** gasto promedio estimado.
            - **P50:** mediana; la mitad de las simulaciones costaron menos que ese valor.
            - **P95:** escenario conservador; el 95% de las simulaciones costaron menos que ese valor.
            - **Costo bruto:** gasto antes de descontar reventa.
            - **Ingreso por venta:** dinero recuperado vendiendo repetidas.
            - **Costo neto:** costo bruto menos ingreso por venta.
            - **Trades:** intercambios exitosos.
            - **Vendidas:** repetidas vendidas.
            """
        )

        st.markdown("---")
        st.markdown("### Qué significa el umbral `r`")
        st.markdown(
            """
            El umbral `r` indica cuántas figuritas faltantes quedan cuando el simulador deja de comprar sobres y pasa a compra directa.

            Ejemplo: si `r = 91`, el simulador compra sobres hasta que falten 91 figuritas o menos. Luego compra directamente las faltantes.

            Regla aproximada:

            ```text
            r* = (costo_sobre × total_figuritas) / (figuritas_por_sobre × costo_directo)
            ```

            Con sobre a Bs 9.50:

            - Compra directa a Bs 5 → `r* ≈ 266`
            - Compra directa a Bs 15 → `r* ≈ 89`

            Con intercambio, el umbral óptimo puede ser menor porque la red ayuda a conseguir faltantes sin compra directa.
            """
        )

    with st.expander("🔁 Intercambio: qué significa la red", expanded=False):
        st.markdown(
            """
            El intercambio convierte repetidas en faltantes.

            La probabilidad agregada de encontrar un intercambio útil se calcula como:

            ```text
            q(n,p) = 1 - (1-p)^n
            ```

            Donde:

            - `n` = tamaño de red.
            - `p` = probabilidad base de match por miembro.

            Ejemplo:

            ```text
            n = 10
            p = 0.015
            q ≈ 0.1403
            ```

            Esto significa que cada repetida candidata tiene cerca de 14% de probabilidad de convertirse en una faltante durante una ronda de intercambio.
            """
        )

    with st.expander("💸 Reventa: cómo interpretarla sin engañarse", expanded=False):
        st.markdown(
            """
            La reventa permite recuperar dinero vendiendo repetidas, pero no debe interpretarse como ingreso garantizado.

            El simulador usa:

            ```text
            ingreso = precio_por_repetida × repetidas_vendidas
            costo_neto = costo_bruto - ingreso
            ```

            El parámetro más importante es la **tasa efectiva de venta** (`alpha`).

            | Alpha | Interpretación |
            |---:|---|
            | 0.00 | No se vende nada |
            | 0.10 | Mercado débil o venta selectiva |
            | 0.25 | Mercado moderado |
            | 0.50 | Mercado fuerte |
            | 1.00 | Reventa perfecta, escenario extremo |

            Para uso realista, evita asumir 100% salvo que quieras hacer un stress test.
            """
        )

    with st.expander("⚖️ ¿Intercambiar primero o vender primero?", expanded=False):
        st.markdown(
            """
            Una repetida no puede intercambiarse y venderse al mismo tiempo. Por eso el simulador permite elegir prioridad:

            - **Intercambiar primero:** recomendado para escenarios conservadores.
            - **Vender primero:** útil si el mercado de reventa es muy fuerte.
            - **Automático por valor esperado:** compara matemáticamente ambas opciones.

            El simulador compara:

            ```text
            Valor esperado de intercambio = q(n,p) × costo_directo
            Valor esperado de venta = alpha × precio_reventa
            ```

            Si el valor de intercambio es mayor, conviene intercambiar primero. Si el valor de venta es mayor, conviene vender primero.
            """
        )

    with st.expander("🧪 Ejemplos prácticos", expanded=False):
        st.markdown("#### 1) Comparar estrategias base sin reventa")
        st.code(
            """Compra directa = 5 Bs
Cajas iniciales = 1
Red = 10
p = 0.015
Umbral r = 266
Reventa = desactivada""",
            language="text",
        )

        st.markdown("#### 2) Política eficiente con compra directa barata")
        st.code(
            """Compra directa = 5 Bs
Red = 50
Cajas iniciales = 1
Umbral r ≈ 91
Reventa = desactivada""",
            language="text",
        )

        st.markdown("#### 3) Probar reventa moderada")
        st.code(
            """Reventa = activada
Precio por repetida = 1.50 Bs
Tasa efectiva = 0.25
Prioridad = Intercambiar primero
Red = 50
Cajas iniciales = 1
Umbral r = 91""",
            language="text",
        )

        st.markdown("#### 4) Stress test de álbum casi gratis")
        st.code(
            """Reventa = activada
Precio por repetida = 1.50 Bs
Tasa efectiva = 1.00
Prioridad = Vender primero
Cajas iniciales = 8 a 12""",
            language="text",
        )
        st.warning("Este último escenario no es realista: sirve para medir el límite superior si pudieras vender todas las repetidas.")

    with st.expander("⚠️ Errores comunes", expanded=False):
        st.markdown(
            """
            - **Creer que el costo medio es una promesa:** no lo es, es un promedio.
            - **Ignorar el P95:** el P95 sirve para presupuestar con más prudencia.
            - **Asumir que todas las repetidas se venden:** normalmente no pasa.
            - **Vender demasiado pronto:** puede quitar material útil para intercambio.
            - **Usar redes demasiado optimistas:** una red grande no garantiza intercambios infinitos.
            - **Usar pocas simulaciones:** para resultados finales usa 3,000 o más.
            """
        )

    with st.expander("✅ Conclusión rápida", expanded=False):
        st.markdown(
            """
            La estrategia inteligente normalmente combina:

            1. Una caja inicial.
            2. Red amplia de intercambio.
            3. Compra directa al final.
            4. Reventa selectiva de repetidas.

            **Comprar sobres hasta completar suele ser la forma más cara.**
            """
        )


# ============================================================
# Fórmulas analíticas
# ============================================================

@st.cache_data(show_spinner=False)
def harmonic_number(n: int) -> float:
    return sum(1.0 / i for i in range(1, n + 1))


def expected_stickers_to_complete(n: int) -> float:
    return n * harmonic_number(n)


def expected_stickers_until_missing(n: int, missing: int) -> float:
    if missing <= 0:
        return expected_stickers_to_complete(n)
    if missing >= n:
        return 0.0
    return n * (harmonic_number(n) - harmonic_number(missing))


def approximate_cutoff(cfg: PaniniConfig) -> float:
    if cfg.direct_cost <= 0:
        return cfg.n_stickers
    return (cfg.pack_cost * cfg.n_stickers) / (cfg.stickers_per_pack * cfg.direct_cost)


def exact_pack_expected_new(missing: int, cfg: PaniniConfig) -> float:
    q = 1.0 - (1.0 - 1.0 / cfg.n_stickers) ** cfg.stickers_per_pack
    return missing * q


def exact_pack_marginal_cost(missing: int, cfg: PaniniConfig) -> float:
    exp_new = exact_pack_expected_new(missing, cfg)
    if exp_new <= 0:
        return np.inf
    return cfg.pack_cost / exp_new


def expected_cost_cutoff_analytic(missing_cutoff: int, cfg: PaniniConfig) -> Dict[str, float]:
    stickers_random = expected_stickers_until_missing(cfg.n_stickers, missing_cutoff)
    packs_random = stickers_random / cfg.stickers_per_pack
    random_cost = packs_random * cfg.pack_cost
    direct_cost = missing_cutoff * cfg.direct_cost
    total_cost = cfg.album_cost + random_cost + direct_cost
    return {
        "missing_cutoff": missing_cutoff,
        "expected_random_stickers": stickers_random,
        "expected_packs": packs_random,
        "random_cost": random_cost,
        "direct_cost": direct_cost,
        "album_cost": cfg.album_cost,
        "total_cost": total_cost,
    }


# ============================================================
# Motor Monte Carlo
# ============================================================

def new_album(cfg: PaniniConfig) -> np.ndarray:
    return np.zeros(cfg.n_stickers, dtype=bool)


def count_collected(album: np.ndarray) -> int:
    return int(album.sum())


def count_missing(album: np.ndarray) -> int:
    return int((~album).sum())


def draw_stickers(n_draws: int, cfg: PaniniConfig, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, cfg.n_stickers, size=n_draws)


def draw_stickers_weighted(n_draws: int, cfg: PaniniConfig, rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    return rng.choice(np.arange(cfg.n_stickers), size=n_draws, replace=True, p=probabilities)


def apply_draws_exact(album: np.ndarray, draws: np.ndarray) -> Tuple[int, int]:
    new = 0
    duplicates = 0
    for sticker in draws:
        if album[sticker]:
            duplicates += 1
        else:
            album[sticker] = True
            new += 1
    return new, duplicates


def exchange_probability(exchange_cfg: ExchangeConfig) -> float:
    if exchange_cfg.network_size <= 0:
        return 0.0
    return 1.0 - (1.0 - exchange_cfg.base_match_probability) ** exchange_cfg.network_size


def attempt_exchange(album: np.ndarray, duplicate_bank: int, exchange_cfg: ExchangeConfig, rng: np.random.Generator) -> Tuple[int, int]:
    missing_ids = np.flatnonzero(~album)
    missing_count = len(missing_ids)
    if missing_count == 0 or duplicate_bank <= 0:
        return 0, duplicate_bank

    p = exchange_probability(exchange_cfg)
    candidates = min(duplicate_bank, missing_count)
    if exchange_cfg.max_trades_per_event is not None:
        candidates = min(candidates, exchange_cfg.max_trades_per_event)

    trades = int(rng.binomial(candidates, p))
    if trades > 0:
        chosen = rng.choice(missing_ids, size=trades, replace=False)
        album[chosen] = True

    return trades, int(duplicate_bank - trades)


def attempt_resale(duplicate_bank: int, resale_cfg: ResaleConfig, rng: np.random.Generator) -> Tuple[int, int, float]:
    if not resale_cfg.enabled or duplicate_bank <= 0:
        return 0, duplicate_bank, 0.0

    candidates = duplicate_bank
    if resale_cfg.max_sales_per_event is not None:
        candidates = min(candidates, resale_cfg.max_sales_per_event)

    sold = int(rng.binomial(candidates, resale_cfg.sale_probability))
    revenue = float(sold * resale_cfg.resale_price)
    return sold, int(duplicate_bank - sold), revenue


def duplicate_policy_order(cfg: PaniniConfig, exchange_cfg: ExchangeConfig, resale_cfg: ResaleConfig) -> str:
    if resale_cfg.priority != "Automático por valor esperado":
        return resale_cfg.priority

    exchange_value = exchange_probability(exchange_cfg) * cfg.direct_cost
    resale_value = resale_cfg.sale_probability * resale_cfg.resale_price
    if exchange_value >= resale_value:
        return "Intercambiar primero"
    return "Vender primero"


def process_duplicate_market(
    album: np.ndarray,
    duplicate_bank: int,
    cfg: PaniniConfig,
    exchange_cfg: ExchangeConfig,
    resale_cfg: ResaleConfig,
    rng: np.random.Generator,
    allow_exchange: bool = True,
    allow_resale: bool = True,
) -> Tuple[int, int, int, float]:
    trades = 0
    sold = 0
    revenue = 0.0
    order = duplicate_policy_order(cfg, exchange_cfg, resale_cfg)

    if order == "Intercambiar primero":
        if allow_exchange:
            trades, duplicate_bank = attempt_exchange(album, duplicate_bank, exchange_cfg, rng)
        if allow_resale:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
    else:
        if allow_resale:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
        if allow_exchange:
            trades, duplicate_bank = attempt_exchange(album, duplicate_bank, exchange_cfg, rng)

    return trades, sold, duplicate_bank, revenue


def simulation_result(
    strategy: str,
    gross_cost: float,
    resale_revenue: float,
    packs: int,
    boxes: int,
    direct_purchases: int,
    duplicates: int,
    collected_before_direct: int,
    missing_before_direct: int,
    completed: bool = True,
    extra: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    net_cost = gross_cost - resale_revenue
    result = {
        "strategy": strategy,
        "cost": float(net_cost),
        "net_cost": float(net_cost),
        "gross_cost": float(gross_cost),
        "resale_revenue": float(resale_revenue),
        "packs": int(packs),
        "boxes": int(boxes),
        "direct_purchases": int(direct_purchases),
        "duplicates": int(duplicates),
        "collected_before_direct": int(collected_before_direct),
        "missing_before_direct": int(missing_before_direct),
        "completed": bool(completed),
    }
    if extra:
        result.update(extra)
    return result


# ============================================================
# Estrategias
# ============================================================

def simulate_traditional(cfg: PaniniConfig, rng: np.random.Generator, resale_cfg: Optional[ResaleConfig] = None) -> Dict[str, float]:
    resale_cfg = resale_cfg or ResaleConfig(enabled=False)
    album = new_album(cfg)
    gross_cost = cfg.album_cost
    packs = 0
    duplicates_total = 0
    duplicate_bank = 0
    sold_total = 0
    resale_revenue = 0.0

    while count_missing(album) > 0:
        draws = draw_stickers(cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        packs += 1
        gross_cost += cfg.pack_cost

        if resale_cfg.enabled and packs % resale_cfg.sale_interval_packs == 0:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
            sold_total += sold
            resale_revenue += revenue

    sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
    sold_total += sold
    resale_revenue += revenue

    return simulation_result(
        strategy="Tradicional: sobres hasta completar",
        gross_cost=gross_cost,
        resale_revenue=resale_revenue,
        packs=packs,
        boxes=0,
        direct_purchases=0,
        duplicates=duplicates_total,
        collected_before_direct=cfg.n_stickers,
        missing_before_direct=0,
        extra={"sold_duplicates": sold_total, "trades": 0, "duplicate_bank_final": duplicate_bank},
    )


def simulate_hybrid_cutoff(cfg: PaniniConfig, rng: np.random.Generator, missing_cutoff: int, resale_cfg: Optional[ResaleConfig] = None) -> Dict[str, float]:
    resale_cfg = resale_cfg or ResaleConfig(enabled=False)
    album = new_album(cfg)
    gross_cost = cfg.album_cost
    packs = 0
    duplicates_total = 0
    duplicate_bank = 0
    sold_total = 0
    resale_revenue = 0.0

    while count_missing(album) > missing_cutoff:
        draws = draw_stickers(cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        packs += 1
        gross_cost += cfg.pack_cost

        if resale_cfg.enabled and packs % resale_cfg.sale_interval_packs == 0:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
            sold_total += sold
            resale_revenue += revenue

    sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
    sold_total += sold
    resale_revenue += revenue

    missing_before_direct = count_missing(album)
    collected_before_direct = count_collected(album)
    direct_purchases = missing_before_direct
    if cfg.direct_limit is not None:
        direct_purchases = min(direct_purchases, cfg.direct_limit)
    gross_cost += direct_purchases * cfg.direct_cost
    completed = direct_purchases == missing_before_direct

    return simulation_result(
        strategy=f"Híbrida: sobres hasta r≤{missing_cutoff}",
        gross_cost=gross_cost,
        resale_revenue=resale_revenue,
        packs=packs,
        boxes=0,
        direct_purchases=direct_purchases,
        duplicates=duplicates_total,
        collected_before_direct=collected_before_direct,
        missing_before_direct=missing_before_direct,
        completed=completed,
        extra={"sold_duplicates": sold_total, "trades": 0, "duplicate_bank_final": duplicate_bank},
    )


def simulate_boxes_then_hybrid(cfg: PaniniConfig, rng: np.random.Generator, initial_boxes: int, missing_cutoff: int, resale_cfg: Optional[ResaleConfig] = None) -> Dict[str, float]:
    resale_cfg = resale_cfg or ResaleConfig(enabled=False)
    album = new_album(cfg)
    gross_cost = cfg.album_cost
    packs = 0
    boxes = 0
    duplicates_total = 0
    duplicate_bank = 0
    sold_total = 0
    resale_revenue = 0.0

    for _ in range(initial_boxes):
        draws = draw_stickers(cfg.packs_per_box * cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        boxes += 1
        gross_cost += cfg.box_cost

        sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
        sold_total += sold
        resale_revenue += revenue

    while count_missing(album) > missing_cutoff:
        draws = draw_stickers(cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        packs += 1
        gross_cost += cfg.pack_cost

        if resale_cfg.enabled and packs % resale_cfg.sale_interval_packs == 0:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
            sold_total += sold
            resale_revenue += revenue

    sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
    sold_total += sold
    resale_revenue += revenue

    missing_before_direct = count_missing(album)
    collected_before_direct = count_collected(album)
    direct_purchases = missing_before_direct
    if cfg.direct_limit is not None:
        direct_purchases = min(direct_purchases, cfg.direct_limit)
    gross_cost += direct_purchases * cfg.direct_cost
    completed = direct_purchases == missing_before_direct

    return simulation_result(
        strategy=f"{initial_boxes} caja(s) + sobres hasta r≤{missing_cutoff}",
        gross_cost=gross_cost,
        resale_revenue=resale_revenue,
        packs=packs,
        boxes=boxes,
        direct_purchases=direct_purchases,
        duplicates=duplicates_total,
        collected_before_direct=collected_before_direct,
        missing_before_direct=missing_before_direct,
        completed=completed,
        extra={"sold_duplicates": sold_total, "trades": 0, "duplicate_bank_final": duplicate_bank},
    )


def simulate_hybrid_with_exchange(
    cfg: PaniniConfig,
    rng: np.random.Generator,
    missing_cutoff: int,
    exchange_cfg: ExchangeConfig,
    initial_boxes: int = 0,
    resale_cfg: Optional[ResaleConfig] = None,
    label_prefix: str = "Red",
) -> Dict[str, float]:
    resale_cfg = resale_cfg or ResaleConfig(enabled=False)
    album = new_album(cfg)
    gross_cost = cfg.album_cost
    packs = 0
    boxes = 0
    duplicates_total = 0
    duplicate_bank = 0
    trades_total = 0
    sold_total = 0
    resale_revenue = 0.0

    for _ in range(initial_boxes):
        draws = draw_stickers(cfg.packs_per_box * cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        boxes += 1
        gross_cost += cfg.box_cost

        trades, sold, duplicate_bank, revenue = process_duplicate_market(
            album, duplicate_bank, cfg, exchange_cfg, resale_cfg, rng,
            allow_exchange=True,
            allow_resale=resale_cfg.enabled,
        )
        trades_total += trades
        sold_total += sold
        resale_revenue += revenue

    while count_missing(album) > missing_cutoff:
        draws = draw_stickers(cfg.stickers_per_pack, cfg, rng)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        packs += 1
        gross_cost += cfg.pack_cost

        do_exchange = exchange_cfg.trade_interval_packs > 0 and packs % exchange_cfg.trade_interval_packs == 0
        do_resale = resale_cfg.enabled and resale_cfg.sale_interval_packs > 0 and packs % resale_cfg.sale_interval_packs == 0

        if do_exchange or do_resale:
            trades, sold, duplicate_bank, revenue = process_duplicate_market(
                album, duplicate_bank, cfg, exchange_cfg, resale_cfg, rng,
                allow_exchange=do_exchange,
                allow_resale=do_resale,
            )
            trades_total += trades
            sold_total += sold
            resale_revenue += revenue

    trades, sold, duplicate_bank, revenue = process_duplicate_market(
        album, duplicate_bank, cfg, exchange_cfg, resale_cfg, rng,
        allow_exchange=True,
        allow_resale=resale_cfg.enabled,
    )
    trades_total += trades
    sold_total += sold
    resale_revenue += revenue

    missing_before_direct = count_missing(album)
    collected_before_direct = count_collected(album)
    direct_purchases = missing_before_direct
    if cfg.direct_limit is not None:
        direct_purchases = min(direct_purchases, cfg.direct_limit)
    gross_cost += direct_purchases * cfg.direct_cost
    completed = direct_purchases == missing_before_direct

    suffix = " + reventa" if resale_cfg.enabled and label_prefix == "Red" else ""
    return simulation_result(
        strategy=f"{label_prefix}{suffix} n={exchange_cfg.network_size}, cajas={initial_boxes}, r≤{missing_cutoff}",
        gross_cost=gross_cost,
        resale_revenue=resale_revenue,
        packs=packs,
        boxes=boxes,
        direct_purchases=direct_purchases,
        duplicates=duplicates_total,
        collected_before_direct=collected_before_direct,
        missing_before_direct=missing_before_direct,
        completed=completed,
        extra={
            "trades": trades_total,
            "sold_duplicates": sold_total,
            "duplicate_bank_final": duplicate_bank,
            "exchange_probability": exchange_probability(exchange_cfg),
            "resale_effective_value": resale_cfg.sale_probability * resale_cfg.resale_price,
            "exchange_effective_value": exchange_probability(exchange_cfg) * cfg.direct_cost,
        },
    )


# ============================================================
# Rareza no uniforme
# ============================================================

def generate_sticker_probabilities(cfg: PaniniConfig, model: str, rare_fraction: float, rare_weight: float, rng: np.random.Generator) -> np.ndarray:
    n = cfg.n_stickers
    if model == "Uniforme":
        return np.ones(n) / n
    if model == "Rareza suave/fuerte":
        weights = np.ones(n)
        n_rare = int(round(n * rare_fraction))
        rare_ids = rng.choice(np.arange(n), size=n_rare, replace=False)
        weights[rare_ids] = rare_weight
        return weights / weights.sum()
    raise ValueError(f"Modelo de rareza no soportado: {model}")


def simulate_hybrid_weighted(cfg: PaniniConfig, rng: np.random.Generator, missing_cutoff: int, probabilities: np.ndarray, label: str, resale_cfg: Optional[ResaleConfig] = None) -> Dict[str, float]:
    resale_cfg = resale_cfg or ResaleConfig(enabled=False)
    album = new_album(cfg)
    gross_cost = cfg.album_cost
    packs = 0
    duplicates_total = 0
    duplicate_bank = 0
    sold_total = 0
    resale_revenue = 0.0

    while count_missing(album) > missing_cutoff:
        draws = draw_stickers_weighted(cfg.stickers_per_pack, cfg, rng, probabilities)
        _, dup = apply_draws_exact(album, draws)
        duplicates_total += dup
        duplicate_bank += dup
        packs += 1
        gross_cost += cfg.pack_cost

        if resale_cfg.enabled and packs % resale_cfg.sale_interval_packs == 0:
            sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
            sold_total += sold
            resale_revenue += revenue

    sold, duplicate_bank, revenue = attempt_resale(duplicate_bank, resale_cfg, rng)
    sold_total += sold
    resale_revenue += revenue

    missing_before_direct = count_missing(album)
    collected_before_direct = count_collected(album)
    direct_purchases = missing_before_direct
    if cfg.direct_limit is not None:
        direct_purchases = min(direct_purchases, cfg.direct_limit)
    gross_cost += direct_purchases * cfg.direct_cost
    completed = direct_purchases == missing_before_direct

    return simulation_result(
        strategy=f"Híbrida {label}: r≤{missing_cutoff}",
        gross_cost=gross_cost,
        resale_revenue=resale_revenue,
        packs=packs,
        boxes=0,
        direct_purchases=direct_purchases,
        duplicates=duplicates_total,
        collected_before_direct=collected_before_direct,
        missing_before_direct=missing_before_direct,
        completed=completed,
        extra={"sold_duplicates": sold_total, "trades": 0, "duplicate_bank_final": duplicate_bank},
    )


# ============================================================
# Ejecución, resumen y optimización
# ============================================================

def force_resale_on(resale_cfg: ResaleConfig) -> ResaleConfig:
    return replace(resale_cfg, enabled=True)


@st.cache_data(show_spinner=True)
def run_monte_carlo_cached(
    mode: str,
    n_sims: int,
    cfg: PaniniConfig,
    seed: int,
    missing_cutoff: int,
    initial_boxes: int,
    exchange_cfg: ExchangeConfig,
    resale_cfg: ResaleConfig,
    rarity_model: str,
    rare_fraction: float,
    rare_weight: float,
) -> pd.DataFrame:
    rows = []
    master_rng = np.random.default_rng(seed)
    seeds = master_rng.integers(0, 2**32 - 1, size=n_sims)

    probability_rng = np.random.default_rng(seed + 999)
    probabilities = generate_sticker_probabilities(cfg, rarity_model, rare_fraction, rare_weight, probability_rng)

    for sim_seed in seeds:
        rng = np.random.default_rng(int(sim_seed))

        if mode == "Tradicional":
            row = simulate_traditional(cfg, rng, resale_cfg)
        elif mode == "Híbrida":
            row = simulate_hybrid_cutoff(cfg, rng, missing_cutoff, resale_cfg)
        elif mode == "Cajas + híbrida":
            row = simulate_boxes_then_hybrid(cfg, rng, initial_boxes, missing_cutoff, resale_cfg)
        elif mode == "Red de intercambio":
            no_resale_cfg = replace(resale_cfg, enabled=False)
            row = simulate_hybrid_with_exchange(cfg, rng, missing_cutoff, exchange_cfg, initial_boxes, no_resale_cfg, label_prefix="Red")
        elif mode == "Red + reventa":
            row = simulate_hybrid_with_exchange(cfg, rng, missing_cutoff, exchange_cfg, initial_boxes, force_resale_on(resale_cfg), label_prefix="Red")
        elif mode == "Rareza no uniforme":
            row = simulate_hybrid_weighted(cfg, rng, missing_cutoff, probabilities, label=rarity_model.lower(), resale_cfg=resale_cfg)
        else:
            raise ValueError(f"Modo no soportado: {mode}")

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "sims": ("cost", "size"),
        "net_cost_mean": ("net_cost", "mean"),
        "net_cost_std": ("net_cost", "std"),
        "net_cost_min": ("net_cost", "min"),
        "net_cost_p05": ("net_cost", lambda x: np.percentile(x, 5)),
        "net_cost_p50": ("net_cost", lambda x: np.percentile(x, 50)),
        "net_cost_p95": ("net_cost", lambda x: np.percentile(x, 95)),
        "net_cost_max": ("net_cost", "max"),
        "gross_cost_mean": ("gross_cost", "mean"),
        "resale_revenue_mean": ("resale_revenue", "mean"),
        "packs_mean": ("packs", "mean"),
        "boxes_mean": ("boxes", "mean"),
        "direct_mean": ("direct_purchases", "mean"),
        "duplicates_mean": ("duplicates", "mean"),
        "completion_rate": ("completed", "mean"),
    }

    if "trades" in df.columns:
        aggregations["trades_mean"] = ("trades", "mean")
    if "sold_duplicates" in df.columns:
        aggregations["sold_mean"] = ("sold_duplicates", "mean")
    if "duplicate_bank_final" in df.columns:
        aggregations["dead_duplicates_mean"] = ("duplicate_bank_final", "mean")

    summary = df.groupby("strategy").agg(**aggregations).reset_index().sort_values("net_cost_mean")

    integer_cols = ["packs_mean", "boxes_mean", "direct_mean", "duplicates_mean", "trades_mean", "sold_mean", "dead_duplicates_mean"]
    for col in integer_cols:
        if col in summary.columns:
            summary[col] = summary[col].fillna(0).round().astype(int)

    summary["recovery_rate"] = summary["resale_revenue_mean"] / summary["gross_cost_mean"].replace(0, np.nan)
    return summary


def budget_risk_table(df: pd.DataFrame, budgets: List[float]) -> pd.DataFrame:
    rows = []
    for strategy, group in df.groupby("strategy"):
        costs = group["net_cost"].values
        for budget in budgets:
            rows.append({
                "strategy": strategy,
                "budget": budget,
                "probability_exceeding_budget": float(np.mean(costs > budget)),
                "probability_completing_within_budget": float(np.mean(costs <= budget)),
            })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=True)
def optimize_strategy_cached(
    cfg: PaniniConfig,
    seed: int,
    n_sims: int,
    cutoff_min: int,
    cutoff_max: int,
    cutoff_step: int,
    max_initial_boxes: int,
    network_sizes_csv: str,
    base_match_probability: float,
    trade_interval_packs: int,
    resale_cfg: ResaleConfig,
    objective: str,
) -> pd.DataFrame:
    cutoff_min = max(0, int(cutoff_min))
    cutoff_max = min(cfg.n_stickers, int(cutoff_max))
    cutoff_step = max(1, int(cutoff_step))

    cutoffs = list(range(cutoff_min, cutoff_max + 1, cutoff_step))
    box_options = list(range(0, int(max_initial_boxes) + 1))

    try:
        network_sizes = [int(x.strip()) for x in network_sizes_csv.split(",") if x.strip()]
    except ValueError:
        network_sizes = [0, 5, 10, 20, 50]
    network_sizes = sorted(set(max(0, n) for n in network_sizes))

    rows = []
    counter = 0

    def evaluate_candidate(label: str, kwargs: Dict) -> None:
        nonlocal counter, rows
        ex_cfg = kwargs.get("exchange_cfg", ExchangeConfig(network_size=0, base_match_probability=base_match_probability, trade_interval_packs=trade_interval_packs))
        mode = label
        candidate_resale_cfg = resale_cfg
        if label == "Red + reventa":
            candidate_resale_cfg = force_resale_on(resale_cfg)

        df = run_monte_carlo_cached(
            mode=mode,
            n_sims=int(n_sims),
            cfg=cfg,
            seed=int(seed) + counter * 9973,
            missing_cutoff=int(kwargs.get("missing_cutoff", 0)),
            initial_boxes=int(kwargs.get("initial_boxes", 0)),
            exchange_cfg=ex_cfg,
            resale_cfg=candidate_resale_cfg,
            rarity_model="Uniforme",
            rare_fraction=0.05,
            rare_weight=0.40,
        )

        net_mean = float(df["net_cost"].mean())
        net_std = float(df["net_cost"].std())
        net_p95 = float(np.percentile(df["net_cost"], 95))

        if objective == "Costo neto medio":
            score = net_mean
        elif objective == "Riesgo neto P95":
            score = net_p95
        else:
            score = net_mean + 0.25 * net_std

        rows.append({
            "family": label,
            "missing_cutoff": int(kwargs.get("missing_cutoff", 0)),
            "initial_boxes": int(kwargs.get("initial_boxes", 0)),
            "network_size": int(kwargs.get("network_size", 0)),
            "score": score,
            "net_cost_mean": net_mean,
            "net_cost_std": net_std,
            "net_cost_p05": float(np.percentile(df["net_cost"], 5)),
            "net_cost_p50": float(np.percentile(df["net_cost"], 50)),
            "net_cost_p95": net_p95,
            "gross_cost_mean": float(df["gross_cost"].mean()),
            "resale_revenue_mean": float(df["resale_revenue"].mean()),
            "packs_mean": int(round(float(df["packs"].mean()))),
            "boxes_mean": int(round(float(df["boxes"].mean()))),
            "direct_mean": int(round(float(df["direct_purchases"].mean()))),
            "duplicates_mean": int(round(float(df["duplicates"].mean()))),
            "sold_mean": int(round(float(df.get("sold_duplicates", pd.Series([0])).mean()))),
            "trades_mean": int(round(float(df.get("trades", pd.Series([0])).mean()))),
            "completion_rate": float(df["completed"].mean()),
        })
        counter += 1

    # Híbrida pura
    for cutoff in cutoffs:
        evaluate_candidate("Híbrida", {"missing_cutoff": cutoff, "initial_boxes": 0, "network_size": 0})

    # Cajas + híbrida
    for boxes in box_options:
        for cutoff in cutoffs:
            evaluate_candidate("Cajas + híbrida", {"missing_cutoff": cutoff, "initial_boxes": boxes, "network_size": 0})

    # Red y Red + reventa
    for boxes in box_options:
        for network_size in network_sizes:
            if network_size <= 0:
                continue
            ex_cfg = ExchangeConfig(network_size=network_size, base_match_probability=base_match_probability, trade_interval_packs=trade_interval_packs)
            for cutoff in cutoffs:
                evaluate_candidate("Red de intercambio", {"missing_cutoff": cutoff, "initial_boxes": boxes, "network_size": network_size, "exchange_cfg": ex_cfg})
                if resale_cfg.enabled:
                    evaluate_candidate("Red + reventa", {"missing_cutoff": cutoff, "initial_boxes": boxes, "network_size": network_size, "exchange_cfg": ex_cfg})

    return pd.DataFrame(rows).sort_values("score").reset_index(drop=True)


def make_csv_download(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


# ============================================================
# UI
# ============================================================

st.title("⚽ PaniniLab Bolivia 2026 by Paul Pinto")
st.caption("Simulador Monte Carlo para estrategias de compra, intercambio y venta de repetidas")
st.caption("Artículo académico asociado: https://www.paulpinto.com.bo/paper-panini/")
render_public_tutorial()

with st.sidebar:
    st.header("Parámetros fijos del álbum")
    n_stickers = 980
    stickers_per_pack = 7
    packs_per_box = 104
    st.info(
        f"""
        **Total de stickers:** {n_stickers}  
        **Stickers por sobre:** {stickers_per_pack}  
        **Sobres por caja:** {packs_per_box}
        """
    )

    st.header("Precios [Bs]")
    album_cost = st.number_input("Costo del álbum", min_value=0.0, value=21.0, step=1.0)
    pack_cost = st.number_input("Costo por sobre", min_value=0.0, value=9.50, step=0.5)
    box_cost = st.number_input("Costo por caja", min_value=0.0, value=894.40, step=1.0)
    direct_cost = st.number_input("Costo directo por faltante", min_value=0.0, value=5.0, step=0.5)

    direct_limit_enabled = st.checkbox("Limitar compra directa", value=False)
    direct_limit = None
    if direct_limit_enabled:
        direct_limit = st.number_input("Máximo de stickers directos", min_value=0, max_value=int(n_stickers), value=50, step=1)

    st.header("Estrategia")
    selected_modes = st.multiselect(
        "Estrategias a comparar",
        options=["Tradicional", "Híbrida", "Cajas + híbrida", "Red de intercambio", "Red + reventa", "Rareza no uniforme"],
        default=["Híbrida", "Cajas + híbrida", "Red de intercambio"],
    )

    temp_cfg = PaniniConfig(
        n_stickers=int(n_stickers),
        stickers_per_pack=int(stickers_per_pack),
        packs_per_box=int(packs_per_box),
        album_cost=float(album_cost),
        pack_cost=float(pack_cost),
        box_cost=float(box_cost),
        direct_cost=float(direct_cost),
        direct_limit=None if direct_limit is None else int(direct_limit),
    )

    suggested_cutoff = int(round(approximate_cutoff(temp_cfg)))
    suggested_cutoff = max(0, min(suggested_cutoff, temp_cfg.n_stickers))

    missing_cutoff = st.slider("Umbral de compra directa: faltantes r", 0, int(n_stickers), suggested_cutoff, 1)
    initial_boxes = st.slider("Cajas iniciales", 0, 15, 1, 1)

    st.header("Intercambio")
    network_size = st.slider("Tamaño de red", 0, 500, 10, 1)
    base_match_probability = st.slider("Probabilidad base de match por miembro", min_value=0.0, max_value=0.20, value=0.015, step=0.001, format="%.3f")
    trade_interval_packs = st.slider("Intentar intercambio cada N sobres", 1, 100, 10, 1)

    st.header("Venta de repetidas")
    resale_enabled = st.checkbox("Activar venta de repetidas", value=False)
    resale_price = st.number_input("Precio por repetida vendida [Bs]", min_value=0.0, value=1.50, step=0.10)
    sale_probability = st.slider("Tasa efectiva de venta", 0.0, 1.0, 0.25, 0.01, format="%.2f")
    sale_interval_packs = st.slider("Intentar venta cada N sobres", 1, 100, 10, 1)
    max_sales_enabled = st.checkbox("Limitar ventas por ronda", value=False)
    max_sales_per_event = None
    if max_sales_enabled:
        max_sales_per_event = st.number_input("Máximo de ventas por ronda", min_value=1, max_value=10000, value=100, step=1)
    resale_priority = st.selectbox("Prioridad para duplicados", ["Intercambiar primero", "Vender primero", "Automático por valor esperado"], index=0)

    st.header("Rareza")
    rarity_model = st.selectbox("Modelo de aparición", ["Uniforme", "Rareza suave/fuerte"], index=0)
    rare_fraction = st.slider("Fracción de stickers raros", 0.0, 0.50, 0.05, 0.01)
    rare_weight = st.slider("Peso relativo de raros", 0.05, 1.0, 0.40, 0.05)

    st.header("Monte Carlo")
    n_sims = st.slider("Número de simulaciones", 100, 20000, 3000, 100)
    seed = st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=1337, step=1)


cfg = PaniniConfig(
    n_stickers=int(n_stickers),
    stickers_per_pack=int(stickers_per_pack),
    packs_per_box=int(packs_per_box),
    album_cost=float(album_cost),
    pack_cost=float(pack_cost),
    box_cost=float(box_cost),
    direct_cost=float(direct_cost),
    direct_limit=None if direct_limit is None else int(direct_limit),
    seed=int(seed),
)

exchange_cfg = ExchangeConfig(network_size=int(network_size), base_match_probability=float(base_match_probability), trade_interval_packs=int(trade_interval_packs))
resale_cfg = ResaleConfig(
    enabled=bool(resale_enabled),
    resale_price=float(resale_price),
    sale_probability=float(sale_probability),
    sale_interval_packs=int(sale_interval_packs),
    max_sales_per_event=None if max_sales_per_event is None else int(max_sales_per_event),
    priority=resale_priority,
)


# ============================================================
# Métricas analíticas
# ============================================================

col_a, col_b, col_c, col_d, col_e = st.columns(5)

pure_stickers = expected_stickers_to_complete(cfg.n_stickers)
pure_packs = pure_stickers / cfg.stickers_per_pack
pure_cost = cfg.album_cost + pure_packs * cfg.pack_cost
r_approx = approximate_cutoff(cfg)
analytic_cutoff_row = expected_cost_cutoff_analytic(int(missing_cutoff), cfg)

exchange_value = exchange_probability(exchange_cfg) * cfg.direct_cost
resale_value = resale_cfg.sale_probability * resale_cfg.resale_price

with col_a:
    st.metric("Umbral teórico r*", f"{r_approx:,.0f}")
with col_b:
    st.metric("Coupon Collector puro", f"{pure_cost:,.0f} Bs")
with col_c:
    st.metric("Sobres esperados puro", f"{pure_packs:,.0f}")
with col_d:
    st.metric("P(match red)", f"{exchange_probability(exchange_cfg):.1%}")
with col_e:
    st.metric("Valor venta efectiva", f"{resale_value:.2f} Bs")

with st.expander("Benchmark analítico y regla intercambio vs venta", expanded=False):
    st.write(pd.DataFrame([analytic_cutoff_row]))
    st.markdown(
        f"""
        **Valor esperado de intercambio por duplicado:**  
        $V_X = q(n,p)c_D = {exchange_value:.4f}$ Bs

        **Valor esperado de venta por duplicado:**  
        $V_V = \alpha v = {resale_value:.4f}$ Bs

        Regla rápida: si $V_X > V_V$, conviene intentar intercambio antes de vender. Si $V_V > V_X$, conviene vender antes.
        """
    )


# ============================================================
# Optimización automática
# ============================================================

st.header("Optimización automática")

with st.expander("Buscar mejor estrategia", expanded=False):
    col_opt_1, col_opt_2, col_opt_3, col_opt_4 = st.columns(4)
    with col_opt_1:
        opt_cutoff_min = st.number_input("r mínimo", 0, cfg.n_stickers, max(0, int(r_approx) - 150), 10)
    with col_opt_2:
        opt_cutoff_max = st.number_input("r máximo", 0, cfg.n_stickers, min(cfg.n_stickers, int(r_approx) + 150), 10)
    with col_opt_3:
        opt_cutoff_step = st.number_input("Paso de r", 1, 100, 25, 1)
    with col_opt_4:
        opt_max_boxes = st.number_input("Máx. cajas iniciales", 0, 15, 4, 1)

    col_opt_5, col_opt_6, col_opt_7 = st.columns(3)
    with col_opt_5:
        opt_network_sizes = st.text_input("Tamaños de red a probar", value="0, 5, 10, 20, 50, 100")
    with col_opt_6:
        opt_n_sims = st.number_input("Simulaciones por candidato", 100, 5000, 800, 100)
    with col_opt_7:
        opt_objective = st.selectbox("Objetivo", ["Costo neto medio", "Riesgo neto P95", "Balance neto medio + riesgo"], index=0)

    st.caption("La optimización incluye Red + reventa cuando la opción de venta está activada.")

    if st.button("Optimizar estrategia", type="secondary"):
        df_opt = optimize_strategy_cached(
            cfg=cfg,
            seed=int(seed) + 424242,
            n_sims=int(opt_n_sims),
            cutoff_min=int(opt_cutoff_min),
            cutoff_max=int(opt_cutoff_max),
            cutoff_step=int(opt_cutoff_step),
            max_initial_boxes=int(opt_max_boxes),
            network_sizes_csv=opt_network_sizes,
            base_match_probability=float(base_match_probability),
            trade_interval_packs=int(trade_interval_packs),
            resale_cfg=resale_cfg,
            objective=opt_objective,
        )
        st.session_state["optimization_results"] = df_opt

    if "optimization_results" in st.session_state:
        df_opt = st.session_state["optimization_results"]
        best_opt = df_opt.iloc[0]
        st.success(
            f"Mejor candidato: {best_opt['family']} | "
            f"r={int(best_opt['missing_cutoff'])}, "
            f"cajas={int(best_opt['initial_boxes'])}, "
            f"red={int(best_opt['network_size'])} | "
            f"costo neto medio={best_opt['net_cost_mean']:,.2f} Bs | "
            f"P95={best_opt['net_cost_p95']:,.2f} Bs"
        )
        st.dataframe(
            df_opt.head(30).style.format({
                "score": "{:,.2f}",
                "net_cost_mean": "{:,.2f}",
                "net_cost_std": "{:,.2f}",
                "net_cost_p05": "{:,.2f}",
                "net_cost_p50": "{:,.2f}",
                "net_cost_p95": "{:,.2f}",
                "gross_cost_mean": "{:,.2f}",
                "resale_revenue_mean": "{:,.2f}",
                "packs_mean": "{:,.0f}",
                "boxes_mean": "{:,.0f}",
                "direct_mean": "{:,.0f}",
                "duplicates_mean": "{:,.0f}",
                "sold_mean": "{:,.0f}",
                "trades_mean": "{:,.0f}",
                "completion_rate": "{:.2%}",
            }),
            use_container_width=True,
        )
        st.download_button("Descargar optimización CSV", data=make_csv_download(df_opt), file_name="paninilab_optimization_resale.csv", mime="text/csv")


# ============================================================
# Ejecución de simulación
# ============================================================

if not selected_modes:
    st.warning("Selecciona al menos una estrategia.")
    st.stop()

run_button = st.button("Ejecutar simulación", type="primary")

if run_button:
    dfs = []
    progress = st.progress(0)
    status = st.empty()

    for idx, mode in enumerate(selected_modes, start=1):
        status.write(f"Ejecutando estrategia: {mode}")
        df_mode = run_monte_carlo_cached(
            mode=mode,
            n_sims=int(n_sims),
            cfg=cfg,
            seed=int(seed) + idx * 1000,
            missing_cutoff=int(missing_cutoff),
            initial_boxes=int(initial_boxes),
            exchange_cfg=exchange_cfg,
            resale_cfg=resale_cfg,
            rarity_model=rarity_model,
            rare_fraction=float(rare_fraction),
            rare_weight=float(rare_weight),
        )
        dfs.append(df_mode)
        progress.progress(idx / len(selected_modes))

    status.write("Simulación completada.")
    df_all = pd.concat(dfs, ignore_index=True)
    summary = summarize_results(df_all)
    st.session_state["df_all"] = df_all
    st.session_state["summary"] = summary


if "df_all" not in st.session_state:
    st.info("Configura los parámetros y ejecuta la simulación.")
    st.stop()


df_all = st.session_state["df_all"]
summary = st.session_state["summary"]


# ============================================================
# Resultados
# ============================================================

st.header("Resultados principales")

best = summary.iloc[0]
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Mejor estrategia", best["strategy"])
with col2:
    st.metric("Costo neto medio", f"{best['net_cost_mean']:,.2f} Bs")
with col3:
    st.metric("Costo bruto medio", f"{best['gross_cost_mean']:,.2f} Bs")
with col4:
    st.metric("Ingreso por venta", f"{best['resale_revenue_mean']:,.2f} Bs")
with col5:
    st.metric("P95 neto", f"{best['net_cost_p95']:,.2f} Bs")

format_dict = {
    "net_cost_mean": "{:,.2f}",
    "net_cost_std": "{:,.2f}",
    "net_cost_min": "{:,.2f}",
    "net_cost_p05": "{:,.2f}",
    "net_cost_p50": "{:,.2f}",
    "net_cost_p95": "{:,.2f}",
    "net_cost_max": "{:,.2f}",
    "gross_cost_mean": "{:,.2f}",
    "resale_revenue_mean": "{:,.2f}",
    "packs_mean": "{:,.0f}",
    "boxes_mean": "{:,.0f}",
    "direct_mean": "{:,.0f}",
    "duplicates_mean": "{:,.0f}",
    "trades_mean": "{:,.0f}",
    "sold_mean": "{:,.0f}",
    "dead_duplicates_mean": "{:,.0f}",
    "recovery_rate": "{:.2%}",
    "completion_rate": "{:.2%}",
}

st.dataframe(summary.style.format(format_dict), use_container_width=True)


# ============================================================
# Visualizaciones
# ============================================================

st.header("Visualizaciones")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Costo neto", "Bruto vs neto", "Distribución", "Riesgo por presupuesto", "Precio sombra"])

with tab1:
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df = summary.sort_values("net_cost_mean", ascending=True)
    ax.barh(plot_df["strategy"], plot_df["net_cost_mean"])
    ax.set_xlabel("Costo neto medio [Bs]")
    ax.set_ylabel("Estrategia")
    ax.set_title("Costo neto esperado por estrategia")
    for i, value in enumerate(plot_df["net_cost_mean"]):
        ax.text(value, i, f" {value:,.0f} Bs", va="center")
    st.pyplot(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df = summary.sort_values("net_cost_mean", ascending=True)
    x = np.arange(len(plot_df))
    width = 0.35
    ax.bar(x - width / 2, plot_df["gross_cost_mean"], width, label="Costo bruto")
    ax.bar(x + width / 2, plot_df["net_cost_mean"], width, label="Costo neto")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["strategy"], rotation=30, ha="right")
    ax.set_ylabel("Bs")
    ax.set_title("Costo bruto vs costo neto")
    ax.legend()
    st.pyplot(fig)

with tab3:
    fig, ax = plt.subplots(figsize=(12, 6))
    for strategy, group in df_all.groupby("strategy"):
        ax.hist(group["net_cost"], bins=40, alpha=0.35, label=strategy, density=True)
    ax.set_title("Distribución Monte Carlo del costo neto")
    ax.set_xlabel("Costo neto [Bs]")
    ax.set_ylabel("Densidad")
    ax.legend()
    st.pyplot(fig)

with tab4:
    max_cost = float(df_all["net_cost"].max())
    min_cost = float(df_all["net_cost"].min())
    default_budgets = np.linspace(min_cost, max_cost, 8)
    budgets = st.text_input("Presupuestos separados por coma [Bs]", value=", ".join(f"{x:.0f}" for x in default_budgets))
    try:
        budget_values = [float(x.strip()) for x in budgets.split(",") if x.strip()]
    except ValueError:
        st.error("Formato inválido de presupuestos.")
        budget_values = []

    if budget_values:
        risk_df = budget_risk_table(df_all, budget_values)
        st.dataframe(
            risk_df.style.format({
                "budget": "{:,.2f}",
                "probability_exceeding_budget": "{:.2%}",
                "probability_completing_within_budget": "{:.2%}",
            }),
            use_container_width=True,
        )

        fig, ax = plt.subplots(figsize=(12, 6))
        for strategy, group in risk_df.groupby("strategy"):
            group = group.sort_values("budget")
            ax.plot(group["budget"], group["probability_completing_within_budget"], marker="o", label=strategy)
        ax.set_title("Probabilidad de completar dentro del presupuesto neto")
        ax.set_xlabel("Presupuesto [Bs]")
        ax.set_ylabel("P(costo neto ≤ presupuesto)")
        ax.set_ylim(0, 1.05)
        ax.legend()
        st.pyplot(fig)

with tab5:
    max_missing_plot = min(cfg.n_stickers, 600)
    rows = []
    for missing in range(1, max_missing_plot + 1):
        rows.append({
            "missing": missing,
            "expected_new_per_pack": exact_pack_expected_new(missing, cfg),
            "marginal_cost_pack": exact_pack_marginal_cost(missing, cfg),
            "direct_cost": cfg.direct_cost,
        })
    shadow_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(shadow_df["missing"], shadow_df["marginal_cost_pack"], label="Costo marginal esperado por sobre")
    ax.axhline(cfg.direct_cost, linestyle="--", label=f"Compra directa: {cfg.direct_cost:.2f} Bs")
    ax.axvline(missing_cutoff, linestyle=":", label=f"Umbral elegido: r={missing_cutoff}")
    ax.set_title("Precio sombra de una figurita nueva")
    ax.set_xlabel("Figuritas faltantes")
    ax.set_ylabel("Costo esperado por sticker nuevo [Bs]")
    ax.set_ylim(0, min(80, shadow_df["marginal_cost_pack"].max()))
    ax.legend()
    st.pyplot(fig)


# ============================================================
# Exportar
# ============================================================

st.header("Exportar")

colx, coly = st.columns(2)
with colx:
    st.download_button("Descargar resumen CSV", data=make_csv_download(summary), file_name="paninilab_summary_resale.csv", mime="text/csv")
with coly:
    st.download_button("Descargar simulaciones CSV", data=make_csv_download(df_all), file_name="paninilab_simulations_resale.csv", mime="text/csv")


# ============================================================
# Conclusiones automáticas
# ============================================================

st.header("Conclusiones")

best_row = summary.iloc[0]
text = f"""
Bajo los parámetros seleccionados, la estrategia con menor costo neto esperado fue **{best_row['strategy']}**, con un costo neto medio estimado de **{best_row['net_cost_mean']:,.2f} Bs**.

El costo bruto medio fue **{best_row['gross_cost_mean']:,.2f} Bs**, mientras que el ingreso medio por venta de repetidas fue **{best_row['resale_revenue_mean']:,.2f} Bs**. La mediana del costo neto fue **{best_row['net_cost_p50']:,.2f} Bs** y el percentil 95 fue **{best_row['net_cost_p95']:,.2f} Bs**.

El número medio redondeado de sobres comprados fue **{best_row['packs_mean']:,.0f}**, con **{best_row['boxes_mean']:,.0f}** cajas, **{best_row['direct_mean']:,.0f}** figuritas adquiridas directamente, **{best_row.get('trades_mean', 0):,.0f}** intercambios y **{best_row.get('sold_mean', 0):,.0f}** repetidas vendidas.

La venta de repetidas no debe interpretarse como dinero garantizado: depende de la tasa efectiva de venta. Si esta tasa es baja, la reventa solo reduce parcialmente el costo. Si la tasa es extremadamente alta, el modelo puede acercarse a costo neto cero o incluso negativo, pero eso representa un mercado secundario muy líquido y probablemente optimista.
"""
st.markdown(text)

st.caption("PaniniLab Bolivia 2026 — modelo experimental para análisis académico y simulación de estrategias de compra.")
st.caption("Elaborado por Jhonny Paul Pinto Phillips.")
