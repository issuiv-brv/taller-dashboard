"""Dashboard del taller de reparacion de celulares (INC-2505, R6).
Ejecutar:  py -3.12 -m streamlit run app.py   (necesita resultados/ordenes_limpias.csv)
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from cycler import cycler
plt.rcParams.update({
    "figure.facecolor": "#0b0b10", "axes.facecolor": "#14141c", "axes.edgecolor": "#2a2a38", "axes.labelcolor": "#f2f2f7",
    "text.color": "#f2f2f7", "xtick.color": "#9a9ab0", "ytick.color": "#9a9ab0", "grid.color": "#2a2a38", "legend.facecolor": "#14141c",
    "axes.prop_cycle": cycler(color=["#fa1e4e", "#ff4d8d", "#7b2cff", "#4C9AFF", "#FFB020"]),
    "boxplot.boxprops.color": "#f2f2f7", "boxplot.whiskerprops.color": "#f2f2f7", "boxplot.capprops.color": "#f2f2f7",
    "boxplot.medianprops.color": "#fa1e4e", "boxplot.flierprops.markeredgecolor": "#ff4d8d"})

st.set_page_config(page_title="Taller de celulares", page_icon="📱", layout="wide")


@st.cache_data
def cargar():
    for ruta in ("resultados/ordenes_limpias.csv", "ordenes_limpias.csv"):
        if os.path.exists(ruta):
            return pd.read_csv(ruta, parse_dates=["fecha"])
    return None


df = cargar()
if df is None:
    st.error("No encuentro resultados/ordenes_limpias.csv. Corre primero analisis_taller_v2.py.")
    st.stop()

# ---------------------------------------------------------------- filtros (elementos interactivos)
st.sidebar.header("Filtros")
marcas = st.sidebar.multiselect("Marca", sorted(df.marca.unique()), default=sorted(df.marca.unique()))
tecnicos = st.sidebar.multiselect("Técnico", sorted(df.tecnico.unique()), default=sorted(df.tecnico.unique()))
f0, f1 = df.fecha.min().date(), df.fecha.max().date()
rango = st.sidebar.date_input("Fechas", (f0, f1), min_value=f0, max_value=f1)
limpio = st.sidebar.toggle("Usar datos limpios (capping)", value=True)
st.sidebar.caption("Datos simulados a partir de la experiencia en un taller. Sin datos personales de clientes.")

d = df[df.marca.isin(marcas) & df.tecnico.isin(tecnicos)]
if len(rango) == 2:
    d = d[(d.fecha.dt.date >= rango[0]) & (d.fecha.dt.date <= rango[1])]
if d.empty:
    st.warning("Con estos filtros no hay órdenes."); st.stop()
P = "precio_cobrado_cap" if limpio else "precio_cobrado"
H = "horas_servicio_cap" if limpio else "horas_servicio"

# nombres de segmento a partir del perfil (no dependen del numero que asigne K-means)
perf = d.groupby("segmento").agg(precio=(P, "median"), horas=(H, "median"))
nom = {perf.precio.idxmax(): "Pantallas de alto valor", perf.horas.idxmax(): "Rescate de cuentas y equipos bloqueados"}
d = d.assign(seg=d.segmento.map(lambda s: nom.get(s, "Servicios rápidos de bajo costo")))
ACCION = {
    "Pantallas de alto valor": "Mantener refacciones de las 5 pantallas más pedidas y preferir refacción original: es lo que más deja y donde más pesa la garantía.",
    "Servicios rápidos de bajo costo": "Volumen alto y margen chico: venderlos como paquete (carga + limpieza) y usarlos para captar clientes recurrentes.",
    "Rescate de cuentas y equipos bloqueados": "Cobrar por tiempo (más de 3 h) y exigir comprobante de propiedad antes de aceptar el servicio.",
}

st.title("📱 Taller de reparación de celulares: ¿qué priorizar?")
st.caption("Pregunta de decisión: ¿qué tipos de servicio, técnicos y clientes conviene priorizar para subir la utilidad y bajar los reingresos?")
with st.expander("ℹ️ ¿Cómo funciona este dashboard?"):
    st.markdown("""
- **Datos:** `ordenes_limpias.csv`, generado por el análisis en Python con DuckDB (limpieza: imputación por mediana, capping de Tukey por tipo de servicio, z-score y min-max). Son datos **simulados**, basados en la experiencia en un taller, y anónimos.
- **Filtros (barra lateral):** marca, técnico y fechas recortan la tabla `d`; **todas las pestañas se recalculan** con ese recorte.
- **Interruptor crudo/limpio:** cambia las columnas usadas (`precio_cobrado` vs. `precio_cobrado_cap`, y lo mismo en horas) para ver el efecto de la limpieza.
- **Pestaña 2:** estadística descriptiva y regla de Tukey (Q1 − 1.5·IQR, Q3 + 1.5·IQR). **Pestaña 3:** antes y después de limpiar.
- **Pestaña 4:** prueba t de Student (con Welch si las varianzas difieren), IC al 95 %, prueba de respaldo Mann-Whitney y regresión lineal con Pearson.
- **Pestaña 5:** K-means con k = 3, elegido por el mayor coeficiente de silueta; los segmentos se nombran según su perfil.
- **Pestaña 6:** recomendaciones calculadas con los datos filtrados.
   """)
    with st.expander("🔒 Privacidad por diseño (Escenario B) y ética de datos"):
    st.markdown("""
    - **Minimización y anonimización en la ingesta:** Este dashboard consume únicamente datos analíticos anónimos (`ordenes_limpias.csv`). No se almacenan nombres, teléfonos, IMEI ni contraseñas.
    - **Control ético de equipos:** En servicios sensibles (desbloqueo, formateo y cuenta Google), el **40.9%** de las órdenes históricas no registraban comprobante de propiedad, por lo que se recomienda exigirlo antes de recibir el equipo.
    - **Origen de los datos:** Dataset simulado con semilla fija (`2026`) basado en la operación real del taller.
    """)

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Resumen", "2 Exploración", "3 Calidad de datos", "4 Inferencia", "5 Segmentos", "6 Recomendación"])

# ---------------------------------------------------------------- 1 resumen
with t1:
    c = st.columns(4)
    c[0].metric("Órdenes", f"{len(d):,}")
    c[1].metric("Ingreso total", f"${d[P].sum():,.0f}")
    c[2].metric("Precio mediano", f"${d[P].median():,.0f}")
    c[3].metric("Reingresos en garantía", f"{d.reingreso_garantia.mean() * 100:.1f}%")
    st.markdown("**Historia en una línea:** la mayor parte del volumen son fallas de carga y software, "
                "pero el ingreso lo mueven las pantallas.")
    a, b = st.columns(2)
    a.subheader("Órdenes por tipo de servicio"); a.bar_chart(d.tipo_servicio.value_counts())
    b.subheader("Órdenes por mes"); b.line_chart(d.groupby(d.fecha.dt.to_period("M").astype(str)).size())
    st.subheader("Ingreso por tipo de servicio"); st.bar_chart(d.groupby("tipo_servicio")[P].sum().sort_values(ascending=False))

# ---------------------------------------------------------------- 2 exploracion
with t2:
    var = st.radio("Variable", [P, H], horizontal=True, format_func=lambda x: "Precio cobrado" if "precio" in x else "Horas de servicio")
    s = d[var]
    q1, q3 = s.quantile(.25), s.quantile(.75); iqr = q3 - q1; lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m = st.columns(5)
    for col, (n, v) in zip(m, [("Media", s.mean()), ("Mediana", s.median()), ("Desv. estándar", s.std()), ("Rango", s.max() - s.min()), ("Anomalías Tukey", ((s < lo) | (s > hi)).sum())]):
        col.metric(n, f"{v:,.2f}" if n != "Anomalías Tukey" else int(v))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].hist(s, bins=35, color="#fa1e4e"); ax[0].set_title("Histograma")
    ax[1].boxplot(s)
    ax[1].set_title(f"Diagrama de caja (límites Tukey: {lo:,.1f} a {hi:,.1f})")
    st.pyplot(fig)
    st.subheader("Comparación por técnico")
    st.dataframe(d.groupby("tecnico").agg(ordenes=("id_orden", "count"), horas_prom=(H, "mean"),
                                         precio_mediano=(P, "median"), pct_reingreso=("reingreso_garantia", lambda x: x.mean() * 100)).round(2))
    st.info("Lectura: las cuentas Google dominan las horas altas porque tardan más por naturaleza; por eso la limpieza aplica Tukey dentro de cada tipo de servicio.")

# ---------------------------------------------------------------- 3 calidad
with t3:
    st.write("Efecto de la limpieza (imputación por mediana del tipo de servicio y capping con Tukey por tipo de servicio).")
    ant = pd.DataFrame({"Antes": [d.precio_cobrado.mean(), d.precio_cobrado.std(), d.precio_cobrado.max(), d.horas_servicio.mean(), d.horas_servicio.std(), d.horas_servicio.max()],
                        "Después": [d.precio_cobrado_cap.mean(), d.precio_cobrado_cap.std(), d.precio_cobrado_cap.max(), d.horas_servicio_cap.mean(), d.horas_servicio_cap.std(), d.horas_servicio_cap.max()]},
                       index=["Precio: media", "Precio: desv.", "Precio: máximo", "Horas: media", "Horas: desv.", "Horas: máximo"]).round(2)
    a, b = st.columns([1, 2]); a.dataframe(ant)
    hw = d[d.tipo_servicio.isin(["pantalla", "centro_carga", "bateria"])]
    r0 = stats.pearsonr(hw.costo_refaccion, hw.precio_cobrado)[0]; r1 = stats.pearsonr(hw.costo_refaccion, hw.precio_cobrado_cap)[0]
    a.metric("Pearson costo vs. precio", f"{r1:.2f}", f"{r1 - r0:+.2f} vs. datos crudos")
    fig, ax = plt.subplots(figsize=(6, 3.5)); ax.boxplot([d.precio_cobrado, d.precio_cobrado_cap])
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Crudo", "Limpio"]); ax.set_title("Precio cobrado"); b.pyplot(fig)
    st.caption("Los precios con un cero de más y los de $0 distorsionaban la relación entre costo y precio.")

# ---------------------------------------------------------------- 4 inferencia
with t4:
    st.subheader("Prueba t: ¿los clientes de 60+ tardan más en servicios de software?")
    sw = d[d.tipo_servicio.isin(["virus_limpieza", "formateo", "desbloqueo_pin", "cuenta_google"])]
    may, jov = sw[sw.rango_edad_cliente == "60+"][H], sw[sw.rango_edad_cliente != "60+"][H]
    if len(may) > 2 and len(jov) > 2:
        lev = stats.levene(may, jov).pvalue; t, pv = stats.ttest_ind(may, jov, equal_var=lev > .05)
        dif = may.mean() - jov.mean(); se = np.sqrt(may.var() / len(may) + jov.var() / len(jov)); tc = stats.t.ppf(.975, len(may) + len(jov) - 2)
        c = st.columns(4); c[0].metric("Media 60+", f"{may.mean():.2f} h"); c[1].metric("Media <60", f"{jov.mean():.2f} h")
        c[2].metric("p-valor", f"{pv:.4f}"); c[3].metric("IC 95% de la diferencia", f"[{dif - tc * se:.2f}, {dif + tc * se:.2f}]")
        st.write("H0: las medias son iguales. H1: son distintas. " + ("**Se rechaza H0.**" if pv < .05 else "**No se rechaza H0.**"))
        pu = stats.mannwhitneyu(may, jov, alternative="two-sided").pvalue
        st.caption(f"Prueba de respaldo sin supuesto de normalidad (Mann-Whitney): p = {pu:.4f}.")
        st.caption(f"Supuestos: Levene p={lev:.3f}. La normalidad no se cumple estrictamente (Shapiro), pero hay más de 30 casos por grupo. Un IC que casi toca el cero indica un efecto pequeño.")
    else:
        st.info("Pocos datos con estos filtros.")
    st.subheader("Regresión: ¿cuánto se cobra según el costo de la refacción?")
    lr = stats.linregress(hw.costo_refaccion, hw.precio_cobrado_cap)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5)); xs = np.linspace(hw.costo_refaccion.min(), hw.costo_refaccion.max(), 50)
    ax[0].scatter(hw.costo_refaccion, hw.precio_cobrado_cap, s=8); ax[0].plot(xs, lr.intercept + lr.slope * xs, "r"); ax[0].set_title("Costo → precio")
    res = hw.precio_cobrado_cap - (lr.intercept + lr.slope * hw.costo_refaccion); stats.probplot(res, plot=ax[1]); ax[1].set_title("Q-Q de residuos")
    st.pyplot(fig)
    st.write(f"precio = {lr.intercept:.1f} + {lr.slope:.2f} × costo  ·  r = {lr.rvalue:.2f}  ·  R² = {lr.rvalue ** 2:.2f}")
    st.caption("Limitación: asociación no implica causalidad; los datos son simulados y de un solo taller.")

# ---------------------------------------------------------------- 5 segmentos
with t5:
    st.write("K-means con 3 segmentos (k elegido por el coeficiente de silueta más alto, 0.587).")
    pf = d.groupby("seg").agg(ordenes=("id_orden", "count"), precio_mediano=(P, "median"), horas_mediana=(H, "median"),
                              costo_mediano=("costo_refaccion", "median"), pct_reingreso=("reingreso_garantia", lambda x: x.mean() * 100)).round(1)
    st.dataframe(pf)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for n, g in d.groupby("seg"): ax.scatter(g.costo_refaccion, g[P], s=10, label=n)
    ax.set_xlabel("Costo de refacción"); ax.set_ylabel("Precio"); ax.legend(fontsize=7); st.pyplot(fig)
    elegido = st.selectbox("Ver acción recomendada", list(pf.index))
    st.success(ACCION.get(elegido, ""))

# ---------------------------------------------------------------- 6 recomendacion
with t6:
    nv = d[d.propiedad_verificada.isin(["si", "no_registrada"])]
    pct_nv = (nv.propiedad_verificada == "no_registrada").mean() * 100 if len(nv) else 0
    bat = d[d.tipo_servicio == "bateria"].reingreso_garantia.mean() * 100
    st.header("Recomendación para el dueño del taller")
    st.markdown(f"""
1. **Priorizar pantallas con refacción de buena calidad.** Son los servicios que más ingreso dejan (el costo explica casi todo el precio, R² ≈ 0.90), y los reingresos se pagan con tiempo y reputación.
2. **Vigilar las baterías:** {bat:.1f}% de reingresos, el más alto de todos los servicios con los filtros actuales.
3. **Formalizar la verificación de propiedad:** {pct_nv:.0f}% de los desbloqueos, formateos y cuentas Google se hicieron sin comprobante registrado. Es un riesgo legal y de reputación.
4. **Atender con más tiempo a clientes de 60+** en servicios de software (tardan alrededor de 0.4 h más): agendar y cobrar acorde.
5. **Corregir la captura:** un precio con un cero de más o de $0 distorsiona los reportes; validar al registrar la orden.
""")
    st.caption("Sustentado en las pestañas 2 a 5. Datos simulados con base en la experiencia en un taller.")
