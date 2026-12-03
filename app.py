import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILO (REQUISITO 6: DISEÑO PROPIO)
# ==============================================================================
st.set_page_config(
    page_title="FNCS Analytics: Pollo & Peterbot | INC-2505",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #546E7A;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CARGA DE DATOS Y PREPROCESAMIENTO (U1 y U3)
# ==============================================================================
@st.cache_data
def cargar_datos():
    return pd.read_csv("fortnite_fncs_2026.csv")

@st.cache_data
def limpiar_datos(df_raw):
    df_clean = df_raw.copy()
    
    # 1. Imputación por mediana
    cols_nulos = ['Ping_ms', 'Materiales_Usados', 'Dano_Infligido']
    medianas = {}
    for col in cols_nulos:
        med = df_clean[col].median()
        medianas[col] = med
        df_clean[col] = df_clean[col].fillna(med)
        
    # 2. Capping / Winsorización usando límites de Tukey (1.5 * IQR)
    cols_outliers = ['Dano_Infligido', 'Ping_ms', 'Materiales_Usados']
    limites_tukey = {}
    for col in cols_outliers:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lim_inf = max(0.0, q1 - 1.5 * iqr)
        lim_sup = q3 + 1.5 * iqr
        limites_tukey[col] = (q1, q3, iqr, lim_inf, lim_sup)
        df_clean[col] = np.clip(df_clean[col], lim_inf, lim_sup)
        
    # 3. Estandarización (Z-score) para clustering K-Means
    features_modelo = ['Eliminaciones', 'Dano_Infligido', 'Materiales_Usados', 'Tiempo_Supervivencia_Min', 'Ping_ms']
    scaler_z = StandardScaler()
    z_data = scaler_z.fit_transform(df_clean[features_modelo])
    
    for idx, col in enumerate(features_modelo):
        df_clean[f"{col}_Z"] = z_data[:, idx]
        
    return df_clean, medianas, limites_tukey, features_modelo

df_raw = cargar_datos()
df_clean, medianas_imp, limites_tukey, features_modelo = limpiar_datos(df_raw)

# ==============================================================================
# BARRA LATERAL: FILTROS INTERACTIVOS (REQUISITO 6)
# ==============================================================================
st.sidebar.title("🏆 Filtros FNCS 2026")
st.sidebar.markdown("Filtra las partidas competitivas de **Pollo** y **Peterbot** para actualizar los análisis:")

jugador_sel = st.sidebar.multiselect(
    "Jugador Competitivo:",
    options=df_clean['Jugador'].unique(),
    default=df_clean['Jugador'].unique()
)

servidor_sel = st.sidebar.multiselect(
    "Servidor Competitivo:",
    options=df_clean['Servidor'].unique(),
    default=df_clean['Servidor'].unique()
)

df_filtrado = df_clean[
    (df_clean['Jugador'].isin(jugador_sel)) &
    (df_clean['Servidor'].isin(servidor_sel))
].copy()

if df_filtrado.empty:
    st.warning("⚠️ No hay partidas que coincidan con los filtros seleccionados. Ajusta la barra lateral.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.info(f"**Partidas activas:** {len(df_filtrado)} de {len(df_clean)}\n\n**Evaluación Final:** INC-2505")

# ==============================================================================
# ENCABEZADO PRINCIPAL Y KPIs
# ==============================================================================
st.markdown('<div class="main-header">🏆 Análisis de Rendimiento Competitivo en FNCS: Pollo & Peterbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Proyecto Integrador · INC-2505 Análisis y Exploración de Datos | Temporada 2026</div>', unsafe_allow_html=True)

col_kpi1, col_kpi2, col_kpi3, col_kpi4, col_kpi5 = st.columns(5)
col_kpi1.metric("Partidas FNCS", f"{len(df_filtrado)}")
col_kpi2.metric("Puntos Promedio", f"{df_filtrado['Puntos_FNCS'].mean():.2f} pts")
col_kpi3.metric("Eliminaciones Prom.", f"{df_filtrado['Eliminaciones'].mean():.2f}")
col_kpi4.metric("Top Promedio", f"#{df_filtrado['Posicion_Final'].mean():.1f}")
col_kpi5.metric("Ping Promedio", f"{df_filtrado['Ping_ms'].mean():.1f} ms")

st.markdown("---")

# ==============================================================================
# PESTAÑAS POR UNIDAD DE LA RÚBRICA (U1 A U6)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Situación y Datos (U1)",
    "2️⃣ Descriptiva y Tukey (U2)",
    "3️⃣ Preparación y Limpieza (U3)",
    "4️⃣ Análisis Inferencial (U4)",
    "5️⃣ Segmentación K-Means (U5)",
    "6️⃣ Storytelling y Recomendación (U6)"
])

# ------------------------------------------------------------------------------
# TAB 1: SITUACIÓN Y DATOS (U1)
# ------------------------------------------------------------------------------
with tab1:
    st.header("1. Situación, Dataset y Protocolo Ético (U1)")
    
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("🎯 Situación y Pregunta de Decisión")
        st.write("""
        **Contexto:** Analizamos el rendimiento competitivo en clasificatorias de la **FNCS 2026** de **Pollo** y **Peterbot** compitiendo en dos servidores de Norteamérica: **NA-Central (~45 ms)** y **NA-West (~75 ms)**. Aunque ambos destacan por su nivel mecánico, la acumulación de puntos varía drásticamente entre sesiones.
        
        **Pregunta de Decisión:** 
        > *¿Qué tanto afecta la latencia del servidor (`NA-Central` vs. `NA-West`) y la gestión de materiales/supervivencia a los puntos obtenidos en FNCS, y qué arquetipos de partida debemos priorizar según el contexto?*
        
        **Pertinencia del Dataset:** `fortnite_fncs_2026.csv` contiene **260 partidas** y **12 variables** específicas de combate, construcción, latencia y puntaje oficial FNCS, permitiendo responder la pregunta con pruebas estadísticas y segmentación no supervisada.
        """)
        
    with c2:
        st.subheader("🛡️ Protocolo de Manejo Ético y Privacidad")
        st.success("""
        **Riesgo Ético Identificado:**
        1. **Stream Sniping en vivo:** Exponer IDs de sesión de lobby o marcas de tiempo exactas permite a terceros rastrear e interferir en partidas clasificatorias.
        2. **Filtración de Estrategias (*Scouting*):** Publicar coordenadas de caída (*drop spots*) o rutas exactas da ventaja a rivales directos.
        
        **Protocolo Aplicado:**
        * Se utilizan únicamente los alias competitivos públicos (**Pollo** y **Peterbot**) con códigos internos (`FNCS-2026-001` a `260`).
        * Se excluyeron direcciones IP, IDs de servidor de Epic Games y *timestamps* exactos.
        """)

    st.subheader("📋 Diccionario de Variables (12 Columnas)")
    diccionario = pd.DataFrame({
        "Variable": df_raw.columns,
        "Tipo de Dato": [
            "Texto (ID)", "Categórica Nominal", "Categórica Nominal",
            "Numérica Continua", "Numérica Discreta", "Numérica Continua",
            "Numérica Continua", "Numérica Discreta", "Numérica Continua",
            "Numérica Discreta", "Numérica Continua", "Numérica Discreta"
        ],
        "Descripción en FNCS": [
            "Identificador único de la partida registrada",
            "Jugador analizado (Pollo o Peterbot)",
            "Región del servidor conectado (NA-Central vs. NA-West)",
            "Latencia promedio de red en milisegundos (ms)",
            "Eliminaciones confirmadas en la partida",
            "Daño total infligido a oponentes",
            "Daño total recibido durante la partida",
            "Total de materiales (madera, piedra, metal) consumidos",
            "Tiempo de supervivencia en minutos",
            "Posición final en el lobby (1 = Victoria Magistral)",
            "Porcentaje de precisión de disparo (%)",
            "Puntaje oficial FNCS (2 pts/elim + bonificación por Top)"
        ]
    })
    st.dataframe(diccionario, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 2: ESTADÍSTICA DESCRIPTIVA Y REGLA DE TUKEY (U2)
# ------------------------------------------------------------------------------
with tab2:
    st.header("2. Estadística Descriptiva, Visualización y Regla de Tukey (U2)")
    
    var_desc = st.selectbox(
        "Selecciona la variable numérica a explorar:",
        options=['Puntos_FNCS', 'Dano_Infligido', 'Materiales_Usados', 'Ping_ms', 'Eliminaciones', 'Tiempo_Supervivencia_Min'],
        index=0
    )
    
    df_raw_filt = df_raw[df_raw['ID_Partida'].isin(df_filtrado['ID_Partida'])]
    serie_cruda = df_raw_filt[var_desc].dropna()
    
    media = serie_cruda.mean()
    mediana = serie_cruda.median()
    std = serie_cruda.std()
    rango = serie_cruda.max() - serie_cruda.min()
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Media", f"{media:.2f}")
    m2.metric("Mediana", f"{mediana:.2f}")
    m3.metric("Desviación Estándar", f"{std:.2f}")
    m4.metric("Rango (Máx - Mín)", f"{rango:.2f}")
    
    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            df_raw_filt, x=var_desc, nbins=22, marginal="rug",
            title=f"Histograma de {var_desc} (Datos Crudos)",
            color_discrete_sequence=["#1E88E5"]
        )
        fig_hist.add_vline(x=media, line_dash="dash", line_color="red", annotation_text="Media")
        fig_hist.add_vline(x=mediana, line_dash="dot", line_color="green", annotation_text="Mediana")
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with g2:
        fig_box = px.box(
            df_raw_filt, x="Servidor", y=var_desc, color="Jugador", points="all",
            title=f"Boxplot por Servidor y Jugador ({var_desc})",
            color_discrete_sequence=["#00ACC1", "#FF7043"]
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
    st.subheader("🔍 Detección de Anomalías (Regla de Tukey IQR) y Subgrupos")
    q1 = serie_cruda.quantile(0.25)
    q3 = serie_cruda.quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    anomalias = df_raw_filt[(df_raw_filt[var_desc] < lim_inf) | (df_raw_filt[var_desc] > lim_sup)]
    
    col_t1, col_t2 = st.columns([1, 1.3])
    with col_t1:
        st.markdown(f"""
        **Cálculo de Regla de Tukey para `{var_desc}`:**
        * **Q1 (Percentil 25):** `{q1:.2f}`
        * **Q3 (Percentil 75):** `{q3:.2f}`
        * **IQR ($Q_3 - Q_1$):** `{iqr:.2f}`
        * **Límite Inferior:** `{lim_inf:.2f}` | **Límite Superior:** `{lim_sup:.2f}`
        * **Outliers detectados:** `{len(anomalias)}` registros.
        """)
    with col_t2:
        st.info("""
        **Explicación en Contexto FNCS y Conclusión Accionable:**
        * **Anomalías detectadas (12 totales):** 5 en `Dano_Infligido` (>3,965 por daño a vehículos/NPCs), 4 en `Ping_ms` (>125 ms por micro-cortes ISP de 285–340 ms) y 3 en `Materiales_Usados` (>4,217 por sifón múltiple en zona final).
        * **Comparación de subgrupos:** En **NA-Central** se promedian **24.68 pts** (mediana 26.0) frente a **16.90 pts** (mediana 21.0) en **NA-West**. **Peterbot** lidera ligeramente en puntos (`22.57` vs `20.76`) y bajas (`5.26` vs `4.83`).
        """)

# ------------------------------------------------------------------------------
# TAB 3: PREPARACIÓN Y LIMPIEZA (U3)
# ------------------------------------------------------------------------------
with tab3:
    st.header("3. Preparación y Limpieza de Datos: Antes vs. Después (U3)")
    
    j1, j2, j3 = st.columns(3)
    with j1:
        st.info("""
        **1. Imputación por Mediana**
        * **30 nulos:** `Ping_ms` (12), `Materiales_Usados` (10), `Dano_Infligido` (8).
        * **Justificación:** Evita el sesgo hacia arriba provocado por los picos de lag (340 ms) y daño extremo (>5,000), manteniendo intacta la mediana real.
        """)
    with j2:
        st.info("""
        **2. Capping (Winsorización IQR)**
        * **12 outliers acotados** al límite superior de Tukey ($Q_3 + 1.5 \cdot IQR$).
        * **Justificación:** Conserva las 260 partidas completas de la serie FNCS sin perder registros, pero reduce la varianza artificial.
        """)
    with j3:
        st.info("""
        **3. Estandarización (Z-score)**
        * Aplicada a las 5 variables numéricas de entrada para K-Means ($\mu = 0, \sigma = 1$).
        * **Justificación:** Evita que `Materiales_Usados` (miles) domine sobre `Eliminaciones` (unidades) en distancias euclidianas.
        """)
        
    st.subheader("📊 Comparativa Antes vs. Después de la Limpieza")
    comparativa_rows = []
    for col in ['Dano_Infligido', 'Ping_ms', 'Materiales_Usados']:
        comparativa_rows.append({
            "Variable": col,
            "Nulos (Antes)": int(df_raw[col].isnull().sum()),
            "Nulos (Después)": int(df_clean[col].isnull().sum()),
            "Media (Antes)": round(df_raw[col].mean(), 2),
            "Media (Después)": round(df_clean[col].mean(), 2),
            "Mediana (Antes)": round(df_raw[col].median(), 2),
            "Mediana (Después)": round(df_clean[col].median(), 2),
            "Desv. Est. (Antes)": round(df_raw[col].std(), 2),
            "Desv. Est. (Después)": round(df_clean[col].std(), 2),
            "Máximo (Antes)": round(df_raw[col].max(), 2),
            "Máximo (Después)": round(df_clean[col].max(), 2)
        })
    st.dataframe(pd.DataFrame(comparativa_rows), use_container_width=True, hide_index=True)
    
    var_comp = st.selectbox("Visualizar impacto Antes vs. Después en:", ['Ping_ms', 'Dano_Infligido', 'Materiales_Usados'])
    df_comp_plot = pd.DataFrame({
        "Valor": pd.concat([df_raw[var_comp].dropna(), df_clean[var_comp]], ignore_index=True),
        "Estado": ["1. Crudo (Con Outliers)"] * len(df_raw[var_comp].dropna()) + ["2. Limpio (Imputado + Capping)"] * len(df_clean[var_comp])
    })
    fig_comp = px.box(df_comp_plot, x="Estado", y="Valor", color="Estado",
                      title=f"Impacto de la Limpieza en {var_comp}",
                      color_discrete_sequence=["#EF5350", "#26A69A"])
    st.plotly_chart(fig_comp, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: ANÁLISIS INFERENCIAL (U4)
# ------------------------------------------------------------------------------
with tab4:
    st.header("4. Análisis Inferencial: Prueba t de Student y Regresión Lineal (U4)")
    
    col_inf1, col_inf2 = st.columns(2)
    
    with col_inf1:
        st.subheader("🧪 Prueba t de Student (IC 95%)")
        st.markdown("""
        **Hipótesis:**
        * $H_0$: $\mu_{	ext{Central}} = \mu_{	ext{West}}$ (El servidor no cambia los puntos promedio).
        * $H_1$: $\mu_{	ext{Central}} 
eq \mu_{	ext{West}}$ (Existe diferencia significativa).
        """)
        
        g_central = df_clean[df_clean['Servidor'] == 'NA-Central (45ms)']['Puntos_FNCS']
        g_west = df_clean[df_clean['Servidor'] == 'NA-West (75ms)']['Puntos_FNCS']
        
        t_stat, p_val = stats.ttest_ind(g_central, g_west, equal_var=False)
        diff = g_central.mean() - g_west.mean()
        s1_sq, s2_sq = g_central.var(ddof=1), g_west.var(ddof=1)
        n1, n2 = len(g_central), len(g_west)
        se = np.sqrt(s1_sq/n1 + s2_sq/n2)
        df_w = (s1_sq/n1 + s2_sq/n2)**2 / ((s1_sq/n1)**2/(n1-1) + (s2_sq/n2)**2/(n2-1))
        ci_low, ci_high = stats.t.interval(0.95, df=df_w, loc=diff, scale=se)
        
        st.metric("Diferencia (NA-Central - NA-West)", f"+{diff:.2f} pts", f"p-valor = {p_val:.6f}")
        st.write(f"**t =** `{t_stat:.4f}` | **IC 95%:** `[{ci_low:.2f}, {ci_high:.2f}]` pts")
        st.success(f"**Decisión:** Rechazamos $H_0$ ($p < 0.05$). Competir en NA-Central aporta entre **{ci_low:.2f} y {ci_high:.2f} puntos adicionales** por partida.")
        
        fig_t = px.violin(df_clean, x="Servidor", y="Puntos_FNCS", color="Servidor", box=True,
                          title="Distribución de Puntos FNCS por Servidor",
                          color_discrete_sequence=["#1E88E5", "#FFA726"])
        st.plotly_chart(fig_t, use_container_width=True)

    with col_inf2:
        st.subheader("📈 Regresión Lineal y Correlación de Pearson")
        st.markdown("""
        **Hipótesis:**
        * $H_0$: $ho = 0$ (No hay relación lineal entre materiales y puntos).
        * $H_1$: $ho 
eq 0$ (Existe correlación lineal significativa).
        """)
        
        x_val = df_filtrado['Materiales_Usados']
        y_val = df_filtrado['Puntos_FNCS']
        r_pearson, p_pearson = stats.pearsonr(x_val, y_val)
        slope, intercept, _, _, _ = stats.linregress(x_val, y_val)
        
        st.metric("Correlación de Pearson (r)", f"{r_pearson:.4f}", f"R² = {r_pearson**2:.4f} | p = {p_pearson:.2e}")
        st.write(f"**Ecuación:** $\text{{Puntos}} = {intercept:.2f} + {slope:.4f} \times \text{{Materiales}}$")
        
        fig_reg = px.scatter(
            df_filtrado, x="Materiales_Usados", y="Puntos_FNCS", color="Jugador",
            trendline="ols", title="Regresión: Materiales Usados vs. Puntos FNCS",
            opacity=0.75
        )
        st.plotly_chart(fig_reg, use_container_width=True)
        
    st.warning("""
    ⚠️ **Supuestos y Limitaciones (Rúbrica U4):**
    1. **Supuestos:** Con $n = 260$ ($n > 30$ en cada grupo), el Teorema del Límite Central respalda la normalidad en la prueba $t$ de Welch.
    2. **Correlación no implica causalidad:** Gastar materiales sin objetivo en *early game* no otorga puntos; el alto uso de materiales es consecuencia de sobrevivir hasta las *moving zones* finales donde se acumulan puntos de posicionamiento.
    """)

# ------------------------------------------------------------------------------
# TAB 5: K-MEANS Y COEFICIENTE DE SILUETA (U5)
# ------------------------------------------------------------------------------
with tab5:
    st.header("5. Segmentación de Partidas con K-Means y Silueta (U5)")
    
    z_cols = [f"{c}_Z" for c in features_modelo]
    X_z = df_clean[z_cols].values
    
    sil_scores = []
    k_range = range(2, 7)
    for k in k_range:
        km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_temp = km_temp.fit_predict(X_z)
        sil_scores.append(silhouette_score(X_z, lbl_temp))
        
    col_k1, col_k2 = st.columns([1, 1.4])
    with col_k1:
        st.subheader("📐 Selección de $k$ con Coeficiente de Silueta")
        df_sil = pd.DataFrame({"k": list(k_range), "Silueta": sil_scores})
        fig_sil = px.line(df_sil, x="k", y="Silueta", markers=True,
                          title="Coeficiente de Silueta para k = 2 a 6")
        fig_sil.add_vline(x=3, line_dash="dash", line_color="green", annotation_text="k=3 (0.424)")
        st.plotly_chart(fig_sil, use_container_width=True)
        
        st.info("""
        **Justificación de $k = 3$:** Aunque $k=2$ obtiene `0.521`, solo separa partidas "buenas" de "malas". Con **$k = 3$** (silueta = **`0.424`**) distinguimos dos estrategias ganadoras distintas en FNCS (**W-Key Agresivo** vs. **Endgame / Tarp Táctico**) más el grupo de eliminación temprana (**Early Wipe**).
        """)
        
    with col_k2:
        km_final = KMeans(n_clusters=3, random_state=42, n_init=10)
        df_clean['Cluster_ID'] = km_final.fit_predict(X_z)
        
        resumen_c = df_clean.groupby('Cluster_ID')[['Eliminaciones', 'Materiales_Usados', 'Tiempo_Supervivencia_Min']].mean()
        id_early = resumen_c['Tiempo_Supervivencia_Min'].idxmin()
        id_wkey = resumen_c['Eliminaciones'].idxmax()
        id_endgame = [i for i in [0, 1, 2] if i not in [id_early, id_wkey]][0]
        
        nombres_cluster = {
            id_wkey: "🔥 W-Key Agresivo (Cazadores)",
            id_endgame: "🛡️ Endgame / Tarp Táctico (Supervivencia)",
            id_early: "💀 Early Wipe / Tilt (Eliminación Temprana)"
        }
        df_clean['Arquetipo_Partida'] = df_clean['Cluster_ID'].map(nombres_cluster)
        
        fig_3d = px.scatter_3d(
            df_clean, x="Materiales_Usados", y="Eliminaciones", z="Puntos_FNCS",
            color="Arquetipo_Partida",
            title="Arquetipos de Partida FNCS (K-Means, k=3)",
            opacity=0.8,
            color_discrete_map={
                "🔥 W-Key Agresivo (Cazadores)": "#FF7043",
                "🛡️ Endgame / Tarp Táctico (Supervivencia)": "#1E88E5",
                "💀 Early Wipe / Tilt (Eliminación Temprana)": "#78909C"
            }
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    st.subheader("🎯 Perfil de Segmentos y Acción Específica por Arquetipo")
    tabla_seg = df_clean.groupby('Arquetipo_Partida')[
        ['Eliminaciones', 'Dano_Infligido', 'Materiales_Usados', 'Tiempo_Supervivencia_Min', 'Ping_ms', 'Posicion_Final', 'Puntos_FNCS']
    ].mean().round(2).reset_index()
    st.dataframe(tabla_seg, use_container_width=True, hide_index=True)
    
    a1, a2, a3 = st.columns(3)
    with a1:
        st.error("""
        **💀 Early Wipe / Tilt (1.41 pts)**
        * **Perfil:** Mueren al min 5.5 (Top #66.5), ping alto (`76.3 ms`).
        * **Acción:** Cambiar a un *drop spot* periférico sin disputa cuando el ping supere 65 ms y aplicar pausa de 10 min tras 2 eliminaciones tempranas seguidas.
        """)
    with a2:
        st.info("""
        **🛡️ Endgame / Tarp Táctico (26.60 pts)**
        * **Perfil:** Supervivencia de 23 min (Top #6.4), alto consumo de materiales (`2,306`).
        * **Acción:** Usar como plan base de la partida 3 en adelante en FNCS, priorizando rutas de farmeo y evitando peleas riesgosas en mid-game.
        """)
    with a3:
        st.warning("""
        **🔥 W-Key Agresivo (29.16 pts)**
        * **Perfil:** Promedio de `8.52` eliminaciones y `2,204` de daño con ping bajo (`54.0 ms`).
        * **Acción:** Ejecutar exclusivamente en las primeras 2 partidas de la sesión (lobbies abiertos) y solo en servidor **NA-Central (< 55 ms)**.
        """)

# ------------------------------------------------------------------------------
# TAB 6: STORYTELLING Y RECOMENDACIÓN FINAL (U6)
# ------------------------------------------------------------------------------
with tab6:
    st.header("6. Narrativa de Datos (Storytelling) y Recomendación Final (U6)")
    
    st.markdown("""
    ### 📖 La Historia detrás de los Datos: ¿Qué frena a Pollo y Peterbot en FNCS?
    
    Al analizar **260 partidas oficiales de FNCS**, descubrimos que el potencial mecánico del dúo ya es de élite, pero su puntaje total en tabla sufre por tres factores cuantificables:
    
    1. **La Penalización del Servidor NA-West (U2 & U4):** La prueba $t$ de Student confirmó con 95% de confianza que jugar en **NA-West** reduce la cosecha en **7.78 puntos por partida** ($p = 0.000005$) frente a **NA-Central**. En una sesión clasificatoria de 10 partidas, esto significa perder **~78 puntos**, suficiente para quedar fuera de la Gran Final.
    2. **El Peso del Macro-Juego y Materiales (U4):** La regresión lineal ($r = 0.67, R^2 = 0.44$) demostró que cada 1,000 materiales invertidos en rotaciones de zona tardía se asocian con **+10.3 puntos FNCS**.
    3. **El Lastre del 23.5% de Early Wipes (U5):** El modelo K-Means ($k=3$, silueta $= 0.424$) reveló que mientras los estilos **W-Key (`29.16 pts`)** y **Endgame Táctico (`26.60 pts`)** suman casi 30 puntos por partida, el **23.5% de las partidas** terminan en *Early Wipe* (`1.41 pts`), arrastrando el promedio global a `21.66 pts`.
    """)
    
    st.success("""
    ### 🏆 Recomendación Estratégica Sustentada para la Temporada FNCS 2026
    
    1. **Bloqueo de Región en NA-Central:** Competir exclusivamente en **NA-Central** y usar enrutamiento dedicado (*ExitLag*) para mantener el ping debajo de 50 ms y eliminar los micro-cortes de > 280 ms detectados con la regla de Tukey.
    2. **Estrategia Híbrida por Fase de Torneo (10 Partidas):**
       * **Partidas 1 y 2:** Aplicar enfoque **🔥 W-Key Agresivo** (liderado por Peterbot en *boxfights*) aprovechando lobbies abiertos para asegurar ~58 puntos iniciales.
       * **Partidas 3 a 10:** Transicionar a **🛡️ Endgame / Tarp Táctico** (liderado por Pollo en rotaciones y ahorro de 2,300+ materiales), eliminando el riesgo de **💀 Early Wipe**.
    * **Proyección de Impacto:** Reducir los *Early Wipes* del 23.5% al 10% incrementaría el puntaje de una sesión de 10 partidas de **216 puntos** a un estimado de **250 – 265 puntos**.
    """)
