import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import math

# ==========================================
# LÓGICA: TEORÍA DE COLAS M/M/1
# ==========================================

def calcular_metricas_mm1(lam, mu, umbral_minutos, n_llamadas_prob):
    """Calcula las métricas teóricas exactas de un sistema M/M/1."""
    if lam >= mu:
        return {"estable": False}
    
    rho = lam / mu
    p0 = 1 - rho
    l = rho / (1 - rho)
    lq = (rho ** 2) / (1 - rho)
    w = l / lam
    wq = lq / lam
    
    # Probabilidad de n o más llamadas en el sistema
    prob_n_o_mas = rho ** n_llamadas_prob
    
    # Probabilidad de esperar más del umbral (convertido a horas)
    t_horas = umbral_minutos / 60.0
    prob_espera_umbral = rho * math.exp(-(mu - lam) * t_horas)
    
    # Distribución de probabilidades de estados (Pn)
    estados = list(range(max(15, n_llamadas_prob + 5)))
    pn = [p0 * (rho ** n) for n in estados]
    
    return {
        "estable": True,
        "rho": rho,
        "p0": p0,
        "l": l,
        "lq": lq,
        "w_min": w * 60,
        "wq_min": wq * 60,
        "prob_n_o_mas": prob_n_o_mas,
        "prob_espera_umbral": prob_espera_umbral,
        "estados": estados,
        "pn": pn
    }

# ==========================================
# LÓGICA: SIMULACIÓN MONTE CARLO / EVENTOS
# ==========================================

def simular_mm1(lam, mu, n_clientes=1000, semilla=42):
    """Simulación de eventos discretos para validar la teoría."""
    np.random.seed(semilla)
    
    # Generar tiempos entre llegadas y de servicio (en horas, convertidos a minutos)
    t_llegadas = np.random.exponential(1/lam, n_clientes) * 60
    t_servicio = np.random.exponential(1/mu, n_clientes) * 60
    
    llegada = np.zeros(n_clientes)
    inicio_servicio = np.zeros(n_clientes)
    fin_servicio = np.zeros(n_clientes)
    espera_cola = np.zeros(n_clientes)
    tiempo_sistema = np.zeros(n_clientes)
    
    for i in range(n_clientes):
        if i == 0:
            llegada[i] = t_llegadas[i]
            inicio_servicio[i] = llegada[i]
        else:
            llegada[i] = llegada[i-1] + t_llegadas[i]
            inicio_servicio[i] = max(llegada[i], fin_servicio[i-1])
            
        espera_cola[i] = inicio_servicio[i] - llegada[i]
        fin_servicio[i] = inicio_servicio[i] + t_servicio[i]
        tiempo_sistema[i] = fin_servicio[i] - llegada[i]
        
    return {
        "wq_sim": np.mean(espera_cola),
        "w_sim": np.mean(tiempo_sistema),
        "esperas": espera_cola,
        "tiempos_sistema": tiempo_sistema
    }

# ==========================================
# INTERFAZ DE USUARIO (STREAMLIT)
# ==========================================

st.set_page_config(page_title="Emergencias Médicas M/M/1", layout="wide")

st.title("🚑 Centro de Atención de Emergencias Médicas")
st.markdown("Análisis de capacidad y tiempos de respuesta mediante modelado de colas M/M/1 y simulación.")

# --- BARRA LATERAL: ENTRADA DE PARÁMETROS ---
st.sidebar.header("Parámetros del Sistema")
lam_input = st.sidebar.number_input("Tasa de Llegada (llamadas/hora)", min_value=1.0, value=18.0, step=1.0)
mu_input = st.sidebar.number_input("Tasa de Servicio (llamadas/hora)", min_value=1.0, value=24.0, step=1.0)
umbral_input = st.sidebar.number_input("Umbral Crítico de Espera (minutos)", min_value=1.0, value=8.0, step=1.0)
n_llamadas_input = st.sidebar.number_input("N° mínimo de llamadas para Probabilidad", min_value=1, value=4, step=1)

# --- EJECUCIÓN DEL MODELO TEÓRICO ---
metricas = calcular_metricas_mm1(lam_input, mu_input, umbral_input, n_llamadas_input)

if not metricas["estable"]:
    st.error("🚨 **SISTEMA INESTABLE:** La tasa de llegada es mayor o igual a la tasa de servicio. Las colas tenderán al infinito y el sistema colapsará. Aumente la capacidad de servicio (tasa de servicio).")
else:
    # --- 1. MÉTRICAS PRINCIPALES ---
    st.header("📋 1. Métricas Teóricas del Sistema M/M/1")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Utilización del Sistema (ρ)", f"{metricas['rho']*100:.1f} %")
    col2.metric("Llamadas en el Sistema (L)", f"{metricas['l']:.2f}")
    col3.metric("Llamadas en Cola (Lq)", f"{metricas['lq']:.2f}")
    col4.metric("Probabilidad de Vacío (P0)", f"{metricas['p0']*100:.1f} %")
    
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Tiempo Total Promedio (W)", f"{metricas['w_min']:.2f} min")
    col6.metric("Espera Promedio en Cola (Wq)", f"{metricas['wq_min']:.2f} min")
    col7.metric(f"Prob. {n_llamadas_input} o más llamadas", f"{metricas['prob_n_o_mas']*100:.1f} %")
    col8.metric(f"Prob. esperar > {umbral_input} min", f"{metricas['prob_espera_umbral']*100:.1f} %", delta_color="inverse")

    # --- 2. VISUALIZACIONES ---
    st.header("📊 2. Análisis Visual")
    tab1, tab2, tab3 = st.tabs(["Indicadores de Desempeño", "Probabilidad de Estados (Pn)", "Comparación Simulación"])
    
    with tab1:
        # Gráfico de barras de L, Lq, W, Wq
        df_indicadores = pd.DataFrame({
            "Métrica": ["L (Llamadas)", "Lq (Llamadas)", "W (Minutos)", "Wq (Minutos)"],
            "Valor": [metricas['l'], metricas['lq'], metricas['w_min'], metricas['wq_min']],
            "Categoría": ["Cantidad", "Cantidad", "Tiempo", "Tiempo"]
        })
        fig1 = px.bar(df_indicadores, x="Métrica", y="Valor", color="Categoría", text_auto='.2f', 
                      title="Resumen de Longitudes y Tiempos Esperados")
        st.plotly_chart(fig1, use_container_width=True)
        
    with tab2:
        # Curva de probabilidad de estados (Pn)
        df_pn = pd.DataFrame({"Estado (n)": metricas['estados'], "Probabilidad (Pn)": metricas['pn']})
        fig2 = px.line(df_pn, x="Estado (n)", y="Probabilidad (Pn)", markers=True,
                       title="Probabilidad de tener exactamente 'n' llamadas en el sistema")
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        # Mini Simulación
        st.write("Ejecutando simulación de 5000 llamadas para validar el modelo analítico...")
        sim_data = simular_mm1(lam_input, mu_input, n_clientes=5000)
        
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Wq Teórico vs Simulado", f"{metricas['wq_min']:.2f} min", f"Sim: {sim_data['wq_sim']:.2f} min", delta_color="off")
        col_s2.metric("W Teórico vs Simulado", f"{metricas['w_min']:.2f} min", f"Sim: {sim_data['w_sim']:.2f} min", delta_color="off")
        
        fig3 = px.histogram(sim_data['esperas'], nbins=50, title="Distribución de Tiempos de Espera en Cola (Simulados)",
                            labels={"value": "Minutos de Espera"}, color_discrete_sequence=['indianred'])
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    # --- 3. INTERPRETACIÓN AUTOMÁTICA ---
    st.header("🧠 3. Conclusión e Interpretación Técnica")
    
    # Evaluar riesgo según el umbral
    if metricas['prob_espera_umbral'] > 0.15:
        estado_riesgo = "ALTO RIESGO"
        recomendacion = "Es imperativo aumentar la capacidad instalada (ej. incorporar un segundo operador telefónico para pasar a un modelo M/M/c) o implementar un sistema de triaje para priorizar emergencias graves."
    else:
        estado_riesgo = "ACEPTABLE"
        recomendacion = "El sistema opera dentro de márgenes de seguridad razonables para el umbral establecido. Se sugiere mantener el monitoreo continuo de la tasa de llegadas durante horas pico."

    texto_conclusión = (
        f"El sistema presenta una utilización operativa del **{metricas['rho']*100:.1f}%**. "
        f"Un paciente que llama por una emergencia espera en promedio **{metricas['wq_min']:.2f} minutos** "
        f"antes de ser atendido. Existe un **{metricas['prob_espera_umbral']*100:.1f}% de probabilidad** "
        f"de que una llamada espere más del tiempo crítico de {umbral_input} minutos.\n\n"
        f"**Diagnóstico Operativo:** El sistema se encuentra en un estado de **{estado_riesgo}**. {recomendacion}"
    )
    
    st.info(texto_conclusión)