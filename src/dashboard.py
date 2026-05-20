"""
Dashboard interactivo para predicción de abandono de carrito
Permite hacer predicciones individuales y analizar cohorts
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# Configuración de la página
st.set_page_config(
    page_title="Cart Abandonment Predictor",
    page_icon="🛒",
    layout="wide"
)

# Cargar modelos y encoders
@st.cache_resource
def cargar_modelos():
    try:
        modelo = joblib.load('../models/best_model.pkl')
        features = joblib.load('../models/features.pkl')
        le_dispositivo = joblib.load('../models/le_dispositivo.pkl')
        le_categoria = joblib.load('../models/le_categoria.pkl')
        return modelo, features, le_dispositivo, le_categoria
    except:
        return None, None, None, None

@st.cache_data
def cargar_datos():
    try:
        df = pd.read_csv('../data/cart_sessions.csv')
        return df
    except:
        return None

# Función de predicción
def predecir_abandono(modelo, features, le_dispositivo, le_categoria, datos):
    """
    Realiza predicción de abandono para una sesión
    """
    # Codificar variables categóricas
    dispositivo_encoded = le_dispositivo.transform([datos['dispositivo']])[0]
    categoria_encoded = le_categoria.transform([datos['categoria']])[0]

    # Crear vector de features
    X = pd.DataFrame([{
        'dispositivo_encoded': dispositivo_encoded,
        'hora': datos['hora'],
        'dia_semana': datos['dia_semana'],
        'usuario_nuevo': datos['usuario_nuevo'],
        'paginas_vistas': datos['paginas_vistas'],
        'tiempo_sitio_min': datos['tiempo_sitio_min'],
        'items_carrito': datos['items_carrito'],
        'precio_total': datos['precio_total'],
        'tiempo_checkout_min': datos['tiempo_checkout_min'],
        'categoria_encoded': categoria_encoded,
        'tiene_cupon': datos['tiene_cupon'],
        'metodo_pago_guardado': datos['metodo_pago_guardado'],
        'direccion_guardada': datos['direccion_guardada'],
        'visitas_producto': datos['visitas_producto'],
        'stock_disponible': datos['stock_disponible'],
        'costo_envio': datos['costo_envio']
    }])

    # Predicción
    probabilidad = modelo.predict_proba(X)[0][1]
    prediccion = 1 if probabilidad >= 0.5 else 0

    return prediccion, probabilidad

# Main
def main():
    st.title("🛒 Sistema de Predicción de Abandono de Carrito")
    st.markdown("---")

    # Cargar modelos
    modelo, features, le_dispositivo, le_categoria = cargar_modelos()
    df = cargar_datos()

    if modelo is None:
        st.error("⚠️ No se encontraron modelos entrenados. Por favor ejecuta train_models.py primero.")
        return

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔮 Predicción Individual", "📈 Análisis de Cohorts", "💰 Impacto de Negocio"])

    # TAB 1: DASHBOARD
    with tab1:
        st.header("Visión General del Sistema")

        if df is not None:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Sesiones", f"{len(df):,}")

            with col2:
                tasa_abandono = df['abandono'].mean() * 100
                st.metric("Tasa de Abandono", f"{tasa_abandono:.1f}%")

            with col3:
                ticket_promedio = df['precio_total'].mean()
                st.metric("Ticket Promedio", f"${ticket_promedio:.2f}")

            with col4:
                items_promedio = df['items_carrito'].mean()
                st.metric("Items Promedio", f"{items_promedio:.1f}")

            st.markdown("---")

            # Gráficos
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Abandono por Dispositivo")
                abandono_dispositivo = df.groupby('dispositivo')['abandono'].mean() * 100
                fig = px.bar(x=abandono_dispositivo.index, y=abandono_dispositivo.values,
                           labels={'x': 'Dispositivo', 'y': 'Tasa de Abandono (%)'},
                           color=abandono_dispositivo.values,
                           color_continuous_scale='Reds')
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Abandono por Categoría")
                abandono_categoria = df.groupby('categoria')['abandono'].mean() * 100
                fig = px.bar(x=abandono_categoria.index, y=abandono_categoria.values,
                           labels={'x': 'Categoría', 'y': 'Tasa de Abandono (%)'},
                           color=abandono_categoria.values,
                           color_continuous_scale='Oranges')
                st.plotly_chart(fig, use_container_width=True)

            # Distribución de precios
            st.subheader("Distribución de Precio Total vs Abandono")
            fig = px.box(df, x='abandono', y='precio_total',
                        labels={'abandono': 'Abandono (0=No, 1=Sí)', 'precio_total': 'Precio Total ($)'},
                        color='abandono')
            st.plotly_chart(fig, use_container_width=True)

    # TAB 2: PREDICCIÓN INDIVIDUAL
    with tab2:
        st.header("Predicción de Abandono para una Sesión")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Datos de la Sesión")

            dispositivo = st.selectbox("Dispositivo", ['mobile', 'desktop', 'tablet'])
            hora = st.slider("Hora del día", 0, 23, 14)
            dia_semana = st.slider("Día de la semana (1=Lun, 7=Dom)", 1, 7, 3)
            usuario_nuevo = st.checkbox("Usuario nuevo", value=False)

            st.markdown("---")

            paginas_vistas = st.number_input("Páginas vistas", 1, 50, 8)
            tiempo_sitio_min = st.number_input("Tiempo en sitio (min)", 1.0, 60.0, 12.0)
            items_carrito = st.number_input("Items en carrito", 1, 10, 2)
            precio_total = st.number_input("Precio total ($)", 10.0, 1000.0, 85.0)

        with col2:
            st.subheader("Datos del Checkout")

            tiempo_checkout_min = st.number_input("Tiempo en checkout (min)", 0.5, 30.0, 3.0)
            categoria = st.selectbox("Categoría principal", ['electronics', 'fashion', 'home', 'sports', 'books'])
            tiene_cupon = st.checkbox("Tiene cupón de descuento")
            metodo_pago_guardado = st.checkbox("Método de pago guardado")

            st.markdown("---")

            direccion_guardada = st.checkbox("Dirección guardada")
            visitas_producto = st.number_input("Visitas previas al producto", 0, 10, 1)
            stock_disponible = st.checkbox("Stock disponible", value=True)
            costo_envio = st.selectbox("Costo de envío ($)", [0, 5.99, 9.99, 14.99])

        if st.button("🔮 Predecir Abandono", type="primary"):
            datos = {
                'dispositivo': dispositivo,
                'hora': hora,
                'dia_semana': dia_semana,
                'usuario_nuevo': 1 if usuario_nuevo else 0,
                'paginas_vistas': paginas_vistas,
                'tiempo_sitio_min': tiempo_sitio_min,
                'items_carrito': items_carrito,
                'precio_total': precio_total,
                'tiempo_checkpoint_min': tiempo_checkout_min,
                'categoria': categoria,
                'tiene_cupon': 1 if tiene_cupon else 0,
                'metodo_pago_guardado': 1 if metodo_pago_guardado else 0,
                'direccion_guardada': 1 if direccion_guardada else 0,
                'visitas_producto': visitas_producto,
                'stock_disponible': 1 if stock_disponible else 0,
                'costo_envio': costo_envio
            }

            prediccion, probabilidad = predecir_abandono(modelo, features, le_dispositivo, le_categoria, datos)

            st.markdown("---")
            st.subheader("Resultado de la Predicción")

            col1, col2, col3 = st.columns(3)

            with col1:
                if prediccion == 1:
                    st.error("⚠️ ALTO RIESGO DE ABANDONO")
                else:
                    st.success("✅ BAJO RIESGO DE ABANDONO")

            with col2:
                st.metric("Probabilidad de Abandono", f"{probabilidad*100:.1f}%")

            with col3:
                riesgo = "Alto" if probabilidad > 0.7 else "Medio" if probabilidad > 0.4 else "Bajo"
                st.metric("Nivel de Riesgo", riesgo)

            # Recomendaciones
            st.markdown("---")
            st.subheader("💡 Recomendaciones")

            if prediccion == 1:
                recomendaciones = []

                if not tiene_cupon:
                    recomendaciones.append("• Ofrecer cupón de descuento (10-15%)")
                if costo_envio > 5:
                    recomendaciones.append("• Ofrecer envío gratis o reducido")
                if not metodo_pago_guardado:
                    recomendaciones.append("• Simplificar proceso de pago (guardar método)")
                if tiempo_checkout_min > 5:
                    recomendaciones.append("• Optimizar velocidad del checkout")
                if dispositivo == 'mobile':
                    recomendaciones.append("• Mejorar experiencia mobile (checkout más simple)")
                if precio_total > 200:
                    recomendaciones.append("• Ofrecer financiamiento o pago en cuotas")

                if recomendaciones:
                    for rec in recomendaciones:
                        st.markdown(rec)
                else:
                    st.markdown("• Enviar email de recordatorio personalizado")
            else:
                st.success("Esta sesión tiene baja probabilidad de abandono. Continuar con proceso normal.")

    # TAB 3: ANÁLISIS DE COHORTS
    with tab3:
        st.header("Análisis de Segmentos")

        if df is not None:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Abandono por Hora del Día")
                abandono_hora = df.groupby('hora')['abandono'].mean() * 100
                fig = px.line(x=abandono_hora.index, y=abandono_hora.values,
                            labels={'x': 'Hora', 'y': 'Tasa de Abandono (%)'},
                            markers=True)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Abandono por Número de Items")
                abandono_items = df.groupby('items_carrito')['abandono'].mean() * 100
                fig = px.bar(x=abandono_items.index, y=abandono_items.values,
                           labels={'x': 'Número de Items', 'y': 'Tasa de Abandono (%)'},
                           color=abandono_items.values,
                           color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig, use_container_width=True)

            # Matriz de correlación
            st.subheader("Factores de Mayor Impacto")
            correlaciones = df[['precio_total', 'items_carrito', 'tiempo_checkout_min',
                               'costo_envio', 'tiempo_sitio_min', 'abandono']].corr()['abandono'].drop('abandono')
            correlaciones = correlaciones.sort_values(ascending=False)

            fig = px.bar(x=correlaciones.values, y=correlaciones.index,
                        orientation='h',
                        labels={'x': 'Correlación con Abandono', 'y': 'Variable'},
                        color=correlaciones.values,
                        color_continuous_scale='RdBu_r')
            st.plotly_chart(fig, use_container_width=True)

    # TAB 4: IMPACTO DE NEGOCIO
    with tab4:
        st.header("Cálculo de Impacto de Negocio")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Parámetros de Negocio")

            sesiones_mes = st.number_input("Sesiones mensuales", 10000, 500000, 100000, 10000)
            ticket_promedio = st.number_input("Ticket promedio ($)", 10.0, 500.0, 85.0)
            tasa_conversion_email = st.slider("Tasa conversión con email (%)", 10, 80, 50) / 100
            costo_email = st.number_input("Costo por email ($)", 0.01, 1.0, 0.10)

        with col2:
            st.subheader("Resultados Proyectados")

            if df is not None:
                tasa_abandono = df['abandono'].mean()
                carritos_abandonados_mes = int(sesiones_mes * tasa_abandono)

                # Asumiendo 90% precision del modelo
                carritos_identificados = int(carritos_abandonados_mes * 0.90)
                carritos_recuperados = int(carritos_identificados * tasa_conversion_email)

                ingresos_recuperados = carritos_recuperados * ticket_promedio
                costo_campana = carritos_identificados * costo_email
                beneficio_neto = ingresos_recuperados - costo_campana
                beneficio_anual = beneficio_neto * 12
                roi = (ingresos_recuperados / costo_campana - 1) * 100 if costo_campana > 0 else 0

                st.metric("Carritos Abandonados/Mes", f"{carritos_abandonados_mes:,}")
                st.metric("Carritos Identificados", f"{carritos_identificados:,}")
                st.metric("Carritos Recuperados", f"{carritos_recuperados:,}")

        st.markdown("---")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Ingresos Recuperados", f"${int(ingresos_recuperados):,}/mes")

        with col2:
            st.metric("Costo de Campaña", f"${int(costo_campana):,}/mes")

        with col3:
            st.metric("Beneficio Neto", f"${int(beneficio_neto):,}/mes")

        with col4:
            st.metric("ROI", f"{roi:.0f}%")

        st.markdown("---")

        st.subheader("Proyección Anual")
        st.success(f"💰 **Beneficio Neto Anual Estimado: ${int(beneficio_anual):,} USD**")

        # Gráfico de proyección
        meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        beneficios = [beneficio_neto * (i+1) for i in range(12)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=meses, y=beneficios, mode='lines+markers',
                                name='Beneficio Acumulado',
                                line=dict(color='green', width=3)))
        fig.update_layout(title='Proyección de Beneficio Acumulado',
                         xaxis_title='Mes',
                         yaxis_title='Beneficio Acumulado ($)',
                         hovermode='x')
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
