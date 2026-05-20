"""
Generador de datos sintéticos para predicción de abandono de carrito
Simula sesiones de usuarios en un e-commerce
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configurar semilla para reproducibilidad
np.random.seed(42)
random.seed(42)

def generar_sesiones_ecommerce(n_sesiones=50000):
    """
    Genera datos sintéticos de sesiones de e-commerce
    """

    datos = []

    for i in range(n_sesiones):
        # Variables demográficas y de contexto
        user_id = f"USER_{i:06d}"
        sesion_id = f"SESSION_{i:06d}"

        # Tipo de dispositivo (mobile tiene mayor abandono)
        dispositivo = np.random.choice(['mobile', 'desktop', 'tablet'], p=[0.55, 0.35, 0.10])

        # Hora del día (afecta abandono)
        hora = np.random.randint(0, 24)

        # Día de la semana (1=Lunes, 7=Domingo)
        dia_semana = np.random.randint(1, 8)

        # Usuario nuevo vs recurrente
        usuario_nuevo = np.random.choice([0, 1], p=[0.65, 0.35])

        # Comportamiento de navegación
        paginas_vistas = np.random.poisson(8) + 1
        tiempo_sitio_min = np.random.exponential(12) + 2

        # Número de items en carrito
        items_carrito = np.random.poisson(2.5) + 1
        if items_carrito > 10:
            items_carrito = 10

        # Precio total del carrito
        precio_promedio_item = np.random.gamma(2, 30) + 15
        precio_total = items_carrito * precio_promedio_item

        # Tiempo en checkout (minutos)
        tiempo_checkout_min = np.random.exponential(3) + 0.5

        # Categoría de producto principal
        categoria = np.random.choice(['electronics', 'fashion', 'home', 'sports', 'books'],
                                     p=[0.30, 0.35, 0.15, 0.12, 0.08])

        # Uso de cupón de descuento
        tiene_cupon = np.random.choice([0, 1], p=[0.70, 0.30])

        # Método de pago disponible guardado
        metodo_pago_guardado = np.random.choice([0, 1], p=[0.55, 0.45])

        # Dirección guardada
        direccion_guardada = np.random.choice([0, 1], p=[0.60, 0.40])

        # Número de visitas previas al producto
        visitas_producto = np.random.poisson(1.5)

        # Disponibilidad de stock
        stock_disponible = np.random.choice([0, 1], p=[0.05, 0.95])

        # Costo de envío
        costo_envio = np.random.choice([0, 5.99, 9.99, 14.99], p=[0.25, 0.40, 0.25, 0.10])

        # LÓGICA PARA DETERMINAR ABANDONO
        # Probabilidad base de abandono
        prob_abandono = 0.30

        # Factores que aumentan abandono
        if dispositivo == 'mobile':
            prob_abandono += 0.15
        if usuario_nuevo == 1:
            prob_abandono += 0.12
        if precio_total > 200:
            prob_abandono += 0.10
        if tiempo_checkout_min > 5:
            prob_abandono += 0.08
        if costo_envio > 10:
            prob_abandono += 0.07
        if not metodo_pago_guardado:
            prob_abandono += 0.06
        if stock_disponible == 0:
            prob_abandono += 0.25
        if hora in [2, 3, 4, 5]:  # Madrugada
            prob_abandono += 0.05
        if items_carrito > 5:
            prob_abandono += 0.04

        # Factores que reducen abandono
        if tiene_cupon:
            prob_abandono -= 0.15
        if direccion_guardada:
            prob_abandono -= 0.08
        if visitas_producto > 2:
            prob_abandono -= 0.05
        if categoria == 'electronics':
            prob_abandono -= 0.03
        if dia_semana in [6, 7]:  # Fin de semana
            prob_abandono -= 0.04

        # Limitar probabilidad entre 0 y 1
        prob_abandono = max(0.05, min(0.95, prob_abandono))

        # Generar resultado
        abandono = 1 if np.random.random() < prob_abandono else 0

        # Agregar ruido realista
        if np.random.random() < 0.05:  # 5% de casos impredecibles
            abandono = 1 - abandono

        datos.append({
            'sesion_id': sesion_id,
            'user_id': user_id,
            'dispositivo': dispositivo,
            'hora': hora,
            'dia_semana': dia_semana,
            'usuario_nuevo': usuario_nuevo,
            'paginas_vistas': paginas_vistas,
            'tiempo_sitio_min': round(tiempo_sitio_min, 2),
            'items_carrito': items_carrito,
            'precio_total': round(precio_total, 2),
            'tiempo_checkout_min': round(tiempo_checkout_min, 2),
            'categoria': categoria,
            'tiene_cupon': tiene_cupon,
            'metodo_pago_guardado': metodo_pago_guardado,
            'direccion_guardada': direccion_guardada,
            'visitas_producto': visitas_producto,
            'stock_disponible': stock_disponible,
            'costo_envio': costo_envio,
            'abandono': abandono
        })

    return pd.DataFrame(datos)

if __name__ == "__main__":
    print("Generando datos sintéticos de e-commerce...")

    # Generar 50,000 sesiones
    df = generar_sesiones_ecommerce(50000)

    # Guardar datos
    df.to_csv('../data/cart_sessions.csv', index=False)

    print(f"\nDatos generados: {len(df)} sesiones")
    print(f"Tasa de abandono: {df['abandono'].mean()*100:.2f}%")
    print(f"\nPrimeras filas:")
    print(df.head(10))
    print(f"\nEstadísticas:")
    print(df.describe())
    print(f"\nDistribución de abandono por dispositivo:")
    print(df.groupby('dispositivo')['abandono'].agg(['count', 'mean']))
