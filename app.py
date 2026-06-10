import streamlit as st
import plotly.graph_objects as ob
import requests
import pandas as pd
from datetime import datetime, timedelta

# 1. Настройка страницы (должна быть первой командой)
st.set_page_config(
    page_title="Прогнозирование спроса",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# URL вашего FastAPI сервера
API_URL = "http://127.0.0"

# --- КАСТОМНЫЙ CSS СТИЛЬ (Светлая/Темная тема подстроится автоматически) ---
st.markdown("""
    <style>
    .main-title { font-size: 32px; font-weight: 700; margin-bottom: 20px; }
    .card {
        padding: 20px;
        border-radius: 10px;
        background-color: rgba(151, 166, 195, 0.1);
        border: 1px solid rgba(151, 166, 195, 0.2);
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# --- БОКОВАЯ ПАНЕЛЬ (ВВОД ДАННЫХ) ---
with st.sidebar:
    st.image("https://streamlit.io", width=200)
    st.markdown("### Настройки прогноза")
    
    # Поля ввода
    city = st.selectbox("🌍 Выберите город", ["Москва", "Санкт-Петербург", "Новосибирск", "Екатеринбург"])
    model = st.selectbox("🤖 Модель прогнозирования", ["ARIMA", "Train", "LSST"])
    horizon = st.slider("📅 Горизонт прогноза (шаги)", min_value=1, max_value=30, value=7)
    
    st.markdown("---")
    predict_btn = st.button("🚀 Сгенерировать прогноз", use_container_width=True, type="primary")

# --- ОСНОВНОЙ ЭКРАН ---
st.markdown('<div class="main-title">📈 Дашборд аналитики и прогнозирования</div>', unsafe_allow_html=True)

if predict_btn:
    # Имитация запроса к FastAPI
    payload = {"city": city, "model": model, "horizon": horizon}
    
    with st.spinner("Запрос к AI-модели..."):
        try:
            # Раскомментируйте код ниже, когда запустите FastAPI:
            # response = requests.post(API_URL, json=payload)
            # response.raise_for_status()
            # data = response.json()
            # forecast_results = data["forecast"]
            
            # --- Временные фейковые данные для демонстрации дизайна ---
            import random
            forecast_results = [random.randint(100, 150) + (i * 2) for i in range(horizon)]
            # --------------------------------------------------------
            
            # Генерация дат для графика
            start_date = datetime.now()
            dates = [(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(horizon)]
            df = pd.DataFrame({"Дата": dates, "Значение": forecast_results})

            # 2. Блок верхних карточек (Метрики)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f'<div class="card">➡️ <b>Выбранный город:</b><br><span style="font-size:20px;">{city}</span></div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="card">🛠️ <b>Используемая модель:</b><br><span style="font-size:20px; color:#FF4B4B;">{model.upper()}</span></div>', unsafe_allow_html=True)
            with col3:
                st.markdown(f'<div class="card">📊 <b>Среднее значение:</b><br><span style="font-size:20px;">{round(sum(forecast_results)/len(forecast_results), 2)}</span></div>', unsafe_allow_html=True)

            # 3. Интерактивный график (Plotly)
            st.markdown("### 📊 Визуализация тренда")
            fig = ob.Figure()
            fig.add_trace(ob.Scatter(
                x=df["Дата"], 
                y=df["Значение"], 
                mode='lines+markers',
                name='Прогноз',
                line=dict(color='#FF4B4B', width=3),
                marker=dict(size=8)
            ))
            fig.update_layout(
                margin=dict(l=20, r=20, t=20, b=20),
                height=400,
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # 4. Таблица с данными под графиком
            with st.expander("👁️ Показать полную таблицу данных"):
                st.dataframe(df, use_container_width=True)
                
        except Exception as e:
            st.error(f"Не удалось получить прогноз: {e}")
else:
    # Состояние экрана по умолчанию
    st.info("👈 Настройте параметры в левой панели и нажмите кнопку **Сгенерировать прогноз**.")
