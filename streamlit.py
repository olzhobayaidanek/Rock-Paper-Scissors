import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/rps/predict"

st.set_page_config(page_title="Rock Paper Scissors", page_icon="✊")

st.title("✊ ✋ ✌️")
st.write("Загрузите фото")

file = st.file_uploader("Выберите изображение", type=["png", "jpg", "jpeg"])

if file:
    st.image(Image.open(file), caption="Загруженное изображение", width=300)
    file.seek(0)

    if st.button("Определить"):
        try:
            r = requests.post(
                API_URL,
                files={"file": (file.name, file.getvalue(), file.type)},
                timeout=30,
            )
            if r.status_code == 200:
                res = r.json()
                st.success(f"Жооп: **{res['answer'].upper()}** ({res['confidence'] * 100:.1f}%)")

            else:
                st.error(f"Ошибка {r.status_code}: {r.text}")
        except requests.exceptions.ConnectionError:
            st.error("FastAPI не запущен. Сначала выполните: python main.py")