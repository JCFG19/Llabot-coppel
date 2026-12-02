import threading, time, uuid, requests, streamlit as st
from backend import app as flask_app

API = "http://127.0.0.1:5055"
if "api" not in st.session_state:
    threading.Thread(target=lambda: flask_app.run(port=5055, use_reloader=False), daemon=True).start()
    time.sleep(1.5)
    st.session_state["api"] = True

st.set_page_config(page_title="Llabot Coppel", page_icon="🔑", layout="centered")
st.markdown("<div style='background:#004B93;color:white;padding:14px;border-radius:10px;border-bottom:4px solid #FFCC00'><h3 style='margin:0;color:white'>🔑 Llabot · Colaboración IT Coppel</h3></div><br>", unsafe_allow_html=True)

sid = st.session_state.setdefault("sid", str(uuid.uuid4())[:6])
msgs = st.session_state.setdefault("msgs", [{"role": "assistant", "text": "¡Hola! Soy **Llabot** 🔑. Dime de qué proyecto quieres hablar (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**), o sube una captura.", "trace": []}])

with st.sidebar:
    st.success("● API: ok") if requests.get(f"{API}/health").ok else st.error("● API: error")
    ver_traza = st.toggle("Mostrar razonamiento", True)
