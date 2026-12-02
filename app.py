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
    try:
        if requests.get(f"{API}/health", timeout=2).ok:
            st.success("● API: ok")
        else:
            st.error("● API: error")
    except Exception:
        st.warning("● API: iniciando...")

    ver_traza = st.toggle("Mostrar razonamiento", True)
    with st.expander("📊 Métricas API"):
        try:
            st.json(requests.get(f"{API}/metrics", timeout=2).json())
        except Exception:
            st.write("Sin métricas aún.")
    if st.button("🔄 Nueva conversación"):
        st.session_state["msgs"] = [msgs[0]]
        st.rerun()

for m in msgs:
    with st.chat_message(m["role"], avatar="🔑" if m["role"] == "assistant" else "👤"):
        if m.get("img"):
            st.image(m["img"], width=200)
        st.markdown(m["text"])
        if ver_traza and m.get("trace"):
            with st.expander("🧠 Razonamiento"):
                st.write(m["trace"])

foto = st.file_uploader("Subir captura o foto (opcional)", type=["jpg", "png", "webp"])
txt = st.chat_input("Escribe tu consulta...")

if txt or (foto and st.button("📤 Enviar foto")):
    img_bytes = foto.getvalue() if foto else None
    msgs.append({"role": "user", "text": txt or "*(Imagen)*", "img": img_bytes})
    r = requests.post(f"{API}/agent/step", data={"session_id": sid, "text": txt or ""}, files={"image": ("img.png", img_bytes)} if img_bytes else None).json()
    msgs.append({"role": "assistant", "text": r.get("reply", r.get("error")), "trace": r.get("trace", [])})
    st.rerun()
