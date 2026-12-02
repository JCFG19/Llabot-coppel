import io, re, time, unicodedata
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Catálogo enriquecido de proyectos Coppel
PROYECTOS = {
    "m365": {
        "nombre": "Migración Microsoft 365",
        "estatus": "Fase piloto con 75% de avance.",
        "dueno": "Ing. Laura Méndez (laura.mendez@coppel-it.com)",
        "repo": "https://sharepoint.coppel/proyectos/m365",
        "fecha": "15 de febrero de 2027",
        "riesgos": "Resistencia al cambio en usuarios de correo antiguo y límites de migración de buzones grandes.",
        "siguiente": "Activar licencias de Teams para el bloque de oficinas administrativas.",
        "alias": ["m365", "microsoft 365", "office", "correo", "teams"]
    },
    "portal_rh": {
        "nombre": "Actualización Portal RH",
        "estatus": "En pruebas UAT con 90% de avance.",
        "dueno": "Ing. Carlos Ruiz (carlos.ruiz@coppel-it.com)",
        "repo": "https://sharepoint.coppel/proyectos/portal-rh",
        "fecha": "20 de enero de 2027",
        "riesgos": "Lentitud en consultas de recibos de nómina en días de quincena.",
        "siguiente": "Firma de visto bueno de Recursos Humanos para pase a producción.",
        "alias": ["portal rh", "rh", "recursos humanos", "nomina"]
    },
    "telefonia": {
        "nombre": "Renovación de Telefonía IP",
        "estatus": "Instalación física en sucursales con 45% de avance.",
        "dueno": "Ing. Sofía Torres (sofia.torres@coppel-it.com)",
        "repo": "https://sharepoint.coppel/proyectos/telefonia-ip",
        "fecha": "30 de marzo de 2027",
        "riesgos": "Retrasos en entrega de switches Cisco por parte del proveedor.",
        "siguiente": "Configurar extensiones en 12 tiendas de la zona noroeste.",
        "alias": ["telefonia", "telefono", "conmutador", "cisco"]
    },
    "sharepoint": {
        "nombre": "Gobernanza SharePoint",
        "estatus": "En producción y soporte continuo (100%).",
        "dueno": "Ing. Diego Vega (diego.vega@coppel-it.com)",
        "repo": "https://sharepoint.coppel/proyectos/gobernanza",
        "fecha": "Entregado (mantenimiento mensual)",
        "riesgos": "Permisos duplicados en carpetas compartidas con externos.",
        "siguiente": "Auditoría trimestral de accesos y depuración de archivos obsoletos.",
        "alias": ["sharepoint", "carpetas", "manuales", "documentos"]
    }
}

# 2. NLP (Limpieza + TF-IDF + Regresión Logística)
def limpiar(t):
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9\s]", " ", t).strip()

DATOS_NLP = [
    ("hola", "saludo"), ("buenos dias", "saludo"), ("buenas tardes", "saludo"), ("que onda", "saludo"),
    ("que proyectos hay", "listar"), ("lista de proyectos", "listar"), ("cuales proyectos manejan", "listar"),
    ("como va", "avance"), ("cual es el estatus", "avance"), ("que avance tiene", "avance"), ("avance", "avance"), ("estatus", "avance"),
    ("pasame la carpeta", "repo"), ("donde estan los manuales", "repo"), ("link repositorio", "repo"), ("repositorio", "repo"),
    ("quien es el responsable", "dueno"), ("quien trae esto", "dueno"), ("con quien lo veo", "dueno"), ("quien arregla esto", "dueno"), ("responsable", "dueno"), ("dueno", "dueno"),
    ("cuando termina", "fecha"), ("fecha de entrega", "fecha"), ("para cuando queda", "fecha"), ("fecha", "fecha"),
    ("que riesgos tiene", "riesgos"), ("hay problemas", "riesgos"), ("bloqueos", "riesgos"), ("riesgos", "riesgos"),
    ("que sigue", "siguiente"), ("siguiente paso", "siguiente"), ("cual es la proxima actividad", "siguiente"),
    ("dame un resumen", "resumen"), ("cuentame todo", "resumen"), ("info general", "resumen"), ("resumen", "resumen")
]
nlp_pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(C=10))])
nlp_pipe.fit([limpiar(x) for x, _ in DATOS_NLP], [y for _, y in DATOS_NLP])

# 3. Visión (MobileNetV2)
CLASES_CV = ["evidencia_hardware", "pantalla_error_software"]
rng = np.random.default_rng(42)
X_cv = np.concatenate([rng.uniform(0.05, 0.35, (20, 224, 224, 3)), rng.uniform(0.7, 0.98, (20, 224, 224, 3))]).astype(np.float32)
y_cv = np.array([0]*20 + [1]*20)
base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False
cv_model = tf.keras.Model(base.input, tf.keras.layers.Dense(2, activation="softmax")(tf.keras.layers.GlobalAveragePooling2D()(base.output)))
cv_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
cv_model.fit(X_cv, y_cv, epochs=3, batch_size=10, verbose=0)

# 4. Agente Híbrido con Enfoque Estricto por Proyecto
sesiones = {}

def agente_step(sid, text="", img_bytes=None):
    mem = sesiones.setdefault(sid, {"proyecto": None, "evidencia": None, "pendiente": None})
    traza = []

    # Percibir imagen
    if img_bytes:
        arr = np.expand_dims(np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224)), np.float32) / 255.0, 0)
        preds = cv_model.predict(arr, verbose=0)[0]
        clase, conf = CLASES_CV[int(preds.argmax())], float(preds.max())
        traza.append(f"percepción · CNN · {clase} ({conf:.0%})")
        if conf < 0.75:
            return {"reply": "No logro distinguir la imagen con claridad. ¿Puedes subir otra?", "trace": traza}
        mem["evidencia"] = clase
        traza.append(f"memoria · evidencia = {clase}")
        if not text.strip():
            mem["pendiente"] = clase
            return {"reply": f"Detecté **{clase}** ({conf:.0%}). ¿Deseas canalizarlo al responsable?", "trace": traza}

    t = text.strip().lower()

    # Capa reactiva (comandos de control)
    if t in {"gracias", "listo", "eso es todo"}:
        return {"reply": "¡Con gusto! Sigo atento si necesitas algo más.", "trace": traza + ["reactiva · despedida"]}
    if any(w in t for w in ["cambiar proyecto", "otro proyecto", "salir del proyecto", "cancelar", "reiniciar"]):
        sesiones[sid] = {"proyecto": None, "evidencia": None, "pendiente": None}
        return {"reply": "Listo, cerré el proyecto anterior. ¿De cuál proyecto quieres hablar ahora? (M365, Portal RH, Telefonía IP o SharePoint)", "trace": traza + ["reactiva · liberar_contexto"]}
    if t in {"si", "sí", "ok"} and mem["pendiente"]:
        ev = mem["pendiente"]; mem["pendiente"] = None
        return {"reply": f"Listo, folio generado y canalizado para **{ev}**.", "trace": traza + ["reactiva · confirmar"]}

    # Detectar si el usuario menciona un proyecto específico
    proy_detectado = next((k for k, v in PROYECTOS.items() if any(a in t for a in v["alias"])), None)
    if proy_detectado:
        mem["proyecto"] = proy_detectado
        traza.append(f"memoria · enfoque fijado en '{proy_detectado}'")

    # Percibir intención con NLP
    probs = nlp_pipe.predict_proba([limpiar(t)])[0]
    intent, conf_nlp = str(nlp_pipe.classes_[int(probs.argmax())]), float(probs.max())
    traza.append(f"percepción · NLP TF-IDF+LR · {intent} ({conf_nlp:.0%})")

    p_key = mem["proyecto"]

    # Si mencionó solo el nombre del proyecto (ej. "Hablemos de M365")
    if proy_detectado and conf_nlp < 0.45:
        p = PROYECTOS[p_key]
        return {
            "reply": f"Perfecto, nos enfocamos solo en **{p['nombre']}**. Actualmente está en: {p['estatus']}\n\n¿Qué te gustaría consultar? (responsable, fecha de entrega, riesgos, siguiente paso o repositorio).",
            "trace": traza + ["plan · fijar_enfoque"]
        }

    # Si NO hay proyecto activo aún
    if not p_key:
        if intent == "saludo":
            return {"reply": "¡Hola! Soy **Llabot** 🔑. Dime de qué proyecto quieres hablar (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**) para enfocarnos en él.", "trace": traza}
        if intent == "listar":
            lista = "\n".join(f"• **{v['nombre']}**" for v in PROYECTOS.values())
            return {"reply": f"Estos son los proyectos disponibles:\n{lista}\n\n¿En cuál nos enfocamos?", "trace": traza}
        if intent == "dueno" and mem["evidencia"]:
            resp = "Ing. Carlos Ruiz (Software)" if mem["evidencia"] == "pantalla_error_software" else "Ing. Sofía Torres (Hardware)"
            return {"reply": f"Por tu imagen ({mem['evidencia']}), contacta a **{resp}**.", "trace": traza + ["plan · usa memoria visual"]}
        return {"reply": "Primero dime sobre qué proyecto quieres conversar (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**).", "trace": traza + ["plan · pedir_proyecto"]}

    # SI YA HAY UN PROYECTO ACTIVO -> Todas las respuestas son EXCLUSIVAMENTE de este proyecto
    p = PROYECTOS[p_key]
    traza.append(f"plan · responder estrictamente sobre '{p_key}'")

    if intent == "avance":
        return {"reply": f"📊 **Avance de {p['nombre']}:** {p['estatus']} ¿Quieres revisar la fecha de entrega o los riesgos?", "trace": traza}
    if intent == "dueno":
        return {"reply": f"👤 **Responsable de {p['nombre']}:** {p['dueno']}.", "trace": traza}
    if intent == "repo":
        return {"reply": f"📁 **Repositorio de {p['nombre']}:** {p['repo']}", "trace": traza}
    if intent == "fecha":
        return {"reply": f"📅 **Fecha estimada de entrega de {p['nombre']}:** {p['fecha']}.", "trace": traza}
    if intent == "riesgos":
        return {"reply": f"⚠️ **Riesgos actuales en {p['nombre']}:** {p['riesgos']}", "trace": traza}
    if intent == "siguiente":
        return {"reply": f"➡️ **Siguiente paso en {p['nombre']}:** {p['siguiente']}", "trace": traza}
    if intent == "resumen":
        return {"reply": f"📋 **Resumen de {p['nombre']}**\n• **Estatus:** {p['estatus']}\n• **Responsable:** {p['dueno']}\n• **Entrega:** {p['fecha']}\n• **Siguiente paso:** {p['siguiente']}", "trace": traza}

    return {
        "reply": f"Seguimos hablando exclusivamente de **{p['nombre']}**. Puedo decirte su **avance**, **responsable**, **fecha de entrega**, **riesgos**, **siguiente paso** o **repositorio**. (Si deseas cambiar, escribe *'cambiar proyecto'*).",
        "trace": traza + ["reactiva · mantener_enfoque"]
    }

# 5. API REST Flask
app = Flask(__name__)
METRICAS = {"requests": 0, "errors": 0, "last_ms": 0.0}

@app.route("/health")
def health():
    return jsonify({"status": "ok", "nlp": "ok", "vision": "ok"})

@app.route("/metrics")
def metrics():
    return jsonify(METRICAS)

@app.route("/agent/step", methods=["POST"])
def step():
    t0 = time.perf_counter()
    METRICAS["requests"] += 1
    try:
        img = request.files.get("image")
        res = agente_step(request.form.get("session_id", "1"), request.form.get("text", ""), img.read() if img else None)
        METRICAS["last_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(res)
    except Exception as e:
        METRICAS["errors"] += 1
        return jsonify({"error": str(e)}), 500
