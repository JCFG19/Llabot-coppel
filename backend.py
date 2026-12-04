import io, re, time, random, unicodedata
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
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

# Respuestas variadas para conversación natural
RESPUESTAS = {
    "saludo_libre": [
        "¡Hola! Soy **Llabot** 🔑, tu asistente de Colaboración IT. ¿De qué proyecto quieres que hablemos hoy? (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**).",
        "¡Qué tal! Por aquí **Llabot** listo para ayudarte. Dime qué proyecto revisamos o adjunta una captura si tienes algún detalle.",
        "¡Hola! Qué gusto saludarte. ¿Cuál proyecto de Colaboración IT te gustaría consultar hoy?"
    ],
    "como_estas": [
        "¡Muy bien, gracias por preguntar! Aquí al 100% monitoreando los proyectos de Colaboración IT. ¿En qué te puedo apoyar hoy?",
        "¡Todo excelente por acá! Listo para darte estatus, responsables o revisar capturas. ¿Qué necesitas consultar?",
        "¡Al millón! Listo para ayudarte con los proyectos de Coppel. ¿Sobre cuál quieres platicar?"
    ],
    "despedida": [
        "¡Con gusto! Aquí sigo en Colaboración IT por si se te ofrece algo más. ¡Excelente día!",
        "¡Para eso estamos! Cuando necesites revisar otro proyecto o subir una captura, aquí ando.",
        "¡Un placer ayudarte! Mucho éxito con tus actividades, cualquier cosa me escribes."
    ]
}

# 2. Módulo NLP (Preprocesamiento + TF-IDF + Regresión Logística)
def limpiar(t):
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9\s]", " ", t).strip()

DATOS_NLP = [
    ("hola", "saludo"), ("buenos dias", "saludo"), ("buenas tardes", "saludo"), ("buenas noches", "saludo"),
    ("que onda", "saludo"), ("hey", "saludo"), ("saludos", "saludo"), ("que tal", "saludo"), ("hola llabot", "saludo"),
    ("como estas", "como_estas"), ("todo bien", "como_estas"), ("como andas", "como_estas"), ("como te va", "como_estas"),
    ("que puedes hacer", "ayuda"), ("ayuda", "ayuda"), ("como funcionas", "ayuda"), ("en que me ayudas", "ayuda"),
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

# 3. Módulo de Visión por Computadora (MobileNetV2 preentrenado en ImageNet)
cv_model = MobileNetV2(weights="imagenet", include_top=True)

ETIQUETAS_TELEFONO = {
    "dial_telephone", "cellular_telephone", "pay-phone", "handset", "ipod", "remote_control"
}
ETIQUETAS_HARDWARE = {
    "laptop", "notebook", "desktop_computer", "monitor", "computer_keyboard", "space_bar",
    "mouse", "printer", "modem", "hard_disc", "joystick", "projector", "loudspeaker",
    "microphone", "typewriter_keyboard", "cassette_player", "switch"
}
ETIQUETAS_SOFTWARE = {
    "web_site", "screen", "television", "digital_clock", "scoreboard", "menu", "oscilloscope"
}

def clasificar_imagen(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
    preds = cv_model.predict(preprocess_input(arr), verbose=0)
    top5 = decode_predictions(preds, top=5)[0]

    # Buscar coincidencia en el Top-5 de ImageNet con categorías de IT
    for _, label, score in top5:
        if label in ETIQUETAS_TELEFONO and score >= 0.08:
            return "evidencia_hardware", label, float(score), "telefonia"
        if label in ETIQUETAS_HARDWARE and score >= 0.08:
            return "evidencia_hardware", label, float(score), None
        if label in ETIQUETAS_SOFTWARE and score >= 0.08:
            return "pantalla_error_software", label, float(score), None

    # Si no coincide con una etiqueta IT específica, devolvemos el objeto principal detectado
    _, best_label, best_score = top5[0]
    if best_score < 0.15:
        return None, best_label, float(best_score), None
    return "objeto_general", best_label, float(best_score), None

# 4. Agente Híbrido Conversacional con Memoria de Sesión
sesiones = {}

def agente_step(sid, text="", img_bytes=None):
    mem = sesiones.setdefault(sid, {"proyecto": None, "evidencia": None, "pendiente": None})
    traza = []

    # Paso 1: Percibir imagen con MobileNetV2 (ImageNet)
    if img_bytes:
        clase, objeto, conf, proy_img = clasificar_imagen(img_bytes)
        objeto_legible = objeto.replace("_", " ")
        traza.append(f"percepción · MobileNetV2 (ImageNet) · {objeto} ({conf:.0%}) -> {clase or 'baja_confianza'}")

        if not clase:
            return {
                "reply": "No logro distinguir el objeto de la imagen con claridad. ¿Podrías subir una foto más nítida o mejor iluminada?",
                "trace": traza
            }

        if clase == "objeto_general":
            return {
                "reply": f"Identifiqué **{objeto_legible}** ({conf:.0%}), pero no corresponde a un equipo de cómputo, teléfono ni pantalla de error de Colaboración IT. Si necesitas soporte sobre un proyecto, indícame cuál (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**).",
                "trace": traza + ["plan · fuera_de_dominio_visual"]
            }

        mem["evidencia"] = clase
        traza.append(f"memoria · evidencia = {clase}")

        if proy_img:
            mem["proyecto"] = proy_img
            traza.append(f"memoria · enfoque automático por imagen en '{proy_img}'")

        if not text.strip():
            mem["pendiente"] = clase
            if proy_img == "telefonia":
                p = PROYECTOS["telefonia"]
                return {
                    "reply": f"Detecté un **teléfono** (`{objeto_legible}`, {conf:.0%}), clasificado como **{clase}** y relacionado con **{p['nombre']}**.\n\n¿Deseas que lo canalice con la responsable ({p['dueno']})?",
                    "trace": traza + ["plan · asociar_telefonia"]
                }
            return {
                "reply": f"Detecté **{objeto_legible}** ({conf:.0%}), clasificado como **{clase}**. ¿Deseas que lo canalice al responsable correspondiente?",
                "trace": traza
            }

    t = text.strip().lower()

    # Paso 2: Capa reactiva (comandos de control y despedidas)
    if any(w in t for w in ["gracias", "muchas gracias", "adios", "hasta luego", "nos vemos", "eso es todo"]):
        return {"reply": random.choice(RESPUESTAS["despedida"]), "trace": traza + ["reactiva · despedida"]}
    if any(w in t for w in ["cambiar proyecto", "otro proyecto", "salir del proyecto", "cancelar", "reiniciar"]):
        sesiones[sid] = {"proyecto": None, "evidencia": None, "pendiente": None}
        return {"reply": "Listo, cerré el proyecto anterior. ¿De cuál proyecto quieres platicar ahora? (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**)", "trace": traza + ["reactiva · liberar_contexto"]}
    if t in {"si", "sí", "ok", "claro", "por favor"} and mem["pendiente"]:
        ev = mem["pendiente"]
        mem["pendiente"] = None
        resp = "Ing. Carlos Ruiz (Software)" if ev == "pantalla_error_software" else "Ing. Sofía Torres (Hardware / Telefonía IP)"
        return {"reply": f"¡Listo! Generé el folio de atención para **{ev}** y lo canalicé con **{resp}**.", "trace": traza + ["reactiva · confirmar"]}

    # Detección de entidad (proyecto) y actualización de memoria
    proy_detectado = next((k for k, v in PROYECTOS.items() if any(a in t for a in v["alias"])), None)
    if proy_detectado:
        mem["proyecto"] = proy_detectado
        traza.append(f"memoria · enfoque fijado en '{proy_detectado}'")

    # Percepción de intención con NLP
    probs = nlp_pipe.predict_proba([limpiar(t)])[0]
    intent, conf_nlp = str(nlp_pipe.classes_[int(probs.argmax())]), float(probs.max())
    traza.append(f"percepción · NLP TF-IDF+LR · {intent} ({conf_nlp:.0%})")

    p_key = mem["proyecto"]

    # Paso 3: Capa deliberativa (interacción natural y enfoque estricto por proyecto)
    if intent == "saludo" and not proy_detectado:
        if p_key:
            p = PROYECTOS[p_key]
            return {"reply": f"¡Hola de nuevo! Seguimos revisando **{p['nombre']}**. ¿Qué dato necesitas consultar ahora?", "trace": traza + ["plan · saludo_en_contexto"]}
        return {"reply": random.choice(RESPUESTAS["saludo_libre"]), "trace": traza + ["plan · saludo"]}

    if intent == "como_estas":
        extra = f" Seguimos con **{PROYECTOS[p_key]['nombre']}**, ¿qué te gustaría revisar?" if p_key else ""
        return {"reply": random.choice(RESPUESTAS["como_estas"]) + extra, "trace": traza + ["plan · small_talk"]}

    if intent == "ayuda":
        return {
            "reply": "Puedo ayudarte a consultar el **avance**, **responsable**, **fecha de entrega**, **riesgos**, **siguiente paso** o **repositorio** de los proyectos de Colaboración IT (M365, Portal RH, Telefonía IP y SharePoint). También puedo analizar fotografías de teléfonos, equipo de cómputo o capturas de pantalla.",
            "trace": traza + ["plan · ayuda"]
        }

    if proy_detectado and (conf_nlp < 0.45 or intent == "saludo"):
        p = PROYECTOS[p_key]
        prefijo = "¡Hola! " if intent == "saludo" else ""
        return {
            "reply": f"{prefijo}Perfecto, nos enfocamos solo en **{p['nombre']}**. Actualmente está en: {p['estatus']}\n\n¿Qué te gustaría consultar? (responsable, fecha de entrega, riesgos, siguiente paso o repositorio).",
            "trace": traza + ["plan · fijar_enfoque"]
        }

    if not p_key:
        if intent == "listar":
            lista = "\n".join(f"• **{v['nombre']}**" for v in PROYECTOS.values())
            return {"reply": f"Estos son los proyectos disponibles:\n{lista}\n\n¿En cuál nos enfocamos?", "trace": traza}
        if intent == "dueno" and mem["evidencia"]:
            resp = "Ing. Carlos Ruiz (Software)" if mem["evidencia"] == "pantalla_error_software" else "Ing. Sofía Torres (Hardware / Telefonía IP)"
            return {"reply": f"Por tu imagen ({mem['evidencia']}), contacta a **{resp}**.", "trace": traza + ["plan · usa memoria visual"]}
        return {"reply": "Primero dime sobre qué proyecto quieres conversar (**M365**, **Portal RH**, **Telefonía IP** o **SharePoint**).", "trace": traza + ["plan · pedir_proyecto"]}

    # Paso 4: Actuar exclusivamente sobre el proyecto activo en memoria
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

# 5. API REST en Flask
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
        res = agente_step(
            request.form.get("session_id", "1"),
            request.form.get("text", ""),
            img.read() if img else None
        )
        METRICAS["last_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(res)
    except Exception as e:
        METRICAS["errors"] += 1
        return jsonify({"error": str(e)}), 500
