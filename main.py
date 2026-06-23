from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

modelo = joblib.load('modelo_clasificador.pkl')
le_app = joblib.load('encoder_app.pkl')
le_target = joblib.load('encoder_target.pkl')

class DatosUsuario(BaseModel):
    minutos: int
    likes: int
    app: str

@app.get("/")
def root():
    return {"status": "ok", "modelo": "Engagement Classifier v1.0"}

@app.post("/predecir")
def predecir(datos: DatosUsuario):
    try:
        app_encoded = le_app.transform([datos.app])[0]
    except:
        app_encoded = 0

    df = pd.DataFrame(
        [[datos.minutos, datos.likes, app_encoded]],
        columns=['Daily_Minutes_Spent', 'Likes_Per_Day', 'App_encoded']
    )

    pred = modelo.predict(df)[0]
    probs = modelo.predict_proba(df)[0]
    tipo = le_target.inverse_transform([pred])[0]

    clases = le_target.classes_.tolist()
    probabilidades = {c: round(float(p), 4) for c, p in zip(clases, probs)}

    return {
        "tipo": tipo,
        "probabilidades": probabilidades,
        "accuracy_modelo": 0.745
    }