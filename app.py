from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from dataclasses import dataclass
import pandas as pd
import pickle

with open('artifact/data_transformation/transformed_obj/transformer.pkl','rb') as f:
    processor=pickle.load(f)

with open('artifact/model_trainer/trained_model/model.pkl','rb') as f:
    model=pickle.load(f)

app=FastAPI()

class UserInput(BaseModel):
    time:int
    v1:float
    v2:float
    v3:float
    v4:float
    v5:float
    v6:float
    v7:float
    v8:float
    v9:float
    v10:float
    v11:float
    v12:float
    v13:float
    v14:float
    v15:float
    v16:float
    v17:float
    v18:float
    v19:float
    v20:float
    v21:float
    v22:float
    v23:float
    v24:float
    v25:float
    v26:float
    v27:float
    v28:float
    amount:float


@app.post('/predict')
def predict_fraud(data:UserInput):
    df=pd.DataFrame([data.model_dump()])
    processed=processor.transform(df)
    prediction=model.predict(processed)
    return{f'prediction is:{prediction[0]}'}