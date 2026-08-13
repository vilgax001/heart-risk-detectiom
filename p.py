import streamlit as st
import pandas as pd
import joblib

model=joblib.load("knn_heart_model.pkl")
scaler=joblib.load("heart_scaler.pkl")
expected_columns=joblib.load("heart_columns.pkl")


st.title("heart stroke prediction by aditya❤️‍🩹")
st.markdown("provide the following details")
age = st.slider("Age",18,100,40)
sex = st.selectbox("SEX",['M','F'])
chest_pain= st.selectbox("chest pain type",["ATA","NAP","TA","ASY"])
Resting_bp=st.number_input("resting blood pressure(mm hg)",80,200,120)
Cholesterol=st.number_input("cholestrol(mg/dL)",100,600,200)
Fasting_BS=st.number_input("Fasting Blood Sugar > 120 mg/dL",[0,1])
RestingECG=st.selectbox("Resting ECG",["Normal","ST","LVH"])
max_hr= st.slider("Max Heart Rate",60,220,150)
excercise_angina=st.selectbox("Excerise-Inducted Angina",["Y","N"])
oldpeak=st.slider("Oldpeak(ST Depression)",0.0,6.0,1.0)
st_slope=st.selectbox("ST Slope",["Up","Flat","Down"])

if st.button("predict"):
    raw_input={
        'Age':age,
        'RestingBP':Resting_bp,
        'Cholestrol':Cholesterol,
        'MaxHR':max_hr,
        'Oldpeak':oldpeak,
        'Sex' +sex: 1,
        'Chestpaintype'+chest_pain:1,
        'RestingECG'+RestingECG:1,
        'ExerciseAngina'+excercise_angina:1,
        'ST_Slope'+st_slope:1
        
        
    }
    input_df=pd.DataFrame([raw_input])
    
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col]=0
    input_df=input_df[expected_columns]
    scaled_input=scaler.transform(input_df)
    predction=model.predict(scaled_input)[0]
    
    
    if predction==1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")
        