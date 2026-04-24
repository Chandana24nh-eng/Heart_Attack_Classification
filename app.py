import pickle
import streamlit as st
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


model = pickle.load(open('svm_model.pkl','rb'))
scaler = pickle.load(open('scaler.pkl','rb')) 


st.title('Heart Attack Risk Classification')

# receive input from the users

#  Numerical-->    Age RestingBP Cholesterol FastingBS MaxHR Oldpeak
Age=st.number_input('Age',min_value=20,max_value=100,value=25)
RestingBP=st.number_input('Resting BP',min_value=0,max_value=250,value=100)
Cholesterol=st.number_input('Cholesterol',min_value=0,max_value=650,value=100)
MaxHR=st.number_input('Max HR',min_value=60,max_value=200,value=60)
Oldpeak=st.number_input('Oldpeak',min_value=-3,max_value=10,value=2)
# Categorical--->   Sex	ChestPainType	RestingECG	ExerciseAngina	ST_Slope
Gender=st.selectbox('Sex',('M','F'))
FastingBS=st.selectbox('FastingBS',(0,1))
ChestPainType=st.selectbox('ChestPainType',('ATA','NAP','ASY','TA'))
RestingECG=st.selectbox('RestingECG',('Normal','ST','LVH'))
ExerciseAngina=st.selectbox('ExerciseAngina',('N','Y'))
ST_Slope=st.selectbox('ST_Slope',('Up','Flat','Down'))


# encoding
# exerciseAngina, sex
sex= 1 if Gender =='M' else 0
exerciseAngina= 1 if ExerciseAngina=='Y' else 0

RestingECG_LVH= 1 if RestingECG=='LVH' else 0
RestingECG_Normal= 1 if RestingECG=='Normal' else 0
RestingECG_ST= 1 if RestingECG=='ST' else 0

ChestPainType_ASY= 1 if ChestPainType=='ASY' else 0
ChestPainType_ATA= 1 if ChestPainType=='ATA' else 0
ChestPainType_NAP= 1 if ChestPainType=='NAP' else 0
ChestPainType_TA= 1 if ChestPainType=='TA' else 0

st_Slope_dict = {'Up':0,'Down':1,'Flat':2}
st_Slope = st_Slope_dict[ST_Slope]

# create a datadrame-->From data.columns

input_features=pd.DataFrame({'Age':[Age],'RestingBP':[RestingBP],'Cholesterol':[Cholesterol],
                             'FastingBS':[FastingBS], 'MaxHR':[MaxHR],'Oldpeak':[Oldpeak],
                              'sex':[sex],'exerciseAngina':[exerciseAngina], 
                             
                             'ChestPainType_ASY':[ChestPainType_ASY],
                             'ChestPainType_ATA':[ChestPainType_ATA],
                             'ChestPainType_NAP':[ChestPainType_NAP],
                             'ChestPainType_TA':[ChestPainType_TA],

                             'RestingECG_LVH':[RestingECG_LVH],
                             'RestingECG_Normal':[RestingECG_Normal],
                             'RestingECG_ST':[RestingECG_ST],

                            'st_Slope':[st_Slope]})

# scaling
input_features[['Age', 'RestingBP', 'Cholesterol',  'MaxHR', 'Oldpeak']] = scaler.transform(input_features[['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']])

if st.button('Predict'):
  predictions = model.predict(input_features)
  if predictions == 1:
    st.error('🚨High risk of Heart Attack')
  else:
    st.success('Low risk of Heart Attack😊')


