import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

df =  pd.read_csv("canada_per_capita_income.csv")
%matplotlib inline
plt.scatter(df.year, df['per capita income (US$)'])
reg = linear_model.LinearRegression()
reg.fit(df[['year']],df['per capita income (US$)'])
# pr = pd.DataFrame({'year':[2020]})
# reg.predict(pr)

# Draw the line of best fit

# %matplotlib inline 
# plt.xlabel('year',fontsize=20)S
# plt.ylabel('per capita income (US$)',fontsize=20)
# plt.scatter(df.year,df['per capita income (US$)'],marker='+')
# plt.plot(df.year,reg.predict(df[['year']]),color='red')

ny = pd.DataFrame({'year': range(2017,2026)})
pre_in = reg.predict(ny[['year']])
ny['per capita income (US$)'] = pre_in