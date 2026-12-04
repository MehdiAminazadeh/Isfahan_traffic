import os 
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datetime import datetime


class Report:
    def __init__(self, file:str) -> None:
        self.file = pd.read_csv(file)
    
    def Rize_kari(self):
        def Reconvert_time(data):
            data /= 1000
            converted = datetime.fromtimestamp(data)
            return converted
        
        self.file['Date_Time'] = self.file['Date_Time'].apply(Reconvert_time)
        self.file.set_index('Date_Time', inplace=True)
        df2 = self.groupby('Intersection').agg({'Traffic':'sum'}).reset_index()
        print(df2.info())
    
    
# os.chdir('D:\shahrdari\scats-97-99\All-2018\output.csv')

file = open('D:/shahrdari/scats-97-99/All-2018/output.csv')
filoo = file.readline(10)
print(filoo)
filoo.close()