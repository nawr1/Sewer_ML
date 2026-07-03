import pandas as pd
from config import FILTERED_CSV

df = pd.read_csv(FILTERED_CSV)
df.head()