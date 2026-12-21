!pip -q install sdv matplotlib

import numpy as np
import pandas as pd

from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.evaluation import evaluate_quality

url = "https://raw.githubusercontent.com/KeithGalli/complete-pandas-tutorial/master/warmup-data/coffee.csv"
real_df = pd.read_csv(url).copy()
print("Shape :" , real_df.shape)
print("Missing per column:\n", real_df.isna().sum()[lambda s: s > 0])
print("Datatypes :" , real_df.dtypes)
print(real_df.head(3))
metadata = Metadata.detect_from_dataframes(  
   data={"table": real_df},
)

synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit({"table":real_df})

gen1 = synthesizer.sample(num_rows=len(real_df))["table"]

report_1 = evaluate_quality(
    real_data={"table": real_df},
    synthetic_data={"table": gen1},
    metadata=metadata,
)
print("Gen1 overall quality score:", report_1.get_score())

generations = [gen1]
scores = [report_1.get_score()]
num_generations = 5
current_data = gen1

for gen in range(2 , num_generations + 1):
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit({"table" :current_data})
    next_gen = synthesizer.sample(num_rows=len(real_df))["table"]

    report_n= evaluate_quality(
        real_data={"table": real_df},
        synthetic_data={"table": next_gen},
        metadata=metadata,
    )

generations.append(next_gen)
scores.append(report_n.get_score())
current_data = next_gen
print(f"Gen {gen} overall quality score: " , scores[-1])

import matplotlib.pyplot as plt
gen_labels = [f"Gen{i}" for i in range(1, len(scores) + 1)]
plt.figure(figsize= (10,10))
plt.plot(gen_labels, scores,marker = "o" , linewidth = 3)
plt.title("Model Collapse : SDV Quality score across generations")
plt.xlabel("Generations")
plt.ylabel("Overall Quality Score")
plt.ylim(0,1)
plt.grid(True, linestyle = "--" , alpha = 0.75)

for x, y in zip(gen_labels, scores):
    plt.annotate(f"{y : 3f}" , (x , y) , textcoords = "offset points", xytext = (0,8) , ha="center" )
    plt.tight_layout()
   
for i, score in enumerate (scores, start = 1):
    delta = "" if i == 1 else f"({ score - scores[i - 2]:+.3f})"
    print(f"Gen {i}: {score:.4f}{delta}")
