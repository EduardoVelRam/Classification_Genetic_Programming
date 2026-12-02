#!/usr/bin/env python3
"""GP clásica vs GP con muestreo rotativo 80/20 (6+2 generaciones).

Uso: python gp_glass_rotativo.py --corridas 100 --generaciones 80
Dependencias: numpy pandas scipy scikit-learn matplotlib
Dataset: https://archive.ics.uci.edu/dataset/42/glass+identification
Sin DEAP: motor GP de árboles condicionales, con cruce y mutación de subárboles.
"""
import argparse
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.request import urlretrieve
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data'
ATRIBUTOS = ['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe']
CLASES = np.array([1, 2, 3, 5, 6, 7])

