import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# 1. Carregamento da base de dados
arquivo_excel = "Resultado_final_com_previsao_svm_revisado.xlsx"
df_tcc = pd.read_excel(arquivo_excel)

# Mantém apenas as variáveis preditoras e o alvo definidos no TCC
colunas_utilizadas = ["Familia", "Consumo Médio Anual", "Preço Médio", "ABC"]
df_tcc = df_tcc[colunas_utilizadas].dropna()

X = df_tcc[["Familia", "Consumo Médio Anual", "Preço Médio"]].values
y = df_tcc["ABC"].values

# 2. Pré-processamento (idêntico ao pipeline do notebook)
le_familia = LabelEncoder()
X[:, 0] = le_familia.fit_transform(X[:, 0])

ohe_familia = ColumnTransformer(
    transformers=[("OneHot", OneHotEncoder(sparse_output=False), [0])],
    remainder="passthrough",
)
X = ohe_familia.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

# 3. Treinamento do SVM campeão na base completa (400 itens)
svm_modelo = SVC(
    C=1.0,
    kernel="rbf",
    tol=0.0001,
    probability=True,
    random_state=1,
)
svm_modelo.fit(X, y)

# 4. Empacotamento e salvamento dos artefatos com joblib
artefatos = {
    "modelo": svm_modelo,
    "label_encoder": le_familia,
    "onehot_encoder": ohe_familia,
    "scaler": scaler,
    "familias": sorted(le_familia.classes_.tolist()),
}

joblib.dump(artefatos, "modelo_abc_svm.joblib")

print(f"Treinamento concluído com {len(df_tcc)} registros e {len(artefatos['familias'])} famílias.")
print("Artefato salvo com sucesso em: modelo_abc_svm.joblib")