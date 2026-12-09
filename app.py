import time
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Classificador ABC de Materiais (IA)",
    page_icon="📦",
    layout="centered",
)

st.markdown(
    """
    <style>
    .header-box {
        background-color: #002147;
        padding: 1.8rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 33, 71, 0.15);
    }
    .stButton > button {
        background-color: #002147 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 0.65rem 1.5rem !important;
        border: none !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        background-color: #0A192F !important;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 0.9rem 1rem;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
    }
    .resultado-card {
        background-color: #FFFFFF;
        border-left: 6px solid #002147;
        padding: 1.4rem 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        margin-top: 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def carregar_artefatos():
    return joblib.load("modelo_abc_svm.joblib")


def efeito_digitacao(texto: str):
    for caractere in texto:
        yield caractere
        time.sleep(0.015)


artefatos = carregar_artefatos()
modelo = artefatos["modelo"]
le_familia = artefatos["label_encoder"]
ohe_familia = artefatos["onehot_encoder"]
scaler = artefatos["scaler"]
familias = artefatos["familias"]

# Cabeçalho Azul Marinho com estilos inline blindados
st.markdown(
    """
    <div class="header-box">
        <div style="color: #FFFFFF; font-size: 1.75rem; font-weight: 700; margin-bottom: 0.4rem; line-height: 1.2;">
            Classificação Inteligente ABC — Materiais MRO
        </div>
        <div style="color: #E2E8F0; font-size: 0.95rem;">
            Modelo preditivo baseado em Support Vector Machine (SVM) para categorização automática de novos itens
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Parâmetros do Novo Material")

familia_selecionada = st.selectbox(
    "Família do Material",
    options=familias,
    index=0,
)

col1, col2 = st.columns(2)
with col1:
    consumo_anual = st.number_input(
        "Consumo Médio Anual (un.)",
        min_value=0.0,
        value=10.0,
        step=1.0,
        format="%.2f",
    )
with col2:
    preco_medio = st.number_input(
        "Preço Médio Unitário (R$)",
        min_value=0.0,
        value=50.0,
        step=1.0,
        format="%.2f",
    )

st.markdown("<br>", unsafe_allow_html=True)
classificar = st.button("Classificar Material com IA")

if classificar:
    familia_codificada = le_familia.transform([familia_selecionada])[0]
    entrada = np.array([[familia_codificada, consumo_anual, preco_medio]], dtype=object)

    entrada_ohe = ohe_familia.transform(entrada)
    entrada_escalonada = scaler.transform(entrada_ohe)

    classe_prevista = modelo.predict(entrada_escalonada)[0]
    probabilidades = modelo.predict_proba(entrada_escalonada)[0]
    classes = modelo.classes_
    confianca_max = max(probabilidades) * 100

    analises_ia = {
        "A": (
            f"Análise concluída: considerando o padrão histórico da família **{familia_selecionada}**, "
            f"um consumo anual de **{consumo_anual:,.2f} unidades** e preço médio de **R$ {preco_medio:,.2f}**, "
            f"o modelo SVM classificou este item como **Classe A** ({confianca_max:.1f}% de confiança). "
            "Trata-se de um material de **alto impacto financeiro e criticidade**, exigindo controle rigoroso de estoque, "
            "revisão frequente dos pontos de ressuprimento e acompanhamento próximo junto aos fornecedores."
        ),
        "B": (
            f"Análise concluída: avaliando o comportamento da família **{familia_selecionada}**, "
            f"com consumo anual de **{consumo_anual:,.2f} unidades** e preço médio de **R$ {preco_medio:,.2f}**, "
            f"o modelo SVM classificou este item como **Classe B** ({confianca_max:.1f}% de confiança). "
            "É um material de **importância intermediária**, demandando gestão equilibrada entre custo de pedido "
            "e estoque de segurança com monitoramento periódico."
        ),
        "C": (
            f"Análise concluída: cruzando os parâmetros da família **{familia_selecionada}**, "
            f"consumo anual de **{consumo_anual:,.2f} unidades** e preço médio de **R$ {preco_medio:,.2f}**, "
            f"o modelo SVM classificou este item como **Classe C** ({confianca_max:.1f}% de confiança). "
            "Trata-se de um item de **baixo impacto financeiro agregado**, indicado para políticas de reposição "
            "simplificadas e maior automação no processo de compras."
        ),
    }

    cores_classe = {
        "A": "#B91C1C",
        "B": "#D97706",
        "C": "#047857",
    }
    cor_destaque = cores_classe.get(classe_prevista, "#002147")

    st.markdown(
        f"""
        <div class="resultado-card" style="border-left-color: {cor_destaque};">
            <div style="font-size: 0.85rem; color: #475569; font-weight: 700; letter-spacing: 0.05em;">RESULTADO DA CLASSIFICAÇÃO</div>
            <div style="margin-top: 0.25rem; color: {cor_destaque}; font-size: 2.1rem; font-weight: 700;">Classe {classe_prevista}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write_stream(efeito_digitacao(analises_ia[classe_prevista]))

    st.markdown("#### Grau de Confiança por Classe")
    cols_prob = st.columns(len(classes))
    for idx, cls in enumerate(classes):
        with cols_prob[idx]:
            st.metric(label=f"Classe {cls}", value=f"{probabilidades[idx] * 100:.1f}%")