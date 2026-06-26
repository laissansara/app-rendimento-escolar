import streamlit as st
import pandas as pd
import numpy as np
import pickle
st.set_page_config(
    page_title="Previsão de Rendimento Escolar",
    page_icon="🎓",
    layout="centered"
)
# --- CARREGAMENTO DO MODELO ---
# Usamos cache para não carregar o modelo toda vez que o usuário mexer em um botão
@st.cache_resource
def carregar_modelo():
    # Certifique-se de que o arquivo .pkl está na mesma pasta que este script
    with open('modelo_mlp_alunos.pkl', 'rb') as f:
        dados_modelo = pickle.load(f)
    return dados_modelo

dados = carregar_modelo()
modelo_mlp = dados['model']
scaler = dados['scaler']
label_encoder = dados['label_encoder']
colunas_treino = dados['colunas']

# --- CABEÇALHO ---
st.title("🎓 Previsão de Rendimento Escolar")
st.write("Esta ferramenta utiliza uma **Rede Neural Artificial (MLP)** para prever a faixa de rendimento acadêmico com base nos dados fornecidos.")
st.divider()

# --- ENTRADA DE DADOS (COLUNAS) ---
st.subheader("📝 Dados do Aluno")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input("Horas de Estudo (por dia)", min_value=1, max_value=24, value=5)
    sleep_hours = st.number_input("Horas de Sono (por dia)", min_value=1, max_value=24, value=7)
    assignments_completed = st.number_input("Trabalhos Concluídos", min_value=0, max_value=50, value=8)

with col2:
    attendance = st.number_input("Frequência Escolar (%)", min_value=0, max_value=100, value=80)
    internet_usage = st.number_input("Uso de Internet (horas por dia)", min_value=0, max_value=24, value=4)
    previous_score = st.number_input("Nota Anterior", min_value=0, max_value=100, value=70)

st.divider()

# --- BOTÃO DE PREVISÃO ---
if st.button("🚀 Prever Rendimento", use_container_width=True):
    
    # 1. Organizar os dados na mesma ordem das colunas usadas no treinamento
    dados_entrada = pd.DataFrame([[
        study_hours, 
        attendance, 
        sleep_hours, 
        internet_usage, 
        assignments_completed, 
        previous_score
    ]], columns=colunas_treino)
    
    # 2. Padronizar os dados com o scaler salvo
    dados_padronizados = scaler.transform(dados_entrada)
    
    # 3. Fazer a previsão com a Rede Neural
    previsao_codificada = modelo_mlp.predict(dados_padronizados)
    
    # 4. Decodificar o resultado para o texto original (Alto, Médio, Baixo)
    resultado_final = label_encoder.inverse_transform(previsao_codificada)[0]
    
    # --- EXIBIÇÃO DO RESULTADO ---
    st.subheader("Resultado da Previsão:")
    
    # Personalização da mensagem baseada no resultado
    if resultado_final == "Alto":
        st.success(f"🌟 Faixa de Rendimento: **{resultado_final}**")
        st.write("Excelente! O perfil indica um ótimo desempenho acadêmico.")
    elif resultado_final == "Médio":
        st.info(f"📊 Faixa de Rendimento: **{resultado_final}**")
        st.write("Bom desempenho, mas ainda há margem para pequenos ajustes na rotina.")
    else:
        st.error(f"⚠️ Faixa de Rendimento: **{resultado_final}**")
        st.write("Atenção: O aluno pode precisar de mais suporte, foco nos estudos ou ajustes no sono e frequência.")
