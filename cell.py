# ETAPA 1: INSTALAÇÃO DAS BIBLIOTECAS

print("Instalando bibliotecas (com a correção 'ddgs')...")
!pip install -q langchain langchain-openai langchain-community faiss-cpu duckduckgo-search requests ddgs
print("Instalação concluída.")

# -----------------------------------------------------------------
# ETAPA 2: CONFIGURAÇÃO DA API KEY
# -----------------------------------------------------------------
import os
from google.colab import userdata

# Puxa a chave do "Secrets" do Google Colab
os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')

# Verificação rápida
if not os.environ["OPENAI_API_KEY"]:
    print("Erro: Chave 'OPENAI_API_KEY' não encontrada nos Secrets do Colab.")
else:
    print("Chave da OpenAI carregada com sucesso.")

# -----------------------------------------------------------------
# ETAPA 3: DEFINIÇÃO DAS FERRAMENTAS (TOOLS)
# -----------------------------------------------------------------
import requests # (NOVO) Importamos a biblioteca
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool

# --- Ferramenta 1: Web Search (Busca na Web)
print("Configurando Ferramenta 1: Web Search (DuckDuckGo)")
web_search_tool = DuckDuckGoSearchRun()

# --- Ferramenta 2: Custom Tool (Temperatura REAL) ---
# Esta versão chama a API gratuita wttr.in para dados reais.

@tool
def get_temperatura_cidade(cidade: str) -> str:
    """Retorna a temperatura atual (real) de uma cidade específica usando a API wttr.in."""
    print(f"--- Chamando Ferramenta Customizada (Clima REAL) para: {cidade} ---")
    try:
        url = f"https://wttr.in/{cidade.replace(' ', '+')}?format=j1"

        headers = {"User-Agent": "curl/7.64.1"}

        response = requests.get(url, headers=headers)

        response.raise_for_status()

        data = response.json()

        temperatura_atual = data['current_condition'][0]['temp_C']

        return f"A temperatura atual em {cidade} é de {temperatura_atual}°C."

    except requests.exceptions.RequestException as e:
        return f"Erro ao buscar temperatura para {cidade}: {e}"
    except (KeyError, IndexError, TypeError):
        return f"Não foi possível extrair a temperatura para {cidade}. Verifique se o nome da cidade está correto."

custom_tool = get_temperatura_cidade

# --- Ferramenta 3: RAG (Busca em Documento) ---
print("Configurando Ferramenta 3: RAG (Documento)")

# 1. Documento de exemplo
texto_documento = """
O Projeto Aurora é uma iniciativa de IA para otimizar o consumo de energia.
Utiliza modelos preditivos para analisar dados de sensores em tempo real.
A equipe é composta por engenheiros de software e cientistas de dados.
O objetivo é reduzir a pegada de carbono em 20% até 2027.
"""

# 2. Splitter (dividir o texto)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = text_splitter.create_documents([texto_documento])

# 3. Embeddings (vetorização) e Vector Store (banco vetorial)
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_documents(docs, embeddings)

# 4. Retriever (o "buscador")
retriever = vector_store.as_retriever()

# 5. Criar a ferramenta RAG
rag_tool = create_retriever_tool(
    retriever,
    "busca_documento_aurora",
    "Use esta ferramenta para buscar informações sobre o 'Projeto Aurora', seus objetivos, equipe e tecnologias."
)

# -----------------------------------------------------------------
# ETAPA 4: CRIAÇÃO DO AGENTE
# -----------------------------------------------------------------
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import AgentExecutor, create_openai_tools_agent

print("Criando o Agente...")

tools = [web_search_tool, custom_tool, rag_tool]

# O modelo (LLM)
llm = ChatOpenAI(model="gpt-3.5-turbo-1106", temperature=0)

# O Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "Você é um assistente funcional. Responda ao usuário em português."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

# Criar o agente
agent = create_openai_tools_agent(llm, tools, prompt)

# Executor do agente
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print("Agente pronto para usar!")

# -----------------------------------------------------------------
# ETAPA 5: TESTANDO O AGENTE
# -----------------------------------------------------------------
chat_history = []

# --- Teste 1: Ferramenta Customizada (Clima REAL) ---
print("\n--- Teste 1: Clima (Custom Tool) ---")
pergunta1 = "Qual a temperatura no Rio de Janeiro?"
response1 = agent_executor.invoke({
    "input": pergunta1,
    "chat_history": chat_history
})
print(f"Resposta Final: {response1['output']}")
chat_history.append(("human", pergunta1))
chat_history.append(("ai", response1["output"]))


# --- Teste 2: Web Search ---
print("\n--- Teste 2: Web Search ---")
pergunta2 = "Quem é o atual campeão da Copa Libertadores?"
response2 = agent_executor.invoke({
    "input": pergunta2,
    "chat_history": chat_history
})
print(f"Resposta Final: {response2['output']}")
chat_history.append(("human", pergunta2))
chat_history.append(("ai", response2["output"]))


# --- Teste 3: RAG (Documento) ---
print("\n--- Teste 3: RAG (Documento) ---")
pergunta3 = "Qual o objetivo do Projeto Aurora?"
response3 = agent_executor.invoke({
    "input": pergunta3,
    "chat_history": chat_history
})
print(f"Resposta Final: {response3['output']}")
chat_history.append(("human", pergunta3))
chat_history.append(("ai", response3["output"]))


# --- Teste 4: Agente decidindo entre ferramentas ---
print("\n--- Teste 4: Múltiplas Ferramentas (RAG + Web Search) ---")
pergunta4 = "O que o documento fala sobre a equipe do Projeto Aurora e quem é o CEO da OpenAI?"
response4 = agent_executor.invoke({
    "input": pergunta4,
    "chat_history": chat_history
})
print(f"Resposta Final: {response4['output']}")
