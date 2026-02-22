
import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import Tool, AgentExecutor, create_tool_calling_agent
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

# Load environment variables
load_dotenv()

st.set_page_config(page_title="13F RAG Chatbot", page_icon="📈")
st.title("📈 13F Report Chatbot")

# Constants
DATA_PATH = "data/holdings_enriched.csv"
DB_PATH = "chroma_db"

def load_data():
    """Loads and indexes data if vector store doesn't exist."""
    if not os.path.exists(DATA_PATH):
        st.error(f"Data file {DATA_PATH} not found. Please run 'python ingest.py' first.")
        return None

    # Use local embeddings to avoid Google API rate limits on large datasets (14k+ rows)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(DB_PATH):
        vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    else:
        with st.spinner("Indexing 13F Data... (This happens once)"):
            loader = CSVLoader(
                file_path=DATA_PATH,
                source_column="description_text",
                metadata_columns=["Fund", "Issuer", "CUSIP", "Shares", "Value", "ReportDate"]
            )
            docs = loader.load()
            vectorstore = Chroma.from_documents(docs, embeddings, persist_directory=DB_PATH)
            vectorstore.persist()
    return vectorstore

def get_target_companies():
    companies = []
    try:
        with open("data/target.md", "r") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    parts = line.split(",", 1)
                    if len(parts) == 2:
                        companies.append(parts[1].strip())
    except:
        pass
    return companies

def get_agent_executor(vectorstore, user_input=""):
    """Creates an AgentExecutor that chooses between Pandas and Vector RAG."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    
    # --- 1. Create Vector RAG Tool ---
    found_company = None
    companies = get_target_companies()
    for company in companies:
        if company.split()[0].lower() in user_input.lower():
            found_company = company
            break
            
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 200})
    
    def post_filter(docs):
        if found_company:
            filtered = [d for d in docs if found_company in d.metadata.get("Fund", "")]
            return filtered[:10]
        return docs[:10]
        
    retriever = base_retriever | post_filter

    contextualize_q_system_prompt = """Given a chat history and the latest user question 
    which might reference context in the chat history, formulate a standalone question 
    which can be understood without the chat history. Do NOT answer the question, 
    just reformulate it if needed and otherwise return it as is."""
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    qa_system_prompt = """You are a financial analyst assistant answering questions about 13F holdings. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, say that you don't know. 
    Use three sentences maximum and keep the answer concise.
    
    Context:
    {context}"""
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    def run_rag(query: str) -> str:
        res = rag_chain.invoke({"input": query, "chat_history": st.session_state.get("chat_history", [])})
        return res["answer"]
        
    vector_tool = Tool(
        name="VectorSearchTool",
        func=run_rag,
        description="Useful for finding qualitative textbook context from 13F reports, like what companies a fund bought, sold, or holds. DO NOT use this for calculating percentages, sums, or total portfolio metrics."
    )
    
    # --- 2. Create Pandas Analytics Tool ---
    df = pd.read_csv(DATA_PATH)
    # The experimental Pandas agent might try to use dangerous python code to evaluate strings.
    # We set allow_dangerous_code=True because we run this strictly locally and trust the internal CSV.
    pandas_agent = create_pandas_dataframe_agent(
        llm, 
        df, 
        agent_type="tool-calling",
        verbose=True,
        allow_dangerous_code=True
    )
    
    def run_pandas(query: str) -> str:
        return pandas_agent.invoke({"input": query})["output"]
        
    pandas_tool = Tool(
        name="PandasAnalyticsTool",
        func=run_pandas,
        description="Useful for calculating portfolio percentages, summation of holdings, mathematical analysis, and finding the total value of assets managed by a fund. The dataframe contains ['Fund', 'Issuer', 'CUSIP', 'Shares', 'Value', 'ReportDate', 'description_text']. Always query the 'Fund' exactly properly."
    )
    
    tools = [vector_tool, pandas_tool]
    
    # --- 3. Construct Supervisor Agent ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an elite financial advisor analyzing 13F SEC reports. You have access to a vector database for semantic search and a pandas dataframe tool for mathematical aggregations. Routinely pick the best tool to answer the user's question accurately. If the user asks for a percentage or a global sum across a fund, MUST use the PandasAnalyticsTool. If they ask about qualitative context, use VectorSearchTool. Combine multiple details nicely."),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    return agent_executor

# Initialize
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

vectorstore = load_data()

if vectorstore:

    # Display Chat History
    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # Chat Input
    user_input = st.chat_input("Ask about 13F holdings...")
    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)
        
        with st.chat_message("assistant"):
            with st.spinner("Agent is deciding and analyzing..."):
                agent_executor = get_agent_executor(vectorstore, user_input)
                response = agent_executor.invoke({
                    "input": user_input, 
                    "chat_history": st.session_state.chat_history
                })
                answer = response['output']
                st.markdown(answer)
        
        # Update history
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=answer))
