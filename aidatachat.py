# new file called ai-data-chat.py
# streamlit run aidatachat.py run like this
import streamlit as st
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

st.title("🤖 My Data Chat App")

uploaded_file = st.file_uploader("Upload a CSV or Parquet file", type=["csv", "parquet"])

if uploaded_file is not None:
    # Check file extension and read accordingly
    file_extension = uploaded_file.name.split('.')[-1].lower()
    
    if file_extension == 'csv':
        df = pd.read_csv(uploaded_file)
    elif file_extension == 'parquet':
        df = pd.read_parquet(uploaded_file)
    else:
        st.error("Unsupported file type!")
        df = None
    
    if df is not None:
        st.write("Data Preview:", df.head())
        st.write(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

        llm = ChatOpenAI(
                temperature=0, 
                model="gpt-3.5-turbo", 
             )

        agent = create_pandas_dataframe_agent(
                llm, 
                df, 
                agent_type="openai-tools",
                verbose=True,
                allow_dangerous_code=True,
                handle_parsing_errors=True
            )

        user_question = st.text_input("Ask a question about your data:")

        if user_question:
            # This container shows the "Thinking..." process on screen
            st_callback = StreamlitCallbackHandler(st.container())
            
            try:
                response = agent.run(user_question, callbacks=[st_callback])
                st.success(response)
            except Exception as e:
                st.error(f"An error occurred: {e}")


